#!/usr/bin/env python3
"""Report 9 — Compiled 50M-token smoke test starting from exp_r7/s2_arm2.pt.

- Runtime: COMPILED (NO TORCHDYNAMO_DISABLE=1; persistent Triton/Inductor caches)
- Mix: 90% natural text (train.bin, CHUNK=512 live cross-chunk BPTT, lanes=16 x accum=2 = 65536 tok/step)
       + 10% MultiFact replay (every 10th step, N=16, L=4096/8192, fp32 hinge_cos margin=0.30, lambda=0.05, warmup=150)
- Optimizer: AdamW(fused=True, betas=(0.9, 0.95)), lr=3e-4 (100-step warmup -> cosine 1e-4),
             wd=0.1 on Linear weights (excl. embed), wd=0.0 on read_scales, norms, biases, embeddings, fixed_tau.
- Auto-eval at end (compute_tail@512, force_eager, OkGate n_err==0) against all 5 Report 8 §5 gates
  + 2-min AR++ baseline parity check on the exact same 64-doc Val-Dev NLL split.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _d in (ROOT / "scripts" / "overnight", ROOT / "scripts" / "cam_phase6", ROOT / "models", ROOT, ROOT / "exp_r8"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import baselines  # noqa: E402
import recall  # noqa: E402
import variant_reader  # noqa: E402
from camrec import DATA, MultiPool, load  # noqa: E402
from distprobe import DistFact  # noqa: E402
from multirec import _cap  # noqa: E402
from okgate import OkGate  # noqa: E402
from triton_ce import triton_cross_entropy  # noqa: E402

BINS = [(0, 256), (256, 1024), (1024, 4096), (4096, 8192), (8192, 16384), (16384, 32768)]
WANT_RECALL = ["neutral_L1024", "neutral_L4096", "neutral_L8192", "correction_L914"]


def die(msg, code=3):
    print(msg, flush=True)
    sys.exit(code)


def md5_file(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def _occ_per_row(state):
    if not isinstance(state, dict):
        return None
    stack = [state]
    while stack:
        d = stack.pop()
        if not isinstance(d, dict):
            continue
        u = d.get("used")
        if torch.is_tensor(u) and u.dim() >= 1:
            return int(u.reshape(u.shape[0], -1).sum(-1).max())
        stack.extend(v for v in d.values() if isinstance(v, dict))
    return None


class SinkProbe:
    def __init__(self):
        self.s = 0.0
        self.c = 0

    def reset(self):
        self.s = 0.0
        self.c = 0

    def __call__(self, j, idx, p, vis):
        ps = (1.0 - p.float().sum(dim=-1)).clamp(0.0, 1.0)
        self.s += float(ps.sum())
        self.c += int(ps.numel())

    @property
    def mean(self):
        return (self.s / self.c) if self.c else None


def lr_at(step, total_steps=763, warm=100, peak=3e-4, end=1e-4):
    if step <= warm:
        return peak * (step / warm)
    prog = min(1.0, (step - warm) / max(1, total_steps - warm))
    return end + 0.5 * (peak - end) * (1.0 + math.cos(math.pi * prog))


def compute_hinge_cos(keys, fact_idx, margin=0.30):
    b = keys.size(0)
    bidx = torch.arange(b, device=keys.device)
    kf = keys[bidx[:, None], fact_idx].float()
    kn = kf / kf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    gram = torch.einsum("bihd,bjhd->bijh", kn, kn).mean(-1)
    iu = torch.triu_indices(gram.size(-1), gram.size(-1), 1, device=keys.device)
    pair = gram[:, iu[0], iu[1]]
    return F.relu(pair - margin).pow(2).mean(), float(pair.detach().mean())


def make_optimizer(model, peak_lr=3e-4):
    linear_w = {id(m.weight) for m in model.modules() if isinstance(m, nn.Linear)}
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_embed = (p.shape == (8192, 512)) or ("embed" in n)
        is_special = ("read_scales" in n) or ("norm" in n) or ("bias" in n) or ("tau" in n)
        if id(p) in linear_w and not is_embed and not is_special:
            decay.append(p)
        else:
            no_decay.append(p)
    print(f"opt groups: decay={len(decay)} (wd=0.1) no_decay={len(no_decay)} (wd=0.0)", flush=True)
    return torch.optim.AdamW(
        [dict(params=decay, weight_decay=0.1), dict(params=no_decay, weight_decay=0.0)],
        lr=peak_lr, betas=(0.9, 0.95), fused=True,
    )


def load_val_docs(max_docs=64):
    val = np.fromfile(DATA / "val.bin", dtype="<u2")
    eos = np.flatnonzero(val == 0)
    docs = []
    for i in range(len(eos) - 1):
        a, b = int(eos[i]), int(eos[i + 1])
        if b - a - 1 >= 8192:
            docs.append(val[a:b])
        if len(docs) >= max_docs:
            break
    return docs


@torch.no_grad()
def eval_nll_nf(model, docs, chunk=512):
    device = next(model.parameters()).device
    sink = SinkProbe()
    S = np.zeros(len(BINS), dtype=np.float64)
    C = np.zeros(len(BINS), dtype=np.int64)
    psinks = []
    occ_max = 0
    model.eval()
    t0 = time.perf_counter()
    for doc in docs:
        max_len = min(len(doc), 32769)
        seq = torch.from_numpy(doc[:max_len].astype(np.int64)).to(device)
        n_tgt = max_len - 1
        sink.reset()
        model.reader_hook = sink
        model._wc, model._rc = [], {}
        model._carry_h = None
        model._carry_ok = None
        state = None
        for start in range(0, n_tgt, chunk):
            end = min(start + chunk, n_tgt)
            n = end - start
            x = seq[start:end][None].contiguous()
            y = seq[start + 1:end + 1]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, state = model._tail(x, rows=n, state=state)
            o = _occ_per_row(state)
            if o is not None:
                occ_max = max(occ_max, o)
            loss = F.cross_entropy(logits[0, :n].float(), y, reduction="none").double().cpu().numpy()
            pos = np.arange(start, end)
            for bi, (lo, hi) in enumerate(BINS):
                m = (pos >= lo) & (pos < hi)
                if m.any():
                    S[bi] += loss[m].sum()
                    C[bi] += int(m.sum())
        if sink.mean is not None:
            psinks.append(sink.mean)
        model.reader_hook = None
        model._wc, model._rc = [], {}
        model._carry_h = None
        model._carry_ok = None
    return dict(
        overall=float(S.sum() / C.sum()),
        bin_4k_8k=float(S[3] / C[3]) if C[3] else None,
        bin_16k_32k=float(S[5] / C[5]) if C[5] else None,
        mean_p_sink=sum(psinks) / len(psinks) if psinks else None,
        occ=occ_max,
        sec=round(time.perf_counter() - t0, 1),
    )


@torch.no_grad()
def eval_nll_arpp(docs, chunk=4096):
    t0 = time.perf_counter()
    ar = baselines.build("ar", "cuda").eval()
    ck = torch.load("checkpoints/ar.pt", map_location="cpu", weights_only=False)
    ar.load_state_dict(ck["model"], strict=True)
    device = next(ar.parameters()).device
    S = np.zeros(len(BINS), dtype=np.float64)
    C = np.zeros(len(BINS), dtype=np.int64)
    for doc in docs:
        max_len = min(len(doc), 32769)
        seq = torch.from_numpy(doc[:max_len].astype(np.int64)).to(device)
        n_tgt = max_len - 1
        state = None
        for start in range(0, n_tgt, chunk):
            end = min(start + chunk, n_tgt)
            n = end - start
            x = seq[start:end][None].contiguous()
            y = seq[start + 1:end + 1]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, state = ar.logits(x, state)
            loss = F.cross_entropy(logits[0, :n].float(), y, reduction="none").double().cpu().numpy()
            pos = np.arange(start, end)
            for bi, (lo, hi) in enumerate(BINS):
                m = (pos >= lo) & (pos < hi)
                if m.any():
                    S[bi] += loss[m].sum()
                    C[bi] += int(m.sum())
    del ar
    torch.cuda.empty_cache()
    return dict(
        overall=float(S.sum() / C.sum()),
        bin_4k_8k=float(S[3] / C[3]) if C[3] else None,
        bin_16k_32k=float(S[5] / C[5]) if C[5] else None,
        step=ck.get("step"),
        sec=round(time.perf_counter() - t0, 1),
    )


@torch.no_grad()
def eval_recall_nat(model, tok, chunk=512, batch_size=16):
    device = next(model.parameters()).device
    sink = SinkProbe()
    out = {}
    old = model.CHUNK
    model.CHUNK = chunk
    try:
        for lbl, rows in recall.conditions(tok, count=32):
            if lbl not in WANT_RECALL:
                continue
            sink.reset()
            model.reader_hook = sink
            gaps = []
            occ_max = 0
            for st in range(0, len(rows), batch_size):
                batch = rows[st:st + batch_size]
                x = torch.tensor([r[0] for r in batch], dtype=torch.long, device=device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg, state = model.compute_tail(x, rows=1)
                o = _occ_per_row(state)
                if o is not None:
                    occ_max = max(occ_max, o)
                pick = torch.tensor([[r[1], r[2]] for r in batch], device=device)
                v = lg[:, -1].float().gather(-1, pick)
                gaps.extend((v[:, 0] - v[:, 1]).cpu().tolist())
                model.sel_logit = model.sel_elig = model.probe = None
                model._wc, model._rc = [], {}
            sc = recall.scores(gaps)
            out[lbl] = dict(margin=float(sc["margin"]), both=int(sc["both"]), pairs=int(sc["pairs"]),
                            correct=int(sc["correct"]), total=int(sc["total"]),
                            p_sink=sink.mean, occ=occ_max)
            print(f"  RECALL {lbl:<18s} margin={sc['margin']:+.4f} both={sc['both']}/32 p_sink={sink.mean:.4f} occ={occ_max}", flush=True)
    finally:
        model.reader_hook = None
        model.CHUNK = old
    return out


@torch.no_grad()
def eval_synth_n16(model, tok, count=64, batch_size=8, chunk=512, seed=2411):
    device = next(model.parameters()).device
    df = DistFact(tok)
    out = {}
    old = model.CHUNK
    model.CHUNK = chunk
    try:
        for d in (8192, 24576):
            rows = df.rows(32768, count, 16, d, seed + 31 * 32768 + 16 + d)
            hits = wrong = absent = 0
            occ_max = 0
            all_pairs = []
            ph_acc = [[], [], [], []]
            for s in range(0, len(rows), batch_size):
                cr = rows[s:s + batch_size]
                x = torch.as_tensor([r[0] for r in cr], dtype=torch.long, device=device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg, state = model.compute_tail(x, rows=1)
                o = _occ_per_row(state)
                if o is not None:
                    occ_max = max(occ_max, o)
                keys = model.probe["keys"]
                for j, (ids, gold, places, present, _needle) in enumerate(cr):
                    last = lg[j, -1].float()
                    pl = last[places]
                    pick = int(places[int(pl.argmax())])
                    if pick == gold:
                        hits += 1
                    elif pick in present:
                        wrong += 1
                    else:
                        absent += 1
                    fpos = [ids.index(p) for p in present]
                    fidx = torch.tensor(fpos, dtype=torch.long, device=keys.device)
                    kf = keys[j, fidx].float()
                    kn = kf / kf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    gh = torch.einsum("ihd,jhd->hij", kn, kn)
                    iu = torch.triu_indices(gh.size(-1), gh.size(-1), 1, device=keys.device)
                    ph = gh[:, iu[0], iu[1]]
                    all_pairs.extend(ph.mean(0).cpu().tolist())
                    for h in range(4):
                        ph_acc[h].append(float(ph[h].mean()))
                model.sel_logit = model.sel_elig = model.probe = None
                model._wc, model._rc = [], {}
            tag = f"N=16 d={d}"
            out[tag] = dict(
                n=count, hits=hits, hit=hits / count, wrongfact=wrong / count, absent=absent / count,
                occ=occ_max, ff_cos_mean=sum(all_pairs) / len(all_pairs),
                ff_cos_heads=[round(sum(v) / len(v), 4) for v in ph_acc],
            )
            print(f"  SYNTH {tag:<12s} hit={hits}/{count} ({hits/count:.3f}) wrong={wrong/count:.3f} "
                  f"absent={absent/count:.3f} occ={occ_max} ff_cos={out[tag]['ff_cos_mean']:+.4f} "
                  f"heads={out[tag]['ff_cos_heads']}", flush=True)
    finally:
        model.CHUNK = old
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="exp_r7/s2_arm2.pt")
    ap.add_argument("--out-ckpt", default="exp_r9/smoke_50m.pt")
    ap.add_argument("--out-json", default="exp_r9/out/smoke_50m_eval.json")
    ap.add_argument("--steps", type=int, default=763)
    ap.add_argument("--lanes", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lane-len", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--peak-lr", type=float, default=3e-4)
    ap.add_argument("--end-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--hinge-lambda", type=float, default=0.05)
    ap.add_argument("--hinge-margin", type=float, default=0.30)
    ap.add_argument("--hinge-warmup", type=int, default=150)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--broken", action="store_true")
    args = ap.parse_args()

    if args.broken:
        gate = OkGate(expected_cases=["a", "b"], cell_key=lambda k: k, name="r9_smoke_broken")
        gate.ok("a", {})
        gate.err("b", RuntimeError("intentional --broken test"))
        gate.verify()
        if gate.n_err != 0:
            die("GATE_DIRTY r9_smoke_broken (expected exit 3)")
        return 0

    GLOBAL = args.lanes * args.accum * args.lane_len
    assert GLOBAL == 65_536, f"Expected GLOBAL=65536, got {GLOBAL}"
    print(f"R9_SMOKE start ckpt={args.ckpt} md5={md5_file(args.ckpt)} steps={args.steps} "
          f"GLOBAL={GLOBAL} lanes={args.lanes} accum={args.accum} chunk={args.chunk}", flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    pool = MultiPool(tok, [4096, 8192], [16], 64, args.seed, fresh=True)

    # Load 55M tokens of train.bin onto GPU (avoid filesystem IO in hot loop)
    raw = np.memmap(DATA / "train.bin", dtype="<u2", mode="r")
    need_tok = (args.steps + 5) * GLOBAL
    assert need_tok <= len(raw), f"train.bin too small: {need_tok} > {len(raw)}"
    nat_buf = torch.empty(need_tok + 1, device="cuda", dtype=torch.int16)
    nat_buf[0] = 0
    nat_buf[1:].copy_(torch.from_numpy(np.asarray(raw[:need_tok], dtype="<u2").view(np.int16)))
    print(f"loaded nat_buf tokens={need_tok:,} ({nat_buf.element_size()*nat_buf.numel()/1e6:.1f} MB)", flush=True)

    model, base_ck = load(args.ckpt)
    device = next(model.parameters()).device
    if "fixed_tau" in base_ck and base_ck["fixed_tau"] is not None:
        model.fixed_tau = base_ck["fixed_tau"].to(device).float()
    model.CHUNK = args.chunk
    for p in model.parameters():
        p.requires_grad_(True)
    model.detach_sel = False
    model.train()

    opt = make_optimizer(model, peak_lr=args.peak_lr)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    nat_times, nat_losses, rep_losses, rep_cos = [], [], [], []
    iu_cache = {}

    for step in range(1, args.steps + 1):
        lr = lr_at(step, total_steps=args.steps, warm=args.warmup, peak=args.peak_lr, end=args.end_lr)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        is_replay = (step % 10 == 0)

        torch.cuda.synchronize()
        ts = time.perf_counter()
        if is_replay:
            key = pool.lens[(step // 10) % len(pool.lens)]
            x, gold, _foil, _needle, fact_idx = pool.batch(key, 4, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model.compute_tail(x, rows=1)
            ce = F.cross_entropy(logits[:, -1].float(), gold)
            hinge, ff_cos = compute_hinge_cos(model.probe["keys"], fact_idx, margin=args.hinge_margin)
            eff_lam = args.hinge_lambda * min(1.0, step / max(1, args.hinge_warmup))
            loss = ce + eff_lam * hinge
            if not bool(torch.isfinite(loss)):
                die(f"non-finite replay loss step={step}")
            loss.backward()
            model.sel_logit = model.sel_elig = model.probe = None
            model._wc, model._rc = [], {}
            rep_losses.append(float(ce.detach()))
            rep_cos.append(ff_cos)
        else:
            off = (step - 1) * GLOBAL
            ce_sum = 0.0
            for a in range(args.accum):
                aoff = off + a * (args.lanes * args.lane_len)
                seg = nat_buf[aoff:aoff + args.lanes * args.lane_len + 1].long()
                x_full = seg[:-1].view(args.lanes, args.lane_len)
                y_full = seg[1:].view(args.lanes, args.lane_len)
                state = None
                total_loss = 0.0
                for s in range(0, args.lane_len, args.chunk):
                    x = x_full[:, s:s + args.chunk].contiguous()
                    y = y_full[:, s:s + args.chunk].contiguous()
                    model._wc, model._rc = [], {}
                    model._carry_h = None if (s == 0) else model._carry_h
                    model._carry_ok = None if (s == 0) else model._carry_ok
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits, state = model._tail(x, rows=args.chunk, state=state)
                        ce = triton_cross_entropy(logits, y) / y.numel()
                    total_loss = total_loss + ce * (args.chunk / (args.lane_len * args.accum))
                    ce_sum += float(ce.detach()) * (args.chunk / (args.lane_len * args.accum))
                total_loss.backward()
            nat_losses.append(ce_sum)

        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        if not math.isfinite(grad):
            die(f"non-finite grad step={step}")
        opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - ts
        if not is_replay and step > 5:
            nat_times.append(dt)

        if step <= 3 or step % args.log_every == 0 or step == args.steps:
            tps = (GLOBAL / dt) if not is_replay else 0.0
            vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
            m_nat = sum(nat_losses[-args.log_every:]) / max(1, len(nat_losses[-args.log_every:]))
            m_rep = sum(rep_losses[-5:]) / max(1, len(rep_losses[-5:]))
            m_cos = sum(rep_cos[-5:]) / max(1, len(rep_cos[-5:]))
            kind = "REP" if is_replay else "NAT"
            print(f"r9 step={step:03d}/{args.steps} [{kind}] lr={lr:.2e} nat_ce={m_nat:.4f} "
                  f"rep_ce={m_rep:.4f} ff_cos={m_cos:+.4f} grad={grad:.3f} "
                  f"dt={dt*1000:.0f}ms tps={tps:,.0f} vram={vram:.2f}GiB sec={time.perf_counter()-t0:.0f}",
                  flush=True)

    mean_dt = sum(nat_times) / max(1, len(nat_times))
    mean_tps = GLOBAL / max(mean_dt, 1e-6)
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"R9_TRAIN_STATS mean_ms={mean_dt*1000:.1f} mean_tps={mean_tps:,.0f} "
          f"peak_vram_gib={peak_vram:.2f} proj_2b_hrs={30518*mean_dt/3600:.2f}", flush=True)

    # Save checkpoint
    out_ck = Path(args.out_ckpt)
    out_ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(
        model=model.state_dict(),
        recipe=base_ck.get("recipe", []),
        wb=model.wb,
        vocab_ptr=getattr(model, "vocab_ptr", False),
        theta_admit=getattr(model, "theta_admit", 0.0),
        anchor=getattr(model, "anchor", 0),
        key_at_name=getattr(model, "key_at_name", 0),
        name_tok=base_ck.get("name_tok"),
        fixed_tau=model.fixed_tau.detach().cpu().clone(),
        phase="r9_smoke_50m",
        step=args.steps,
        args=vars(args),
    ), out_ck)
    print(f"SAVED {out_ck}", flush=True)

    # Auto-eval under force_eager + OkGate
    print("===== Auto-Eval (compute_tail@512, force_eager) =====", flush=True)
    docs = load_val_docs(max_docs=64)
    gate = OkGate(expected_cases=["nf_nll", "nf_recall", "nf_synth", "arpp_nll"],
                  cell_key=lambda k: k, name="r9_smoke_eval")
    res = dict(train_stats=dict(mean_ms=round(mean_dt * 1000, 1), mean_tps=round(mean_tps, 0),
                                peak_vram_gib=round(peak_vram, 2),
                                proj_2b_hrs=round(30518 * mean_dt / 3600, 2)))
    with torch.compiler.set_stance("force_eager"):
        try:
            res["nf_nll"] = eval_nll_nf(model, docs, chunk=512)
            print(f"  NF NLL overall={res['nf_nll']['overall']:.4f} 4k-8k={res['nf_nll']['bin_4k_8k']:.4f} "
                  f"16k-32k={res['nf_nll']['bin_16k_32k']:.4f} p_sink={res['nf_nll']['mean_p_sink']:.4f} "
                  f"occ={res['nf_nll']['occ']}", flush=True)
            gate.ok("nf_nll", res["nf_nll"])
        except Exception as e:  # noqa: BLE001
            gate.err("nf_nll", e)
        try:
            res["nf_recall"] = eval_recall_nat(model, tok, chunk=512)
            gate.ok("nf_recall", res["nf_recall"])
        except Exception as e:  # noqa: BLE001
            gate.err("nf_recall", e)
        try:
            res["nf_synth"] = eval_synth_n16(model, tok, count=64, batch_size=8, chunk=512)
            gate.ok("nf_synth", res["nf_synth"])
        except Exception as e:  # noqa: BLE001
            gate.err("nf_synth", e)
        del model
        torch.cuda.empty_cache()
        try:
            res["arpp_nll"] = eval_nll_arpp(docs, chunk=4096)
            print(f"  AR++ NLL overall={res['arpp_nll']['overall']:.4f} 4k-8k={res['arpp_nll']['bin_4k_8k']:.4f} "
                  f"16k-32k={res['arpp_nll']['bin_16k_32k']:.4f} step={res['arpp_nll']['step']}", flush=True)
            gate.ok("arpp_nll", res["arpp_nll"])
        except Exception as e:  # noqa: BLE001
            gate.err("arpp_nll", e)

    gate.verify()
    if gate.n_err != 0 or gate.n_ok != 4:
        die(f"GATE_DIRTY r9_smoke_eval n_ok={gate.n_ok} n_err={gate.n_err}")
    print(f"GATE_CLEAN [r9_smoke_eval] n_ok={gate.n_ok} n_err={gate.n_err}", flush=True)

    # Evaluate all 5 §5 gates explicitly
    g = dict(
        nll_le_325=(res["nf_nll"]["overall"] <= 3.25),
        psink_nll_le_045=(res["nf_nll"]["mean_p_sink"] <= 0.45),
        psink_rec_le_065=all(v["p_sink"] <= 0.65 for v in res["nf_recall"].values()),
        neutral_L1024_ge_30=(res["nf_recall"]["neutral_L1024"]["both"] >= 30),
        neutral_L8192_ge_29=(res["nf_recall"]["neutral_L8192"]["both"] >= 29),
        correction_L914_ge_26=(res["nf_recall"]["correction_L914"]["both"] >= 26),
        synth_d8192_ge_59=(res["nf_synth"]["N=16 d=8192"]["hits"] >= 59),
        synth_d24576_ge_57=(res["nf_synth"]["N=16 d=24576"]["hits"] >= 57),
    )
    res["gates"] = g
    out_j = Path(args.out_json)
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(res, indent=2))
    print("R9_SMOKE_GATES=" + json.dumps(g), flush=True)
    print("R9_SMOKE_SUMMARY=" + json.dumps(res), flush=True)
    print("R9_SMOKE_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
