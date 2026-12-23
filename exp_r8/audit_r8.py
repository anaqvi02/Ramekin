#!/usr/bin/env python3
"""Report 8 — Track A (natural-text NLL + recall + p_sink) & Track B (L40S throughput bench).

All evaluations use `compute_tail@512` (continuous `_tail` carry, NEVER `G30.logits` 256-wipe loop).
Includes `--broken` self-test (must exit 3) and caller-side `gate.n_err == 0` assertion.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _d in (ROOT / "scripts" / "overnight", ROOT / "scripts" / "cam_phase6", ROOT / "models", ROOT):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import baselines  # noqa: E402
import recall  # noqa: E402
import variant_reader  # noqa: E402
from camrec import DATA, RecCam, load  # noqa: E402
from okgate import OkGate  # noqa: E402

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
    """Measures exact mean p_sink = 1 - sum(top4 probs) across all read calls."""

    def __init__(self):
        self.sum_psink = 0.0
        self.count = 0
        self.per_layer = {}

    def reset(self):
        self.sum_psink = 0.0
        self.count = 0
        self.per_layer = {}

    def __call__(self, j, idx, p, vis):
        # p has shape (B*S, 4) or similar; softmax1 leaves p_sink = 1 - p.sum(-1)
        ps = (1.0 - p.float().sum(dim=-1)).clamp(0.0, 1.0)
        m = float(ps.mean())
        n = int(ps.numel())
        self.sum_psink += float(ps.sum())
        self.count += n
        jj = int(j)
        s, c = self.per_layer.get(jj, (0.0, 0))
        self.per_layer[jj] = (s + float(ps.sum()), c + n)

    @property
    def mean(self):
        return (self.sum_psink / self.count) if self.count else None


def load_any(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "contract" in ck and ck["contract"].get("name") == "g30":
        # Raw G30 base checkpoint (wb=16, key_at_name=0)
        m = RecCam(wb=16, vocab_ptr=False, theta_admit=0.0, anchor=0, key_at_name=0)
        m.load_state_dict(ck["model"], strict=True)
        m = m.to(device).eval()
        m.CHUNK = 512
        return m, ck, "g30_wb16"
    m, ck = load(path, device=device)
    if "fixed_tau" in ck and ck["fixed_tau"] is not None:
        m.fixed_tau = ck["fixed_tau"].to(device).float()
    m.eval()
    m.CHUNK = 512
    return m, ck, f"reccam_wb{m.wb}_kan{getattr(m, 'key_at_name', 0)}"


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
def eval_doc_tail512(model, doc, sink_probe, chunk=512):
    device = next(model.parameters()).device
    max_len = min(len(doc), 32769)
    seq = torch.from_numpy(doc[:max_len].astype(np.int64)).to(device)
    n_targets = max_len - 1
    sums = np.zeros(len(BINS), dtype=np.float64)
    counts = np.zeros(len(BINS), dtype=np.int64)

    sink_probe.reset()
    model.reader_hook = sink_probe
    model._wc, model._rc = [], {}
    model._carry_h = None
    model._carry_ok = None
    state = None
    occ_max = 0
    try:
        for start in range(0, n_targets, chunk):
            end = min(start + chunk, n_targets)
            n = end - start
            x = seq[start:end][None].contiguous()
            y = seq[start + 1:end + 1]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, state = model._tail(x, rows=n, state=state)
            o = _occ_per_row(state)
            if o is not None:
                occ_max = max(occ_max, o)
            z = logits[0, :n].float()
            loss = F.cross_entropy(z, y, reduction="none").double().cpu().numpy()
            pos = np.arange(start, end)
            for bi, (lo, hi) in enumerate(BINS):
                mask = (pos >= lo) & (pos < hi)
                if mask.any():
                    sums[bi] += loss[mask].sum()
                    counts[bi] += int(mask.sum())
    finally:
        model.reader_hook = None
        model._wc, model._rc = [], {}
        model._carry_h = None
        model._carry_ok = None
    return sums, counts, sink_probe.mean, occ_max


@torch.no_grad()
def eval_recall_tail512(model, rows, sink_probe, chunk=512, batch_size=16):
    device = next(model.parameters()).device
    old = model.CHUNK
    model.CHUNK = chunk
    sink_probe.reset()
    model.reader_hook = sink_probe
    gaps = []
    occ_max = 0
    try:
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
    finally:
        model.reader_hook = None
        model.CHUNK = old
    return gaps, sink_probe.mean, occ_max


def run_nat(args):
    cos_sink = float(variant_reader.COS_SINK.value) if hasattr(variant_reader.COS_SINK, "value") else float(variant_reader.COS_SINK)
    print(f"READER_GUARD COS_SINK={cos_sink} PATH=compute_tail CHUNK=512", flush=True)
    if abs(cos_sink - 0.30) > 1e-6:
        die(f"READER_GUARD_FAIL COS_SINK={cos_sink} != 0.30")

    docs = load_val_docs(max_docs=args.max_docs)
    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    conds = [(lbl, rows) for lbl, rows in recall.conditions(tok, count=32) if lbl in WANT_RECALL]
    print(f"loaded val_docs={len(docs)} targets={sum(len(d)-1 for d in docs):,} recall_conds={[c[0] for c in conds]}", flush=True)

    ckpts = [
        ("s2_arm2", "exp_r7/s2_arm2.pt"),
        ("camreg_last", "checkpoints/camreg_last.pt"),
        ("g30", "checkpoints/g30.pt"),
    ]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    expected = [f"{name}:nll" for name, _ in ckpts] + [f"{name}:{lbl}" for name, _ in ckpts for lbl, _ in conds]
    gate = OkGate(expected_cases=expected, cell_key=lambda k: k.split(":")[0], name="r8_nat")
    sink_probe = SinkProbe()
    summary = {}
    records = []

    with torch.compiler.set_stance("force_eager"):
        for name, ck_path in ckpts:
            print(f"\n===== {name} ({ck_path}, md5={md5_file(ck_path)}) =====", flush=True)
            model, ck, mtag = load_any(ck_path)
            print(f"  loaded {mtag} step={ck.get('step')}", flush=True)
            summary[name] = dict(ckpt=ck_path, md5=md5_file(ck_path), tag=mtag, recall={})

            # 1. Val-Dev NLL
            try:
                t0 = time.perf_counter()
                S = np.zeros(len(BINS), dtype=np.float64)
                C = np.zeros(len(BINS), dtype=np.int64)
                psinks = []
                occ_max = 0
                for di, doc in enumerate(docs):
                    s, c, ps, oc = eval_doc_tail512(model, doc, sink_probe, chunk=512)
                    S += s
                    C += c
                    if ps is not None:
                        psinks.append(ps)
                    occ_max = max(occ_max, oc)
                    records.append(dict(
                        type="val_doc", model=name, doc_idx=di, len=int(min(len(doc), 32769)),
                        nll=float(s.sum() / c.sum()),
                        nll_4k_8k=(float(s[3] / c[3]) if c[3] else None),
                        nll_16k_32k=(float(s[5] / c[5]) if c[5] else None),
                        p_sink=ps, occ=oc,
                    ))
                nll_rec = dict(
                    overall=float(S.sum() / C.sum()),
                    bin_4k_8k=(float(S[3] / C[3]) if C[3] else None),
                    bin_16k_32k=(float(S[5] / C[5]) if C[5] else None),
                    mean_p_sink=(sum(psinks) / len(psinks) if psinks else None),
                    occ=occ_max,
                    sec=round(time.perf_counter() - t0, 1),
                )
                summary[name]["nll"] = nll_rec
                print(f"  NLL overall={nll_rec['overall']:.4f} 4k-8k={nll_rec['bin_4k_8k']:.4f} "
                      f"16k-32k={nll_rec['bin_16k_32k']:.4f} p_sink={nll_rec['mean_p_sink']:.4f} "
                      f"occ={occ_max} sec={nll_rec['sec']}", flush=True)
                gate.ok(f"{name}:nll", nll_rec)
            except Exception as exc:  # noqa: BLE001
                gate.err(f"{name}:nll", exc)

            # 2. Natural-text recall
            for lbl, rows in conds:
                key = f"{name}:{lbl}"
                try:
                    t0 = time.perf_counter()
                    gaps, ps, oc = eval_recall_tail512(model, rows, sink_probe, chunk=512, batch_size=16)
                    sc = recall.scores(gaps)
                    rec = dict(margin=float(sc["margin"]), both=int(sc["both"]), pairs=int(sc["pairs"]),
                               correct=int(sc["correct"]), total=int(sc["total"]),
                               p_sink=ps, occ=oc, sec=round(time.perf_counter() - t0, 1))
                    summary[name]["recall"][lbl] = rec
                    print(f"  RECALL {lbl:<18s} margin={rec['margin']:+.4f} "
                          f"both={rec['both']}/{rec['pairs']} correct={rec['correct']}/{rec['total']} "
                          f"p_sink={ps:.4f} occ={oc} sec={rec['sec']}", flush=True)
                    for pi in range(0, len(gaps), 2):
                        records.append(dict(
                            type="recall_pair", model=name, cond=lbl, pair_idx=pi // 2,
                            gap_a=float(gaps[pi]), gap_b=float(gaps[pi + 1]),
                            both=(gaps[pi] > 0.0 and gaps[pi + 1] > 0.0),
                            p_sink=ps, occ=oc,
                        ))
                    gate.ok(key, rec)
                except Exception as exc:  # noqa: BLE001
                    gate.err(key, exc)
            del model
            torch.cuda.empty_cache()

    gate.verify()
    if gate.n_err != 0 or gate.n_ok != len(expected):
        die(f"GATE_DIRTY r8_nat n_ok={gate.n_ok} n_err={gate.n_err} expected={len(expected)}")
    print(f"GATE_CLEAN [r8_nat] n_ok={gate.n_ok} n_err={gate.n_err}", flush=True)

    with out_path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"WROTE {out_path} records={len(records)}", flush=True)
    print("R8_NAT_SUMMARY=" + json.dumps(summary), flush=True)
    print("R8_NAT_OK", flush=True)


def run_bench(args):
    """Track B: 20-step L40S throughput benchmark for NiceFish-1 (25M, CHUNK=512 BPTT + hinge_cos) and AR++."""
    GLOBAL = 65_536
    STEPS_2B = 30_518
    STEPS_50M = 763
    raw = np.memmap(DATA / "train.bin", dtype="<u2", mode="r")
    total_tok = len(raw)

    # Preload 65536 * 22 tokens onto GPU
    need = GLOBAL * 25
    buf = torch.from_numpy(raw[:need].astype(np.int64)).cuda()
    results = {}

    # 1. NiceFish-1 (25M RecCam CHUNK=512, microbatch=8 x 4 accum = 32 lanes x 2048 = 65536 tok/step, live cross-chunk BPTT + hinge_cos)
    # Note: lanes=32 un-accumulated eager OOMs at 44.16 GiB in flex_attention sdpa_dense fallback.
    print("\n===== BENCH: NiceFish-1 (25M, CHUNK=512 live BPTT 4x(8x(4x512=2048)) + hinge_cos) =====", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    nf, _ck, _tag = load_any("exp_r7/s2_arm2.pt")
    nf.train()
    for p in nf.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW([p for p in nf.parameters() if p.requires_grad], lr=1e-4, betas=(0.9, 0.95), fused=True)
    lanes, accum, lane_len, chunk = 8, 4, 2048, 512
    times = []
    for step in range(args.bench_steps + 2):  # 2 warmup steps
        off = step * GLOBAL
        seg = buf[off:off + GLOBAL + 1]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for a in range(accum):
            aoff = a * (lanes * lane_len)
            aseg = seg[aoff:aoff + lanes * lane_len + 1]
            x_full = aseg[:-1].view(lanes, lane_len)
            y_full = aseg[1:].view(lanes, lane_len)
            state = None
            total_loss = 0.0
            for s in range(0, lane_len, chunk):
                x = x_full[:, s:s + chunk].contiguous()
                y = y_full[:, s:s + chunk].contiguous()
                nf._wc, nf._rc = [], {}
                nf._carry_h = None if (s == 0) else nf._carry_h
                nf._carry_ok = None if (s == 0) else nf._carry_ok
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, state = nf._tail(x, rows=chunk, state=state)
                    ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
                    if nf._wc:
                        k_ch = nf._wc[-1]["keys"].float()
                        kf = k_ch[:, ::32]
                        kn = kf / kf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                        gram = torch.einsum("bihd,bjhd->bijh", kn, kn).mean(-1)
                        iu = torch.triu_indices(gram.size(-1), gram.size(-1), 1, device=kn.device)
                        hinge = F.relu(gram[:, iu[0], iu[1]] - 0.30).pow(2).mean()
                    else:
                        hinge = ce.new_zeros(())
                    total_loss = total_loss + (ce + 0.10 * hinge) * (chunk / (lane_len * accum))
            total_loss.backward()
        torch.nn.utils.clip_grad_norm_(nf.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if step >= 2:
            times.append(dt)
    ms_nf = 1000.0 * sum(times) / len(times)
    tps_nf = GLOBAL / (sum(times) / len(times))
    vram_nf = torch.cuda.max_memory_allocated() / (1024 ** 3)
    results["nicefish_25m"] = dict(
        ms_per_step=round(ms_nf, 1), tok_per_sec=round(tps_nf, 0),
        peak_vram_gib=round(vram_nf, 2),
        proj_50m_hrs=round(STEPS_50M * ms_nf / 3.6e6, 3),
        proj_2b_hrs=round(STEPS_2B * ms_nf / 3.6e6, 2),
    )
    print(f"  NiceFish-1: {ms_nf:.1f} ms/step | {tps_nf:,.0f} tok/s | peak_vram={vram_nf:.2f} GiB | "
          f"50M={results['nicefish_25m']['proj_50m_hrs']:.3f}h | 2B={results['nicefish_25m']['proj_2b_hrs']:.2f}h",
          flush=True)
    del nf, opt, state
    torch.cuda.empty_cache()

    # 2. AR++ (matched 25M baseline, 8 lanes x 8192 = 65536 tok/step)
    print("\n===== BENCH: AR++ (25M matched, 8x8192=65536 tok/step) =====", flush=True)
    torch.cuda.reset_peak_memory_stats()
    ar = baselines.build("ar", "cuda").train()
    opt_ar = torch.optim.AdamW(ar.parameters(), lr=1e-3, betas=(0.9, 0.95), fused=True)
    lanes_ar, len_ar = 8, 8192
    times_ar = []
    for step in range(args.bench_steps + 2):
        off = step * GLOBAL
        seg = buf[off:off + GLOBAL + 1]
        x = seg[:-1].view(lanes_ar, len_ar).contiguous()
        y = seg[1:].view(lanes_ar, len_ar).contiguous()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt_ar.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ce, aux, _ = ar(x, y, state=None)
            loss = ce.float() + aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ar.parameters(), 1.0)
        opt_ar.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if step >= 2:
            times_ar.append(dt)
    ms_ar = 1000.0 * sum(times_ar) / len(times_ar)
    tps_ar = GLOBAL / (sum(times_ar) / len(times_ar))
    vram_ar = torch.cuda.max_memory_allocated() / (1024 ** 3)
    results["arpp_25m"] = dict(
        ms_per_step=round(ms_ar, 1), tok_per_sec=round(tps_ar, 0),
        peak_vram_gib=round(vram_ar, 2),
        proj_50m_hrs=round(STEPS_50M * ms_ar / 3.6e6, 3),
        proj_2b_hrs=round(STEPS_2B * ms_ar / 3.6e6, 2),
    )
    print(f"  AR++:       {ms_ar:.1f} ms/step | {tps_ar:,.0f} tok/s | peak_vram={vram_ar:.2f} GiB | "
          f"50M={results['arpp_25m']['proj_50m_hrs']:.3f}h | 2B={results['arpp_25m']['proj_2b_hrs']:.2f}h",
          flush=True)

    results["train_bin_tokens"] = total_tok
    results["epochs_for_2b"] = round(2_000_000_000 / total_tok, 2)
    out_p = Path("exp_r8/out/r8_bench.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print("R8_BENCH=" + json.dumps(results), flush=True)
    print("R8_BENCH_OK", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("nat", "bench", "both"), default="both")
    ap.add_argument("--max-docs", type=int, default=64)
    ap.add_argument("--bench-steps", type=int, default=20)
    ap.add_argument("--out", default="exp_r8/out/r8_nat.jsonl")
    ap.add_argument("--broken", action="store_true")
    args = ap.parse_args()

    if args.broken:
        gate = OkGate(expected_cases=["a", "b"], cell_key=lambda k: k, name="r8_audit_broken")
        gate.ok("a", {})
        gate.err("b", RuntimeError("intentional --broken test"))
        gate.verify()
        if gate.n_err != 0:
            die("GATE_DIRTY r8_audit_broken (expected exit 3)")
        print("BROKEN_SHOULD_HAVE_FAILED", flush=True)
        return 0

    if args.mode in ("nat", "both"):
        run_nat(args)
    if args.mode in ("bench", "both"):
        run_bench(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
