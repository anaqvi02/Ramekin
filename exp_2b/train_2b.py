#!/usr/bin/env python3
"""Phase 1 — Clean matched 2.0B-token (30,518 steps, 100% unique) pretraining on exp_2b/train_2b.bin.

Supports:
  --model g30  (NiceFish-1 25.07M, lanes=64, chunk=512, peak=6e-4, qos_rtx6000_max / rtx6000)
  --model ar   (AR++ 24.94M,       lanes=8,  len=8192,  peak=2.5e-3, normal / l40s)

Features:
- Milestones saved at 500M (step 7629), 1.0B (step 15259), 1.5B (step 22888), 2.0B (step 30518).
- Atomic resume checkpoint every 1000 steps and on SIGTERM/SIGUSR1 (exit 75).
- Auto-eval at 2.0B completion (compute_tail@512 for g30 / logits for ar, gate.n_err == 0):
  64-doc Val-Dev NLL (overall, 4k-8k, 16k-32k, p_sink) + natural-text recall (neutral_L1024/4096/8192, correction_L914).
- NEVER opens, reads, or stats data_8k/test.bin.
"""
import argparse
import hashlib
import json
import math
import os
import random
import signal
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
for _d in (ROOT / "models", ROOT, ROOT / "scripts" / "overnight", ROOT / "scripts" / "cam_phase6"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import baselines  # noqa: E402
import g30 as g30mod  # noqa: E402
import recall  # noqa: E402
from okgate import OkGate  # noqa: E402

DATA = ROOT / "data_8k"
EXP = ROOT / "exp_2b"
TRAIN_BIN = EXP / "train_2b.bin"
IDF_NPY = EXP / "idf_2b.npy"
BUDGET = 2_000_000_000
GLOBAL = 65_536
STEPS = (BUDGET + GLOBAL - 1) // GLOBAL  # 30,518
MILESTONES = {7629: "500m", 15259: "1b", 22888: "1p5b", STEPS: "2b"}
BINS = [(0, 256), (256, 1024), (1024, 4096), (4096, 8192), (8192, 16384), (16384, 32768)]
WANT_RECALL = ["neutral_L1024", "neutral_L4096", "neutral_L8192", "correction_L914"]

STOP = False


def _on_signal(*_):
    global STOP
    STOP = True


def lr_at(step, peak, steps=STEPS, warm=380):
    if step < warm:
        return peak * (step + 1) / warm
    elapsed = step + 1 - warm
    phase = 1.0 if elapsed >= steps - warm else elapsed / max(1, steps - warm)
    return peak * (0.55 + 0.45 * math.cos(math.pi * phase))


def atomic_save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def make_optimizer(model, peak):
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
        lr=peak, betas=(0.9, 0.95), fused=True,
    )


def build_model(name):
    if name == "g30":
        prior = torch.from_numpy(np.load(IDF_NPY)).float()
        model = g30mod.build(prior, "cuda")
    elif name == "ar":
        model = baselines.build("ar", "cuda")
    else:
        raise ValueError(f"unknown model: {name}")
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"built {name} params={params:,}", flush=True)
    return model.train(), params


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
def eval_model(name, ckpt_path, out_json):
    """Auto-eval using compute_tail@512 (for g30 via RecCam wb=16) or logits (for ar)."""
    print(f"\n===== AUTO-EVAL {name} ({ckpt_path}) =====", flush=True)
    docs = load_val_docs(max_docs=64)
    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if name == "g30":
        from camrec import RecCam
        model = RecCam(wb=16, vocab_ptr=False, theta_admit=0.0, anchor=0, key_at_name=0)
        model.load_state_dict(ck["model"], strict=True)
        model = model.to("cuda").eval()
        model.CHUNK = 512
    else:
        model = baselines.build("ar", "cuda").eval()
        model.load_state_dict(ck["model"], strict=True)

    gate = OkGate(expected_cases=["nll", "recall"], cell_key=lambda k: k, name=f"eval_{name}_2b")
    res = dict(model=name, ckpt=str(ckpt_path), step=ck.get("step"), scored=ck.get("scored"))
    with torch.compiler.set_stance("force_eager"):
        # 1. Val-Dev NLL
        try:
            t0 = time.perf_counter()
            S = np.zeros(len(BINS), dtype=np.float64)
            C = np.zeros(len(BINS), dtype=np.int64)
            psinks = []
            sink = SinkProbe()
            for doc in docs:
                max_len = min(len(doc), 32769)
                seq = torch.from_numpy(doc[:max_len].astype(np.int64)).cuda()
                n_tgt = max_len - 1
                state = None
                if name == "g30":
                    sink.reset()
                    model.reader_hook = sink
                    model._wc, model._rc = [], {}
                    model._carry_h = None
                    model._carry_ok = None
                    chunk = 512
                else:
                    chunk = 4096
                for start in range(0, n_tgt, chunk):
                    end = min(start + chunk, n_tgt)
                    n = end - start
                    x = seq[start:end][None].contiguous()
                    y = seq[start + 1:end + 1]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        if name == "g30":
                            logits, state = model._tail(x, rows=n, state=state)
                        else:
                            logits, state = model.logits(x, state)
                    loss = F.cross_entropy(logits[0, :n].float(), y, reduction="none").double().cpu().numpy()
                    pos = np.arange(start, end)
                    for bi, (lo, hi) in enumerate(BINS):
                        m = (pos >= lo) & (pos < hi)
                        if m.any():
                            S[bi] += loss[m].sum()
                            C[bi] += int(m.sum())
                if name == "g30":
                    if sink.mean is not None:
                        psinks.append(sink.mean)
                    model.reader_hook = None
                    model._wc, model._rc = [], {}
                    model._carry_h = None
                    model._carry_ok = None
            res["nll"] = dict(
                overall=float(S.sum() / C.sum()),
                bin_4k_8k=float(S[3] / C[3]) if C[3] else None,
                bin_16k_32k=float(S[5] / C[5]) if C[5] else None,
                mean_p_sink=(sum(psinks) / len(psinks)) if psinks else None,
                sec=round(time.perf_counter() - t0, 1),
            )
            print(f"  NLL overall={res['nll']['overall']:.4f} 4k-8k={res['nll']['bin_4k_8k']:.4f} "
                  f"16k-32k={res['nll']['bin_16k_32k']:.4f} p_sink={res['nll']['mean_p_sink']}", flush=True)
            gate.ok("nll", res["nll"])
        except Exception as e:  # noqa: BLE001
            gate.err("nll", e)

        # 2. Natural-text recall
        try:
            rec = {}
            sink = SinkProbe()
            for lbl, rows in recall.conditions(tok, count=32):
                if lbl not in WANT_RECALL:
                    continue
                if name == "g30":
                    sink.reset()
                    model.reader_hook = sink
                gaps = []
                bs = 16 if name == "g30" else 8
                for st in range(0, len(rows), bs):
                    batch = rows[st:st + bs]
                    x = torch.tensor([r[0] for r in batch], dtype=torch.long, device="cuda")
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        if name == "g30":
                            lg, _ = model.compute_tail(x, rows=1)
                        else:
                            lg, _ = model.logits(x, None)
                    pick = torch.tensor([[r[1], r[2]] for r in batch], device="cuda")
                    v = lg[:, -1].float().gather(-1, pick)
                    gaps.extend((v[:, 0] - v[:, 1]).cpu().tolist())
                    if name == "g30":
                        model.sel_logit = model.sel_elig = model.probe = None
                        model._wc, model._rc = [], {}
                if name == "g30":
                    model.reader_hook = None
                sc = recall.scores(gaps)
                rec[lbl] = dict(margin=float(sc["margin"]), both=int(sc["both"]),
                                pairs=int(sc["pairs"]), correct=int(sc["correct"]),
                                total=int(sc["total"]), p_sink=sink.mean if name == "g30" else None)
                print(f"  RECALL {lbl:<18s} margin={sc['margin']:+.4f} both={sc['both']}/32 "
                      f"p_sink={rec[lbl]['p_sink']}", flush=True)
            res["recall"] = rec
            gate.ok("recall", rec)
        except Exception as e:  # noqa: BLE001
            gate.err("recall", e)

    gate.verify()
    if gate.n_err != 0 or gate.n_ok != 2:
        print(f"GATE_DIRTY eval_{name}_2b n_ok={gate.n_ok} n_err={gate.n_err}", flush=True)
        sys.exit(3)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(res, indent=2))
    print(f"EVAL_{name.upper()}_2B_OK " + json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("g30", "ar"), required=True)
    ap.add_argument("--peak-lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=1409)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGUSR1, _on_signal)

    name = args.model
    peak = args.peak_lr if args.peak_lr is not None else (0.0006 if name == "g30" else 0.0025)
    lanes = 64 if name == "g30" else 8
    width = GLOBAL // lanes  # g30: 1024; ar: 8192
    chunk = 512 if name == "g30" else width
    ck_dir = EXP / "ckpts"
    ck_dir.mkdir(parents=True, exist_ok=True)
    resume_path = ck_dir / f"{name}_2b_latest.pt"
    out_json = EXP / "out" / f"{name}_2b_eval.json"

    if args.eval_only:
        eval_model(name, ck_dir / f"{name}_2b.pt", out_json)
        return 0

    print(f"TRAIN_2B start model={name} peak={peak} lanes={lanes} width={width} chunk={chunk} "
          f"GLOBAL={GLOBAL} STEPS={STEPS} BUDGET={BUDGET} bin={TRAIN_BIN}", flush=True)
    assert TRAIN_BIN.exists(), f"Missing {TRAIN_BIN}"
    raw = np.memmap(TRAIN_BIN, dtype="<u2", mode="r")
    lane_len = len(raw) // lanes
    assert lane_len * lanes >= BUDGET + lanes * 2, f"train_2b.bin too small: {len(raw)}"
    print(f"memmap tokens={len(raw):,} lane_len={lane_len:,}", flush=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model, params = build_model(name)
    opt = make_optimizer(model, peak)

    first, state, elapsed = 0, None, 0.0
    if resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        first = int(ck["step"])
        if first >= STEPS:
            print(f"already completed at step={first}, running eval", flush=True)
            del model, opt, ck
            torch.cuda.empty_cache()
            eval_model(name, ck_dir / f"{name}_2b.pt", out_json)
            return 0
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = torch.utils._pytree.tree_map_only(torch.Tensor, lambda t: t.cuda(), ck["state"])
        torch.set_rng_state(ck["cpu"])
        torch.cuda.set_rng_state(ck["gpu"])
        random.setstate(ck["random"])
        np.random.set_state(ck["numpy"])
        elapsed = float(ck["elapsed"])
        print(f"RESUMED {name} at step={first} elapsed={elapsed:.1f}s", flush=True)
        del ck

    def save_ckpt(path, step, seen):
        atomic_save(path, dict(
            model=model.state_dict(), opt=opt.state_dict(),
            step=step, scored=seen, state=state, elapsed=elapsed + (time.monotonic() - start),
            random=random.getstate(), cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state(),
            numpy=np.random.get_state(),
            contract=dict(name=name, peak=peak, params=params, batch=GLOBAL, budget=BUDGET, warmup=380, seed=args.seed),
        ))

    # Pre-allocated staging arrays for fast contiguous lane slicing
    x_cpu = np.empty((lanes, width), dtype=np.int64)
    y_cpu = np.empty((lanes, width), dtype=np.int64)
    torch.cuda.synchronize()
    start = last = time.monotonic()
    seen = prev_seen = first * GLOBAL
    losses = []

    for step in range(first, STEPS):
        lr = lr_at(step, peak)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)

        off = step * width
        n_tok = min(width, lane_len - off - 1)
        if n_tok <= 0:
            raise RuntimeError(f"Exhausted lane_len at step={step}")
        for li in range(lanes):
            base = li * lane_len + off
            x_cpu[li, :n_tok] = raw[base:base + n_tok]
            y_cpu[li, :n_tok] = raw[base + 1:base + n_tok + 1]
        if n_tok < width:
            x_cpu[:, n_tok:] = 0
            y_cpu[:, n_tok:] = -100

        x_full = torch.from_numpy(x_cpu).cuda(non_blocking=True)
        y_full = torch.from_numpy(y_cpu).cuda(non_blocking=True)
        target = min(GLOBAL, BUDGET - seen)
        nll = 0.0
        for s in range(0, n_tok, chunk):
            e = min(s + chunk, n_tok)
            xc = x_full[:, s:e].contiguous()
            yc = y_full[:, s:e].contiguous()
            count = (e - s) * lanes
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ce, aux, state = model(xc, yc, state=state)
                loss = (ce.float() + aux) * (count / target)
            loss.backward()
            nll = nll + ce.detach().float() * (count / target)

        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        val = nll.item()
        if not math.isfinite(val):
            raise FloatingPointError(f"non-finite nll step={step}: {val}")
        opt.step()
        losses.append(val)
        seen += min(n_tok * lanes, BUDGET - seen)
        done = step + 1

        if done - first in (1, 5) or done % args.log_every == 0 or done == STEPS or STOP:
            torch.cuda.synchronize()
            now = time.monotonic()
            tps = (seen - prev_seen) / max(now - last, 1e-6)
            print(json.dumps(dict(
                model=name, step=done, total_steps=STEPS, scored=seen,
                nll=round(val, 4), mean100=round(float(np.mean(losses[-100:])), 4),
                lr=lr, norm=round(float(norm.item()), 4), tps=round(tps, 0),
                elapsed=round(elapsed + now - start, 1),
                peak_gib=round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
            )), flush=True)
            last, prev_seen = now, seen

        if done in MILESTONES:
            tag = MILESTONES[done]
            mpath = ck_dir / f"{name}_2b_{tag}.pt"
            save_ckpt(mpath, done, seen)
            print(f"MILESTONE_SAVED {mpath} step={done} scored={seen}", flush=True)
            if done == STEPS:
                save_ckpt(ck_dir / f"{name}_2b.pt", done, seen)
                save_ckpt(resume_path, done, seen)
        elif done % args.save_every == 0 or STOP:
            save_ckpt(resume_path, done, seen)

        if STOP and done != STEPS:
            print(f"SIGNAL_STOP saved resume at step={done}", flush=True)
            return 75

    print(f"TRAIN_2B_DONE model={name} steps={STEPS} scored={seen} sec={elapsed+time.monotonic()-start:.1f}", flush=True)
    del model, opt, state
    torch.cuda.empty_cache()
    eval_model(name, ck_dir / f"{name}_2b.pt", out_json)
    print(f"PHASE1_{name.upper()}_2B_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
