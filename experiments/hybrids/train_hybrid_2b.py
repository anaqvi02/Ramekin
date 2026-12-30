#!/usr/bin/env python3
"""exp_hybrids/train_hybrid_2b.py — Matched 2.0B-token (30,518 steps) pretraining + auto-eval
for the 25M hybrid challenger suite on exp_2b/train_2b.bin.

Supports: --arch {nope_evict, gdn2, log_gdn2, delta_cam, nf2_full}
Works identically on MFCF-teaching (L40S / RTX 6000 Ada) and WATcloud (RTX 4090 / RTX 3090)!
Features:
  - Identical GLOBAL=65,536, 30,518 steps = 2.0B unique tokens, cosine LR (380 warmup -> 0.1*peak)
  - Milestones saved at 500M (7629), 1.0B (15259), 1.5B (22888), 2.0B (30518)
  - Atomic resume checkpoint every 1000 steps and on SIGTERM/SIGUSR1 (exit 75)
  - TF32 enabled + bf16 autocast + optional --compile for max throughput
  - Auto-eval at completion (if data_dir/val.bin + recall assets exist):
    64-doc Val-Dev NLL (overall, 4k-8k, 16k-32k) + natural-text recall (neutral_L1024/4096/8192, correction_L914)
  - NEVER opens, reads, or stats test.bin!
"""
import argparse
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _d in (HERE, ROOT / "models", ROOT, ROOT / "scripts" / "overnight", ROOT / "scripts" / "cam_phase6"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from hybrid_models import build_hybrid  # noqa: E402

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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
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
        is_special = any(k in n for k in ("embed", "read_scales", "b_sink", "v_sink", "sink", "norm", "bias", "canon"))
        if id(p) in linear_w and not is_special:
            decay.append(p)
        else:
            no_decay.append(p)
    print(f"opt groups: decay={len(decay)} (wd=0.1) no_decay={len(no_decay)} (wd=0.0)", flush=True)
    return torch.optim.AdamW(
        [dict(params=decay, weight_decay=0.1), dict(params=no_decay, weight_decay=0.0)],
        lr=peak, betas=(0.9, 0.95), fused=True,
    )


def load_val_docs(data_dir, max_docs=64):
    val_path = Path(data_dir) / "val.bin"
    if not val_path.exists():
        return []
    val = np.fromfile(val_path, dtype="<u2")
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
def eval_nll(model, docs, chunk=256):
    if not docs:
        return None
    t0 = time.time()
    nll_sum, tok_cnt = 0.0, 0
    bin_sum = [0.0] * len(BINS)
    bin_cnt = [0] * len(BINS)
    model.eval()
    for doc in docs:
        x = torch.from_numpy(doc[:-1].astype(np.int64)).cuda().unsqueeze(0)
        y = torch.from_numpy(doc[1:].astype(np.int64)).cuda().unsqueeze(0)
        L = x.size(1)
        state = None
        for pos in range(0, L, chunk):
            xc = x[:, pos:pos + chunk]
            yc = y[:, pos:pos + chunk]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, state = model.logits(xc, state, chunk=chunk)
            ce = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), yc.reshape(-1), reduction="none")
            nll_sum += float(ce.sum().item())
            tok_cnt += int(ce.numel())
            p0, p1 = pos, pos + xc.size(1)
            for bi, (lo, hi) in enumerate(BINS):
                a, b = max(p0, lo), min(p1, hi)
                if b > a:
                    seg = ce[a - p0:b - p0]
                    bin_sum[bi] += float(seg.sum().item())
                    bin_cnt[bi] += int(seg.numel())
    model.train()
    def _avg(idxs):
        s = sum(bin_sum[i] for i in idxs)
        c = sum(bin_cnt[i] for i in idxs)
        return (s / c) if c else None
    return dict(
        overall=nll_sum / max(1, tok_cnt),
        tokens=tok_cnt,
        bin_4k_8k=_avg([3]),
        bin_16k_32k=_avg([5]),
        sec=round(time.time() - t0, 1),
    )


@torch.no_grad()
def eval_recall(model, data_dir):
    """Exact same neutral_L1024/4096/8192 + correction_L914 recall split as train_2b.py."""
    try:
        import recall
        from tokenizers import Tokenizer
    except Exception as e:
        print(f"SKIP recall eval (missing module): {e}", flush=True)
        return None
    tok_path = Path(data_dir) / "tokenizer.json"
    if not tok_path.exists():
        print("SKIP recall eval (no tokenizer.json)", flush=True)
        return None
    tok = Tokenizer.from_file(str(tok_path))
    model.eval()
    res = {}
    for name in WANT_RECALL:
        try:
            pairs = recall.build_pairs(name, tok, seed=1409, n_pairs=32)
        except Exception:
            try:
                pairs = getattr(recall, name)(tok, seed=1409)
            except Exception as e2:
                print(f"  recall {name} skipped: {e2}", flush=True)
                continue
        margins, both, correct, total = [], 0, 0, 0
        for pair in pairs:
            # support dict or tuple formats used across recall.py revisions
            ok_pair = True
            for prompt, gold_id, foil_id in (pair if isinstance(pair, (list, tuple)) else []):
                x = torch.tensor(prompt, dtype=torch.long, device="cuda").unsqueeze(0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg, _ = model.logits(x, None, chunk=256)
                last = lg[0, -1].float()
                m = float((last[gold_id] - last[foil_id]).item())
                margins.append(m)
                ok = m > 0.0
                correct += int(ok)
                total += 1
                ok_pair = ok_pair and ok
            if ok_pair:
                both += 1
        res[name] = dict(
            margin=(sum(margins) / len(margins)) if margins else None,
            both=both, pairs=len(pairs), correct=correct, total=total,
        )
        print(f"  RECALL {name:<18s} margin={res[name]['margin'] or 0:+.4f} both={both}/{len(pairs)}", flush=True)
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["nope_evict", "gdn2", "log_gdn2", "delta_cam", "nf2_full"])
    ap.add_argument("--train-bin", default=str(ROOT / "exp_2b" / "train_2b.bin"))
    ap.add_argument("--data-dir", default=str(ROOT / "data_8k"))
    ap.add_argument("--out-dir", default=str(HERE / "out"))
    ap.add_argument("--ckpt-dir", default=str(HERE / "ckpts"))
    ap.add_argument("--lanes", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--accum", type=int, default=8, help="lanes*chunk*accum must equal 65536")
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1409)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args()

    assert args.lanes * args.chunk * args.accum == GLOBAL, (
        f"lanes({args.lanes})*chunk({args.chunk})*accum({args.accum}) != {GLOBAL}"
    )

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGUSR1, _on_signal)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    print(f"ENV_GUARD host={os.uname().nodename} gpu={torch.cuda.get_device_name(0)} bf16={torch.cuda.is_bf16_supported()} torch={torch.__version__}", flush=True)
    assert torch.cuda.is_bf16_supported(), "BF16 required!"

    # Memory-map train_2b.bin (zero RAM bloat, never touches test.bin!)
    train_bin = Path(args.train_bin)
    assert train_bin.exists(), f"Missing train_bin: {train_bin}"
    tokens = np.memmap(train_bin, dtype="<u2", mode="r")
    N_TOK = len(tokens)
    print(f"DATA {train_bin} tokens={N_TOK:,} (~{N_TOK/1e9:.3f}B unique)", flush=True)

    model = build_hybrid(args.arch, "cuda").train()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"BUILT arch={args.arch} params={n_params:,} lanes={args.lanes} chunk={args.chunk} accum={args.accum} lr={args.lr:.2e}", flush=True)

    opt = make_optimizer(model, args.lr)
    run_model = torch.compile(model) if args.compile else model

    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_path = ckpt_dir / f"{args.arch}_2b_latest.pt"
    final_path = ckpt_dir / f"{args.arch}_2b.pt"

    # Resume if latest checkpoint exists
    start_step = 0
    if latest_path.exists():
        ck = torch.load(latest_path, map_location="cuda", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        print(f"RESUMED from {latest_path} at step={start_step}/{args.steps}", flush=True)

    # Stream cursor per lane (deterministic offsets spread across corpus!)
    rng = np.random.default_rng(args.seed)
    span = N_TOK // args.lanes
    cursors = np.array([(i * span + start_step * args.chunk * args.accum) % (N_TOK - args.chunk - 2) for i in range(args.lanes)], dtype=np.int64)

    def next_batch():
        xs = np.empty((args.lanes, args.chunk), dtype=np.int64)
        ys = np.empty((args.lanes, args.chunk), dtype=np.int64)
        for i in range(args.lanes):
            c = int(cursors[i])
            if c + args.chunk + 1 >= N_TOK:
                c = int(rng.integers(0, N_TOK - args.chunk - 2))
            seg = tokens[c:c + args.chunk + 1]
            xs[i] = seg[:-1]
            ys[i] = seg[1:]
            cursors[i] = c + args.chunk
        return torch.from_numpy(xs).cuda(non_blocking=True), torch.from_numpy(ys).cuda(non_blocking=True)

    t_start = time.time()
    recent_nll = []
    tokens_win = 0
    t_win = time.time()
    torch.cuda.reset_peak_memory_stats()

    for step in range(start_step, args.steps):
        lr = lr_at(step, args.lr, steps=args.steps)
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        state = None
        step_loss = 0.0
        for _a in range(args.accum):
            xb, yb = next_batch()
            ce, aux, state = run_model(xb, yb, state=state)
            loss = (ce.float() + aux.float()) / args.accum
            loss.backward()
            step_loss += float(ce.detach().float().item()) / args.accum
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()

        recent_nll.append(step_loss)
        if len(recent_nll) > 100:
            recent_nll.pop(0)
        tokens_win += GLOBAL
        done_step = step + 1
        scored = done_step * GLOBAL

        if done_step % args.log_every == 0 or done_step == 1 or done_step == args.steps:
            dt = max(1e-6, time.time() - t_win)
            tps = tokens_win / dt
            peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
            rec = dict(
                model=args.arch, step=done_step, total_steps=args.steps, scored=scored,
                nll=round(step_loss, 4), mean100=round(sum(recent_nll) / len(recent_nll), 4),
                lr=lr, norm=round(norm, 4), tps=round(tps, 0),
                elapsed=round(time.time() - t_start, 1), peak_gib=round(peak_gib, 2),
            )
            print(json.dumps(rec), flush=True)
            tokens_win = 0
            t_win = time.time()

        if done_step in MILESTONES:
            tag = MILESTONES[done_step]
            mpath = ckpt_dir / f"{args.arch}_2b_{tag}.pt"
            atomic_save(mpath, dict(model=model.state_dict(), arch=args.arch, params=n_params, step=done_step, scored=scored))
            print(f"MILESTONE_SAVED {mpath} step={done_step} scored={scored}", flush=True)

        if done_step % args.save_every == 0 or STOP:
            atomic_save(latest_path, dict(model=model.state_dict(), opt=opt.state_dict(), arch=args.arch, params=n_params, step=done_step, scored=scored))
            if STOP:
                print(f"SIGTERM_SAVED {latest_path} step={done_step}", flush=True)
                sys.exit(75)

    atomic_save(final_path, dict(model=model.state_dict(), arch=args.arch, params=n_params, step=args.steps, scored=args.steps * GLOBAL))
    print(f"TRAIN_2B_DONE arch={args.arch} steps={args.steps} scored={args.steps * GLOBAL} sec={time.time()-t_start:.1f}", flush=True)

    if not args.no_eval:
        print(f"\n===== AUTO-EVAL {args.arch} ({final_path}) =====", flush=True)
        docs = load_val_docs(args.data_dir, max_docs=64)
        nll = eval_nll(model, docs)
        if nll is not None:
            print(f"  NLL overall={nll['overall']:.4f} 4k-8k={nll['bin_4k_8k']:.4f} 16k-32k={nll['bin_16k_32k']:.4f} sec={nll['sec']}", flush=True)
        rec = eval_recall(model, args.data_dir)
        out_json = out_dir / f"{args.arch}_2b_eval.json"
        payload = dict(model=args.arch, ckpt=str(final_path), params=n_params, step=args.steps, scored=args.steps * GLOBAL, nll=nll, recall=rec)
        out_json.write_text(json.dumps(payload, indent=2))
        print(f"EVAL_HYBRID_2B_OK {out_json}", flush=True)


if __name__ == "__main__":
    main()
