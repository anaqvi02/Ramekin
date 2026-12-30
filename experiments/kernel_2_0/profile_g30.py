#!/usr/bin/env python3
"""exp_speed/profile_g30.py — Exact CUDA-event breakdown of 1 compiled G30 training step (B=64, 4x256=1024).
Identifies where EVERY millisecond of the ~800ms step on RTX 6000 Ada is actually spent.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
for _d in (ROOT / "models", ROOT / "scripts", ROOT):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import g30 as g30mod  # noqa: E402
from triton_ce import triton_cross_entropy  # noqa: E402


def timed(fn, iters=10, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main():
    torch.manual_seed(0)
    prior = torch.from_numpy(np.load(ROOT / "data_8k/idf.npy")).float()
    model = g30mod.build(prior, "cuda").train()
    B, T = 64, 256
    x = torch.randint(1, 8192, (B, T), device="cuda")
    y = torch.randint(1, 8192, (B, T), device="cuda")

    # Instrument sub-methods via lightweight CUDA events
    buckets = {}
    def wrap_method(obj, name, key):
        orig = getattr(obj, name)
        def wrapped(*a, **kw):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            out = orig(*a, **kw)
            e.record()
            buckets.setdefault(key, []).append((s, e))
            return out
        setattr(obj, name, wrapped)

    wrap_method(model, "make_block_mask", "make_block_mask")
    wrap_method(model, "cortex_blocks", "cortex_blocks")
    wrap_method(model, "write_cam", "write_cam")
    wrap_method(model, "read_cam", "read_cam")

    # Warmup compile (3 full steps of 4 chunks)
    print("Warming up compiled G30 (2 steps x 4 chunks)...", flush=True)
    t_w = time.perf_counter()
    for _ in range(2):
        state = None
        model.zero_grad(set_to_none=True)
        for _c in range(4):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ce, aux, state = model(x, y, state=state)
                (ce.float() + aux).backward()
    torch.cuda.synchronize()
    print(f"Warmup done in {time.perf_counter()-t_w:.1f}s", flush=True)

    # Timed 5 full steps
    buckets.clear()
    step_s = torch.cuda.Event(enable_timing=True)
    step_e = torch.cuda.Event(enable_timing=True)
    fwd_ms = []
    bwd_ms = []
    tot_ms = []
    for _ in range(5):
        state = None
        model.zero_grad(set_to_none=True)
        step_s.record()
        f_acc = b_acc = 0.0
        for _c in range(4):
            fs, fe = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            bs, be = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            fs.record()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ce, aux, state = model(x, y, state=state)
                loss = (ce.float() + aux) * 0.25
            fe.record()
            bs.record()
            loss.backward()
            be.record()
            torch.cuda.synchronize()
            f_acc += fs.elapsed_time(fe)
            b_acc += bs.elapsed_time(be)
        step_e.record()
        torch.cuda.synchronize()
        fwd_ms.append(f_acc)
        bwd_ms.append(b_acc)
        tot_ms.append(step_s.elapsed_time(step_e))

    mean_tot = sum(tot_ms) / len(tot_ms)
    mean_fwd = sum(fwd_ms) / len(fwd_ms)
    mean_bwd = sum(bwd_ms) / len(bwd_ms)
    print(f"\n===== G30 STEP BREAKDOWN (B=64, 4x256=1024, {65536/(mean_tot/1000):,.0f} tok/s) =====")
    print(f"  TOTAL: {mean_tot:.1f} ms/step  (fwd={mean_fwd:.1f}ms, bwd={mean_bwd:.1f}ms)")
    print("  --- Forward sub-component totals per step (5-step avg) ---")
    sum_sub = 0.0
    for k in ["make_block_mask", "cortex_blocks", "write_cam", "read_cam"]:
        evs = buckets.get(k, [])
        ms = sum(s.elapsed_time(e) for s, e in evs) / 5.0
        sum_sub += ms
        print(f"    {k:<18s}: {ms:6.2f} ms  ({len(evs)//5} calls/step, {ms/max(mean_fwd,1e-6)*100:4.1f}% of fwd)")
    print(f"    {'rest (SWA+MLP+CE)':<18s}: {mean_fwd - sum_sub:6.2f} ms  ({(mean_fwd-sum_sub)/max(mean_fwd,1e-6)*100:4.1f}% of fwd)")

    # Quick microbench of LM head + triton_ce alone vs fused_lm_head_ce
    h = torch.randn(B, T, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    nw = torch.ones(512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ew = torch.randn(8192, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    def orig_head():
        h.grad = nw.grad = ew.grad = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = F.linear(F.rms_norm(h, (512,), nw, 1e-5), ew)
            loss = triton_cross_entropy(lg, y) / y.numel()
        loss.backward()
    from fast_backbone import fused_lm_head_ce
    def fast_head():
        h.grad = nw.grad = ew.grad = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = fused_lm_head_ce(h, nw, ew, y, scale=1.0 / y.numel(), chunk_size=1024)
        loss.backward()
    mh0 = timed(orig_head)
    mh1 = timed(fast_head)
    print(f"\n  LM HEAD + CE (4x/step): orig={mh0*4:.1f}ms | fused={mh1*4:.1f}ms | saved={(mh0-mh1)*4:.1f}ms")
    print("PROFILE_G30_OK")


if __name__ == "__main__":
    main()
