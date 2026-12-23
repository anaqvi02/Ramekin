#!/usr/bin/env python3
"""exp_speed/bench_k20_wins.py — Measure exact fwd+bwd ms/step on RTX 6000 Ada for:
  A) Baseline compiled G30 (806.8 ms, 81k tok/s)
  B) Static cached block_mask (kills 26.9ms fwd make_block_mask)
  C) Bypass cortex_blocks (measures exact TOTAL fwd+bwd cost of ParallelBlockCortex!)
  D) No-cortex + static block_mask + triton_cam_read_fast (Kernel 2.0 ceiling!)
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
for _d in (ROOT / "models", ROOT / "scripts", ROOT, ROOT / "exp_speed"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import g30 as g30mod  # noqa: E402
from fast_cam import triton_cam_read_fast  # noqa: E402


def measure_step(model, x, y, warmup=2, iters=6, label=""):
    for _ in range(warmup):
        state = None
        model.zero_grad(set_to_none=True)
        for _c in range(4):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ce, aux, state = model(x, y, state=state)
                ((ce.float() + aux) * 0.25).backward()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.reset_peak_memory_stats()
    s.record()
    for _ in range(iters):
        state = None
        model.zero_grad(set_to_none=True)
        for _c in range(4):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ce, aux, state = model(x, y, state=state)
                ((ce.float() + aux) * 0.25).backward()
    e.record()
    torch.cuda.synchronize()
    ms = s.elapsed_time(e) / iters
    tps = 65536.0 / (ms / 1000.0)
    gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"  {label:<42s}: {ms:6.1f} ms/step | {tps:9,.0f} tok/s | {gib:5.2f} GiB", flush=True)
    return ms, tps, gib


def main():
    torch.manual_seed(0)
    prior = torch.from_numpy(np.load(ROOT / "data_8k/idf.npy")).float()
    B, T = 64, 256
    x = torch.randint(1, 8192, (B, T), device="cuda")
    y = torch.randint(1, 8192, (B, T), device="cuda")

    # 1. Baseline compiled G30
    m = g30mod.build(prior, "cuda").train()
    ms_base, _, _ = measure_step(m, x, y, warmup=2, iters=6, label="A) Baseline compiled G30")

    # 2. + Cached static block_mask (exact when no EOS boundary in chunk)
    orig_mbm = m.make_block_mask
    cached_bm = {}
    def fast_mbm(ctx):
        key = (ctx.shape, ctx.device)
        if key not in cached_bm:
            cached_bm[key] = orig_mbm(ctx)
        return cached_bm[key]
    m.make_block_mask = fast_mbm
    ms_bm, _, _ = measure_step(m, x, y, warmup=1, iters=6, label="B) + Static block_mask")

    # 3. + BF16 Tensor-Core cam_read_fast
    import triton_cam_read_g30 as r_mod
    g30mod.triton_cam_read_g30 = triton_cam_read_fast
    r_mod.triton_cam_read_g30 = triton_cam_read_fast
    ms_read, _, _ = measure_step(m, x, y, warmup=1, iters=6, label="C) + triton_cam_read_fast (BF16 TC)")

    # 4. + Bypass cortex_blocks (reveals exact fwd+bwd cortex cost & true no-cortex ceiling!)
    def zero_cortex(z, segment, good, state):
        return z.new_zeros(z.shape[0], z.shape[1], m.cortex.r_dim), state, z.new_zeros(())
    m.cortex_blocks = zero_cortex
    ms_nocort, _, _ = measure_step(m, x, y, warmup=2, iters=10, label="D) + cortex bypassed (CEILING)")

    # 5. Also check CHUNK=512 (2x512 = 1024) without cortex!
    x512 = torch.randint(1, 8192, (B, 512), device="cuda")
    y512 = torch.randint(1, 8192, (B, 512), device="cuda")
    cached_bm.clear()
    def measure_512(model, warmup=2, iters=10):
        for _ in range(warmup):
            state = None
            model.zero_grad(set_to_none=True)
            for _c in range(2):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ce, aux, state = model(x512, y512, state=state)
                    ((ce.float() + aux) * 0.5).backward()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.reset_peak_memory_stats()
        s.record()
        for _ in range(iters):
            state = None
            model.zero_grad(set_to_none=True)
            for _c in range(2):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ce, aux, state = model(x512, y512, state=state)
                    ((ce.float() + aux) * 0.5).backward()
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e) / iters
        tps = 65536.0 / (ms / 1000.0)
        gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"  {'E) CHUNK=512 (2x512), no-cortex':<42s}: {ms:6.1f} ms/step | {tps:9,.0f} tok/s | {gib:5.2f} GiB", flush=True)
    measure_512(m)

    print(f"\nSUMMARY (RTX 6000 Ada): cortex_fwd+bwd = {ms_read - ms_nocort:.1f} ms/step ({(ms_read-ms_nocort)/ms_base*100:.1f}% of TOTAL step!)", flush=True)
    print("BENCH_K20_WINS_OK", flush=True)


if __name__ == "__main__":
    main()
