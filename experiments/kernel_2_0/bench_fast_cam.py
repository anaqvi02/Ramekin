#!/usr/bin/env python3
"""Parity + CUDA-event benchmark: orig vs exp_speed/fast_cam.py.
Run once an L40S / RTX 6000 Ada is free (does NOT touch any live job).
"""
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
for _d in (ROOT / "models", ROOT / "scripts", ROOT / "exp_speed"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from cam_write_arm1 import triton_cam_write_g30  # noqa: E402
from fast_cam import triton_cam_read_fast, triton_cam_write_fast  # noqa: E402
from triton_cam_read_g30 import triton_cam_read_g30  # noqa: E402


def bench(fn, warmup=3, iters=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    torch.cuda.reset_peak_memory_stats()
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters, torch.cuda.max_memory_allocated() / (1024 ** 2)


def main():
    torch.manual_seed(0)
    B, N_BLKS, M = 64, 16, 256  # exact G30 training chunk (B=64, 256 tokens, WB=16 -> 16 blocks -> 64 writes)
    S_W = N_BLKS * 4
    dev = "cuda"

    keys = torch.randn(B, S_W, 128, device=dev, requires_grad=True)
    vals = torch.randn(B, S_W, 256, device=dev, requires_grad=True)
    gates = torch.rand(B, S_W, device=dev, requires_grad=True)
    valid = torch.ones(B, S_W, device=dev, dtype=torch.bool)
    keep = torch.ones(B, N_BLKS, device=dev, dtype=torch.bool)
    K_init = torch.zeros(B, M, 128, device=dev, requires_grad=True)
    V_init = torch.zeros(B, M, 256, device=dev, requires_grad=True)
    used_init = torch.zeros(B, M, device=dev)
    prio_init = torch.zeros(B, M, device=dev)
    m_cap = torch.tensor(M, device=dev, dtype=torch.int32)

    def run_write(fn):
        k_s, v_s, u_s, kf, vf, uf, pf = fn(keys, vals, gates, valid, keep, K_init, V_init, used_init, prio_init, m_cap, 1.5)
        loss = (k_s.float().pow(2).mean() + v_s.float().pow(2).mean() + kf.float().pow(2).mean() + vf.float().pow(2).mean())
        loss.backward()
        return k_s.detach(), v_s.detach(), keys.grad.detach().clone(), vals.grad.detach().clone(), gates.grad.detach().clone()

    # Parity check: Write
    for t in (keys, vals, gates, K_init, V_init):
        t.grad = None
    ks0, vs0, gk0, gv0, gg0 = run_write(triton_cam_write_g30)
    for t in (keys, vals, gates, K_init, V_init):
        t.grad = None
    ks1, vs1, gk1, gv1, gg1 = run_write(triton_cam_write_fast)
    print(f"WRITE PARITY: dK_snaps={(ks0-ks1).abs().max():.2e} dV_snaps={(vs0-vs1).abs().max():.2e} "
          f"cos_gk={F.cosine_similarity(gk0.flatten(), gk1.flatten(), dim=0):.6f} "
          f"cos_gv={F.cosine_similarity(gv0.flatten(), gv1.flatten(), dim=0):.6f} "
          f"cos_gg={F.cosine_similarity(gg0.flatten(), gg1.flatten(), dim=0):.6f}")

    # Bench: Write (4 chunks per step)
    def zero_and(fn):
        for t in (keys, vals, gates, K_init, V_init):
            t.grad = None
        run_write(fn)
    ms_w0, mem_w0 = bench(lambda: zero_and(triton_cam_write_g30))
    ms_w1, mem_w1 = bench(lambda: zero_and(triton_cam_write_fast))
    print(f"WRITE BENCH (1 chunk): orig={ms_w0:.2f}ms ({mem_w0:.0f}MiB) | fast={ms_w1:.2f}ms ({mem_w1:.0f}MiB) | "
          f"4x saved={(ms_w0-ms_w1)*4:.1f}ms ({ms_w0/ms_w1:.2f}x) mem_saved={mem_w0-mem_w1:.0f}MiB")

    # Parity & Bench: Read
    qh = torch.randn(B, N_BLKS, 16, 4, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
    Kh = torch.randn(B, N_BLKS, M, 4, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
    Vh = torch.randn(B, N_BLKS, M, 4, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    used = torch.ones(B, N_BLKS, M, device=dev)
    vis = torch.ones(B, N_BLKS, 16, device=dev)

    def run_read(fn):
        for t in (qh, Kh, Vh):
            t.grad = None
        out = fn(qh, Kh, Vh, used, vis)
        out.float().pow(2).mean().backward()
        return out.detach(), qh.grad.detach().clone(), Kh.grad.detach().clone(), Vh.grad.detach().clone()

    o0, dq0, dk0, dv0 = run_read(triton_cam_read_g30)
    o1, dq1, dk1, dv1 = run_read(triton_cam_read_fast)
    print(f"READ PARITY: d_out={(o0-o1).float().abs().max():.2e} "
          f"cos_dq={F.cosine_similarity(dq0.float().flatten(), dq1.float().flatten(), dim=0):.6f} "
          f"cos_dk={F.cosine_similarity(dk0.float().flatten(), dk1.float().flatten(), dim=0):.6f} "
          f"cos_dv={F.cosine_similarity(dv0.float().flatten(), dv1.float().flatten(), dim=0):.6f}")

    ms_r0, mem_r0 = bench(lambda: run_read(triton_cam_read_g30))
    ms_r1, mem_r1 = bench(lambda: run_read(triton_cam_read_fast))
    print(f"READ BENCH (1 call):   orig={ms_r0:.2f}ms ({mem_r0:.0f}MiB) | fast={ms_r1:.2f}ms ({mem_r1:.0f}MiB) | "
          f"8x saved={(ms_r0-ms_r1)*8:.1f}ms ({ms_r0/ms_r1:.2f}x) mem_saved={mem_r0-mem_r1:.0f}MiB")


if __name__ == "__main__":
    main()
