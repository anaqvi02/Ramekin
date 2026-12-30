#!/usr/bin/env python3
"""exp_speed/bench_k20_v2.py — Stack ALL Kernel 2.0 wins end-to-end on RTX 6000 Ada:
  B) NiceFish 2.0 v1 (Triton cortex + static block_mask)               [136.8k tok/s]
  C) + triton_cam_write_fast (kills 1.54GB/chunk K_hist/V_hist!)
  D) + triton_cam_read_fast (BF16 Tensor-Core read)
  E) + zero-norm skip on K_snaps (safe_l2_norm on 128MB/chunk K_snaps!)
  F) + TF32 (set_float32_matmul_precision='high')
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
for _d in (ROOT / "models", ROOT / "scripts", ROOT, ROOT / "exp_speed"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import g30 as g30mod  # noqa: E402
from g27 import block_masks, safe_l2_norm  # noqa: E402
from bench_k20_e2e import measure_step, patch_g30_k20  # noqa: E402
from fast_cam import triton_cam_read_fast, triton_cam_write_fast  # noqa: E402


def make_fast_write_cam(m, skip_knorm=False):
    def fast_write_cam(z, segment, good, state):
        cam = m.cam
        b, n, _ = z.shape
        visible, eligible, keep = block_masks(segment, good, 16)
        h = cam.w_norm(z)
        keys = safe_l2_norm(cam.k_proj(h).reshape(b, n, 4, 32)).flatten(2)
        values = cam.v_norm(cam.v_proj(h))
        gate = cam.salience_proj(h).squeeze(-1).float().sigmoid()
        score = gate.reshape_as(eligible).masked_fill(~eligible, -torch.inf)
        top = score.argsort(descending=True, stable=True)[..., :4].sort().values
        valid = eligible.gather(2, top).flatten(1)
        idx = (top + 16 * torch.arange(n // 16, device=z.device)[None, :, None]).flatten(1)
        keys = keys.gather(1, idx[..., None].expand(-1, -1, 128))
        values = values.gather(1, idx[..., None].expand(-1, -1, 256))
        if state is None:
            state = cam.init_state(b, z.device, torch.float32)
        k, v, used, *final = triton_cam_write_fast(
            keys.float(), values.float(), gate.gather(1, idx), valid, keep,
            state["K"], state["V"], state["used"], state["prio"],
            m.capacity, cam.theta_hit)
        new = {name: t.detach() for name, t in zip(("K", "V", "used", "prio"), final, strict=True)}
        k_out = k.unflatten(-1, (4, 32)) if skip_knorm else safe_l2_norm(k.unflatten(-1, (4, 32)))
        snaps = (k_out, v.unflatten(-1, (4, 64)), used, visible)
        return snaps, new
    return fast_write_cam


def make_fast_read_cam(m):
    def fast_read_cam(z, snaps, j):
        cam = m.cam
        b, n, _ = z.shape
        rn = cam.r_norms[j](z)
        qh = safe_l2_norm(cam.q_projs[j](rn).reshape(b, n // 16, 16, 4, 32))
        y = triton_cam_read_fast(qh, *snaps).reshape(b, n, 256)
        gate = cam.g_read[j](rn).sigmoid().to(y.dtype)
        return cam.out_projs[j](y) * gate * cam.read_scales[j]
    return fast_read_cam


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    torch.manual_seed(0)
    prior = torch.from_numpy(np.load(ROOT / "data_8k/idf.npy")).float()
    B, T = 64, 256
    x = torch.randint(1, 8192, (B, T), device="cuda")
    y = torch.randint(1, 8192, (B, T), device="cuda")

    m = g30mod.build(prior, "cuda").train()
    patch_g30_k20(m)
    opt = torch.optim.AdamW(m.parameters(), lr=6e-4, fused=True)

    # B) v1 baseline (Triton cortex + static bm)
    ms_b, tps_b, _, _ = measure_step(m, opt, x, y, warmup=2, iters=10, label="B) 2.0 v1 (Triton cortex + stat_bm)")

    # C) + triton_cam_write_fast
    m.write_cam = make_fast_write_cam(m, skip_knorm=False)
    ms_c, tps_c, _, _ = measure_step(m, opt, x, y, warmup=2, iters=10, label="C) + triton_cam_write_fast")

    # D) + triton_cam_read_fast
    m.read_cam = make_fast_read_cam(m)
    ms_d, tps_d, _, _ = measure_step(m, opt, x, y, warmup=2, iters=10, label="D) + triton_cam_read_fast")

    # E) + skip safe_l2_norm on K_snaps
    m.write_cam = make_fast_write_cam(m, skip_knorm=True)
    ms_e, tps_e, _, _ = measure_step(m, opt, x, y, warmup=2, iters=10, label="E) + skip safe_l2_norm(K_snaps)")

    # F) + TF32
    torch.set_float32_matmul_precision("high")
    ms_f, tps_f, _, _ = measure_step(m, opt, x, y, warmup=2, iters=10, label="F) + TF32 matmul precision")

    print(f"\n  TOTAL vs 88,108 tok/s baseline: {tps_f/88108.0:.2f}x ({tps_f:,.0f} tok/s)", flush=True)
    print(f"  CAM saved (B->E): -{ms_b - ms_e:.1f} ms/step", flush=True)
    print("BENCH_K20_V2_OK", flush=True)


if __name__ == "__main__":
    main()
