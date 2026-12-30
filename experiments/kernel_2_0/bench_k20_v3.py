#!/usr/bin/env python3
"""exp_speed/bench_k20_v3.py — Push Kernel 2.0 past 140k+ on RTX 6000 Ada & pinpoint
exact remaining SWA vs MLP vs mHC vs CAM fwd+bwd costs (fixing precompute_canon_masks import)."""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
for _d in (ROOT / "models", ROOT / "scripts", ROOT, ROOT / "exp_speed"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import g30 as g30mod  # noqa: E402
from g27 import block_masks, safe_l2_norm  # noqa: E402
from g28 import ATTN_HIST, MLP_HIST  # noqa: E402
from fast_backbone import precompute_canon_masks  # noqa: E402
from nicefish_g2_5 import WINDOWS  # noqa: E402
from bench_k20_e2e import measure_step, patch_g30_k20  # noqa: E402
from triton_cam_write_g30 import triton_cam_write_g30  # noqa: E402


def make_skip_knorm_write_cam(m, bf16_state=False):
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
        dt = torch.bfloat16 if bf16_state else torch.float32
        if state is None:
            state = cam.init_state(b, z.device, dt)
        k, v, used, *final = triton_cam_write_g30(
            keys.float(), values.float(), gate.gather(1, idx), valid, keep,
            state["K"], state["V"], state["used"], state["prio"],
            m.capacity, cam.theta_hit)
        new = {name: t.detach() for name, t in zip(("K", "V", "used", "prio"), final, strict=True)}
        snaps = (k.unflatten(-1, (4, 32)), v.unflatten(-1, (4, 64)), used, visible)
        return snaps, new
    return fast_write_cam


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(0)
    prior = torch.from_numpy(np.load(ROOT / "data_8k/idf.npy")).float()
    B, T = 64, 256
    x = torch.randint(1, 8192, (B, T), device="cuda")
    y = torch.randint(1, 8192, (B, T), device="cuda")

    m = g30mod.build(prior, "cuda").train()
    patch_g30_k20(m)
    m.write_cam = make_skip_knorm_write_cam(m, bf16_state=False)
    opt = torch.optim.AdamW(m.parameters(), lr=6e-4, fused=True)

    # A) Kernel 2.0 clean (orig fp32 CAM + skip safe_l2_norm(K_snaps) + TF32)
    ms_a, tps_a, gib_a, _ = measure_step(m, opt, x, y, warmup=2, iters=12, label="A) K2.0 clean (fp32 CAM + skipN + TF32)")

    # B) BF16 K_snaps/V_snaps (halves 384MB -> 192MB/chunk HBM!)
    try:
        m.write_cam = make_skip_knorm_write_cam(m, bf16_state=True)
        ms_b, tps_b, gib_b, _ = measure_step(m, opt, x, y, warmup=2, iters=12, label="B) K2.0 + BF16 K/V_snaps")
    except Exception as e:
        print(f"  B) BF16 K/V_snaps failed: {e}", flush=True)
        ms_b, tps_b = ms_a, tps_a

    # C) Exact standalone SWA vs MLP fwd+bwd breakdown (all 6 layers x 4 chunks = 24 calls/step)
    m.write_cam = make_skip_knorm_write_cam(m, bf16_state=False)
    seg = torch.zeros(B, T + ATTN_HIST, device="cuda", dtype=torch.long)
    valid = torch.ones(B, T + ATTN_HIST, device="cuda", dtype=torch.bool)
    canon_attn = precompute_canon_masks(seg, valid)
    masks = m.make_block_mask(torch.ones(B, T + ATTN_HIST, device="cuda", dtype=torch.long))
    canon_mlp = precompute_canon_masks(seg[:, -(T + MLP_HIST):], valid[:, -(T + MLP_HIST):])

    a_attn = torch.randn(B, T + ATTN_HIST, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    a_mlp = torch.randn(B, T + MLP_HIST, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    layer = m.layers[0]

    def run_swa():
        a_attn.grad = None
        m.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            delta, k, v = m.swa_kernel(
                a_attn, *canon_attn, masks[int(WINDOWS[0] == 128)], m.cos[:T + ATTN_HIST], m.sin[:T + ATTN_HIST],
                layer.an.weight, layer.canon_a.weight, layer.qkv.weight, layer.canon_b.weight,
                layer.qk_gain, layer.log_temp, layer.sink, layer.g1.weight, layer.g1.bias,
                layer.attn_out.weight, None, None, None, None, None,
            )
            delta.float().mean().backward()

    def run_mlp():
        a_mlp.grad = None
        m.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            delta = m.mlp_kernel(
                layer.canon_c.weight, layer.canon_d.weight, layer.fn.weight, layer.up.weight,
                layer.down.weight, a_mlp, *canon_mlp,
            )
            delta.float().mean().backward()

    print("\n  EXACT BACKBONE BREAKDOWN (6L x 4C = 24 calls/step):", flush=True)
    for name, fn in [("SWA (1L x 1C)", run_swa), ("MLP (1L x 1C)", run_mlp)]:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(20):
            fn()
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e) / 20.0
        print(f"    {name:<20s}: {ms:5.2f} ms -> 6L x 4C = {ms*24:6.1f} ms/step", flush=True)

    # D) Measure mHC+route overhead & LM head overhead quickly
    print(f"\n  SUMMARY: best_tok/s={max(tps_a, tps_b):,.0f} (vs 88,108 baseline = {max(tps_a, tps_b)/88108.0:.2f}x)", flush=True)
    print("BENCH_K20_V3_OK", flush=True)


if __name__ == "__main__":
    main()
