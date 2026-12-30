#!/usr/bin/env python3
"""exp_speed/bench_k20_v4.py — Pinpoint the ~123 ms/step mystery inside G30 after SWA (127ms),
MLP (64ms), Cortex (71ms), CAM (66ms), CE (7ms). Also test:
  1) Pre-packed cortex weights (zero .t().contiguous().view().permute() per chunk)
  2) torch.compile on the `mix()` + `lm_head` path
  3) Exact timing of: lm_head (F.linear), mHC/route, extend/cat, precompute_canon_masks
"""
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
from nicefish_g25b_turbo_v6a import _route_with_mean  # noqa: E402
from triton_mix_and_mhc import triton_mix_and_mhc  # noqa: E402
from bench_k20_e2e import measure_step, patch_g30_k20  # noqa: E402
from bench_k20_v3 import make_skip_knorm_write_cam  # noqa: E402


def time_op(fn, label, mult=1, warmup=5, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    ms = s.elapsed_time(e) / iters
    print(f"  {label:<38s}: {ms:6.3f} ms/call  -> x{mult:<2d} = {ms*mult:6.1f} ms/step", flush=True)
    return ms * mult


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    torch.set_float32_matmul_precision("high")
    prior = torch.from_numpy(np.load(ROOT / "data_8k/idf.npy")).float()
    B, T = 64, 256
    m = g30mod.build(prior, "cuda").train()
    patch_g30_k20(m)
    m.write_cam = make_skip_knorm_write_cam(m, bf16_state=True)

    # 1) Measure lm_head fwd+bwd (4 calls/step)
    mean = torch.randn(B, T, 512, device="cuda", dtype=torch.float32, requires_grad=True)
    def run_lm_head():
        mean.grad = None
        m.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = F.linear(m.norm(mean), m.embed.weight)
            lg.float().mean().backward()
    time_op(run_lm_head, "lm_head (norm + F.linear 512->8192)", mult=4)

    # 2) Measure mix() + triton_mix_and_mhc (11 calls/chunk x 4 = 44 calls/step)
    skip = torch.randn(B, T, 4, 512, device="cuda", dtype=torch.float32, requires_grad=True)
    post = torch.randn(B, T, 4, 1, device="cuda", dtype=torch.float32, requires_grad=True)
    delta = torch.randn(B, T, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    mean_m = torch.randn(B, T, 512, device="cuda", dtype=torch.float32, requires_grad=True)
    proj = m.layers[0].routes[0]
    def run_mix():
        skip.grad = post.grad = delta.grad = mean_m.grad = None
        m.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=False):
            logits = proj(mean_m)
        s2, a2, p2 = triton_mix_and_mhc(skip, post, delta, logits)
        (s2.mean() + a2.float().mean() + p2.mean()).backward()
    time_op(run_mix, "mix (proj + triton_mix_and_mhc)", mult=44)

    # 3) Measure precompute_canon_masks (2 calls/chunk x 4 = 8 calls/step)
    seg = torch.zeros(B, T + ATTN_HIST, device="cuda", dtype=torch.long)
    val = torch.ones(B, T + ATTN_HIST, device="cuda", dtype=torch.bool)
    time_op(lambda: precompute_canon_masks(seg, val), "precompute_canon_masks (attn)", mult=4)
    time_op(lambda: precompute_canon_masks(seg[:, -(T+MLP_HIST):], val[:, -(T+MLP_HIST):]), "precompute_canon_masks (mlp)", mult=4)

    # 4) Measure extend() cat+detach+clone (13 calls/chunk x 4 = 52 calls/step)
    pref = torch.randn(B, ATTN_HIST, 512, device="cuda", dtype=torch.bfloat16)
    cur = torch.randn(B, T, 512, device="cuda", dtype=torch.bfloat16)
    def run_ext():
        full = torch.cat((pref, cur), 1)
        _ = full[:, -ATTN_HIST:].detach().clone()
    time_op(run_ext, "extend (cat + detach.clone, 144)", mult=24)

    # 5) Measure write_cam + read_cam (BF16 snaps)
    z = torch.randn(B, T, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    seg_c = torch.zeros(B, T, device="cuda", dtype=torch.long)
    good_c = torch.ones(B, T, device="cuda", dtype=torch.bool)
    def run_cam():
        z.grad = None
        m.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            snaps, _ = m.write_cam(z, seg_c, good_c, None)
            r0 = m.read_cam(z, snaps, 0)
            r1 = m.read_cam(z, snaps, 1)
            (r0.float().mean() + r1.float().mean()).backward()
    time_op(run_cam, "CAM write + 2x read (BF16 snaps)", mult=4, warmup=3, iters=15)

    # 6) Measure triton_cross_entropy alone (4 calls/step)
    from triton_ce import triton_cross_entropy
    lg = torch.randn(B, T, 8192, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    yb = torch.randint(1, 8192, (B, T), device="cuda")
    def run_ce():
        lg.grad = None
        (triton_cross_entropy(lg, yb) / yb.numel()).backward()
    time_op(run_ce, "triton_ce (fwd+bwd)", mult=4, warmup=3, iters=15)

    # 7) Measure write_blocks (Triton cortex) alone (4 calls/step)
    def run_cort():
        z.grad = None
        m.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            c_tok, _, rep = m.cortex_blocks(z, seg_c, good_c, None)
            (c_tok.float().mean() + rep).backward()
    time_op(run_cort, "Triton cortex_blocks (fwd+bwd)", mult=4, warmup=3, iters=15)

    print("BENCH_K20_V4_OK", flush=True)


if __name__ == "__main__":
    main()
