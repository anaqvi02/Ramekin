#!/usr/bin/env python3
"""exp_speed/prof_nocort.py — Exact fwd+bwd breakdown of the remaining 404.8 ms/step
(SWA + MLP + mHC/route + CAM + LM_HEAD/CE) once ParallelBlockCortex is fused."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
for _d in (ROOT / "models", ROOT / "scripts", ROOT, ROOT / "exp_speed"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import g30 as g30mod  # noqa: E402


def timed_step(m, x, y, iters=6):
    for _ in range(2):
        state = None
        m.zero_grad(set_to_none=True)
        for _c in range(4):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ce, aux, state = m(x, y, state=state)
                ((ce.float() + aux) * 0.25).backward()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        state = None
        m.zero_grad(set_to_none=True)
        for _c in range(4):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ce, aux, state = m(x, y, state=state)
                ((ce.float() + aux) * 0.25).backward()
    e.record()
    torch.cuda.synchronize()
    ms = s.elapsed_time(e) / iters
    return ms, 65536.0 / (ms / 1000.0)


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    prior = torch.from_numpy(np.load(ROOT / "data_8k/idf.npy")).float()
    B, T = 64, 256
    x = torch.randint(1, 8192, (B, T), device="cuda")
    y = torch.randint(1, 8192, (B, T), device="cuda")

    m = g30mod.build(prior, "cuda").train()
    orig_mbm = m.make_block_mask
    cached_bm = {}
    def fast_mbm(ctx):
        key = (ctx.shape, ctx.device)
        if key not in cached_bm:
            cached_bm[key] = orig_mbm(ctx)
        return cached_bm[key]
    m.make_block_mask = fast_mbm
    m.cortex_blocks = lambda z, seg, good, state: (z.new_zeros(z.shape[0], z.shape[1], m.cortex.r_dim), state, z.new_zeros(()))

    ms_base, tps_base = timed_step(m, x, y)
    print(f"  0) no-cortex + static_bm (BASELINE)   : {ms_base:6.1f} ms | {tps_base:9,.0f} tok/s", flush=True)

    orig_fwd = m.forward
    def dummy_loss_fwd(x_, labels_, state=None):
        logits, aux, new = m.compute(x_, state)
        return logits[:, :1, :1].float().mean(), aux, new
    m.forward = dummy_loss_fwd
    ms_no_ce, tps_no_ce = timed_step(m, x, y)
    print(f"  1) - triton_ce loss                   : {ms_no_ce:6.1f} ms | {tps_no_ce:9,.0f} tok/s (CE={ms_base-ms_no_ce:5.1f} ms)", flush=True)
    m.forward = orig_fwd

    orig_w, orig_r = m.write_cam, m.read_cam
    m.write_cam = lambda z, seg, good, state: (z.new_zeros(1), state)
    m.read_cam = lambda z, snaps, j: z.new_zeros(z.shape)
    ms_no_cam, tps_no_cam = timed_step(m, x, y)
    print(f"  2) - CAM write+read                   : {ms_no_cam:6.1f} ms | {tps_no_cam:9,.0f} tok/s (CAM={ms_base-ms_no_cam:5.1f} ms)", flush=True)
    m.write_cam, m.read_cam = orig_w, orig_r

    orig_cr = m.cortex.read
    m.cortex.read = lambda c_tok, j: c_tok.new_zeros(c_tok.shape[0], c_tok.shape[1], 512)
    ms_no_cr, _ = timed_step(m, x, y)
    print(f"  3) - cortex.read                      : {ms_no_cr:6.1f} ms (cortex.read={ms_base-ms_no_cr:5.1f} ms)", flush=True)
    m.cortex.read = orig_cr

    from g30 import precompute_canon_masks, ATTN_HIST, MLP_HIST, WINDOWS
    seg = torch.zeros(B, T + ATTN_HIST, device="cuda", dtype=torch.long)
    valid = torch.ones(B, T + ATTN_HIST, device="cuda", dtype=torch.bool)
    canon_attn = precompute_canon_masks(seg, valid)
    masks = fast_mbm(torch.ones(B, T + ATTN_HIST, device="cuda", dtype=torch.long))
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

    n_layers = len(m.layers)
    for name, fn in [("SWA (1L x 1C)", run_swa), ("MLP (1L x 1C)", run_mlp)]:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(15):
            fn()
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e) / 15.0
        print(f"  {name:<30s}: {ms:5.2f} ms -> {n_layers}L x 4C = {ms*n_layers*4:6.1f} ms/step", flush=True)

    print(f"  NOTE: n_layers = {n_layers}, WINDOWS = {WINDOWS}", flush=True)
    print("PROF_NOCORT_OK", flush=True)


if __name__ == "__main__":
    main()
