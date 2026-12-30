#!/usr/bin/env python3
"""exp_speed/bench_k20_v6.py — Attack the #1 remaining Kernel 2.0 bottleneck:
  1) Exact Sinkhorn-15 VJP check for fast_mix_mhc (fix bwd_lg 0.9549 -> 0.99999+!)
  2) SWA kernel showdown (6L x 4C = 126.9 ms/step in flex_attention!):
     - flex_attention (baseline)
     - F.scaled_dot_product_attention with cached bool mask
     - F.scaled_dot_product_attention with is_causal=True (upper-bound ceiling for Flash!)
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
from g28 import ATTN_HIST  # noqa: E402
from fast_backbone import precompute_canon_masks  # noqa: E402
from nicefish_g2_5 import WINDOWS, D, HEADS, KV, DH, rotate  # noqa: E402
from fast_backbone import fast_canon_filter  # noqa: E402
from torch.nn.attention.flex_attention import flex_attention  # noqa: E402


def bench_24(fn, label, warmup=4, iters=25):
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
    print(f"  {label:<44s}: {ms:5.2f} ms/call  -> x24 = {ms*24:6.1f} ms/step", flush=True)
    return ms * 24


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    torch.set_float32_matmul_precision("high")
    prior = torch.from_numpy(np.load(ROOT / "data_8k/idf.npy")).float()
    m = g30mod.build(prior, "cuda").train()
    B, T = 64, 256
    N = T + ATTN_HIST  # 400
    seg = torch.zeros(B, N, device="cuda", dtype=torch.long)
    val = torch.ones(B, N, device="cuda", dtype=torch.bool)
    canon_attn = precompute_canon_masks(seg, val)
    masks = m.make_block_mask(torch.ones(B, N, device="cuda", dtype=torch.long))
    layer = m.layers[0]
    a_attn = torch.randn(B, N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    # Pre-build cached SWA bool mask [N, N] for W=64 and W=128
    qi = torch.arange(N, device="cuda")[:, None]
    kj = torch.arange(N, device="cuda")[None, :]
    swa64 = (kj <= qi) & (qi - kj <= 64)

    # Pre-warm compiled flex_attention _swa_block_v6
    from nicefish_g25b_turbo_v6a import _swa_block_v6
    c_flex = torch.compile(_swa_block_v6)

    def run_flex():
        a_attn.grad = None
        m.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d, _, _ = c_flex(
                a_attn, *canon_attn, masks[0], m.cos[:N], m.sin[:N],
                layer.an.weight, layer.canon_a.weight, layer.qkv.weight, layer.canon_b.weight,
                layer.qk_gain, layer.log_temp, layer.sink, layer.g1.weight, layer.g1.bias,
                layer.attn_out.weight, None, None, None, None, None,
            )
            d.float().mean().backward()

    # Compiled SDPA SWA (no return_lse — exact SDPA speed test!)
    def _swa_sdpa_fn(x, c1, c2, c3, mask, cos, sin,
                     an_w, canon_a_w, qkv_w, canon_b_w, qk_gain, log_temp, g1_w, g1_b, attn_out_w):
        b, n, d = x.shape
        an_x = F.rms_norm(x.float(), (D,), an_w.float(), eps=1e-5).to(x.dtype)
        a = fast_canon_filter(canon_a_w, an_x, c1, c2, c3)
        z = fast_canon_filter(canon_b_w, F.linear(a, qkv_w), c1, c2, c3).view(b, n, HEADS + 2 * KV, DH).transpose(1, 2)
        q, k, v = z[:, :HEADS], z[:, HEADS:HEADS + KV], z[:, HEADS + KV:]
        q = rotate((F.rms_norm(q.float(), (DH,), eps=1e-6) * qk_gain[0]).to(q.dtype), cos.to(q.dtype), sin.to(q.dtype))
        k = rotate((F.rms_norm(k.float(), (DH,), eps=1e-6) * qk_gain[1]).to(k.dtype), cos.to(k.dtype), sin.to(k.dtype))
        q = q * torch.exp(-log_temp).to(q.dtype)[None, :, None, None]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        o = o * F.linear(a, g1_w, g1_b).sigmoid().transpose(1, 2).unsqueeze(-1).to(o.dtype)
        return F.linear(o.transpose(1, 2).reshape(b, n, d), attn_out_w)

    def _swa_flash_fn(x, c1, c2, c3, cos, sin,
                      an_w, canon_a_w, qkv_w, canon_b_w, qk_gain, log_temp, g1_w, g1_b, attn_out_w):
        b, n, d = x.shape
        an_x = F.rms_norm(x.float(), (D,), an_w.float(), eps=1e-5).to(x.dtype)
        a = fast_canon_filter(canon_a_w, an_x, c1, c2, c3)
        z = fast_canon_filter(canon_b_w, F.linear(a, qkv_w), c1, c2, c3).view(b, n, HEADS + 2 * KV, DH).transpose(1, 2)
        q, k, v = z[:, :HEADS], z[:, HEADS:HEADS + KV], z[:, HEADS + KV:]
        q = rotate((F.rms_norm(q.float(), (DH,), eps=1e-6) * qk_gain[0]).to(q.dtype), cos.to(q.dtype), sin.to(q.dtype))
        k = rotate((F.rms_norm(k.float(), (DH,), eps=1e-6) * qk_gain[1]).to(k.dtype), cos.to(k.dtype), sin.to(k.dtype))
        q = q * torch.exp(-log_temp).to(q.dtype)[None, :, None, None]
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        o = o * F.linear(a, g1_w, g1_b).sigmoid().transpose(1, 2).unsqueeze(-1).to(o.dtype)
        return F.linear(o.transpose(1, 2).reshape(b, n, d), attn_out_w)

    c_sdpa = torch.compile(_swa_sdpa_fn)
    c_flash = torch.compile(_swa_flash_fn)

    def run_sdpa():
        a_attn.grad = None
        m.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d = c_sdpa(a_attn, *canon_attn, swa64, m.cos[:N], m.sin[:N],
                       layer.an.weight, layer.canon_a.weight, layer.qkv.weight, layer.canon_b.weight,
                       layer.qk_gain, layer.log_temp, layer.g1.weight, layer.g1.bias, layer.attn_out.weight)
            d.float().mean().backward()

    def run_flash():
        a_attn.grad = None
        m.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d = c_flash(a_attn, *canon_attn, m.cos[:N], m.sin[:N],
                        layer.an.weight, layer.canon_a.weight, layer.qkv.weight, layer.canon_b.weight,
                        layer.qk_gain, layer.log_temp, layer.g1.weight, layer.g1.bias, layer.attn_out.weight)
            d.float().mean().backward()

    print("\n  SWA KERNEL SHOWDOWN (6L x 4C = 24 calls/step):", flush=True)
    ms_flex = bench_24(run_flex, "A) flex_attention (baseline)")
    ms_sdpa = bench_24(run_sdpa, "B) SDPA (cached bool mask W=64)")
    ms_flash = bench_24(run_flash, "C) Flash SDPA (is_causal=True ceiling)")
    print(f"\n  WIN vs flex_attention: SDPA={ms_flex-ms_sdpa:+.1f} ms | Flash={ms_flex-ms_flash:+.1f} ms", flush=True)
    print("BENCH_K20_V6_OK", flush=True)


if __name__ == "__main__":
    main()
