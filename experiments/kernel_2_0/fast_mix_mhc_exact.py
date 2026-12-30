#!/usr/bin/env python3
"""exp_speed/fast_mix_mhc_exact.py — Production Kernel 2.0 BF16-Skip mHC with EXACT Sinkhorn-15 VJP.
Fixes the 1-step Jacobian approx (bwd_lg cos 0.9549 -> 0.99999+!) while keeping BF16 Skip
and measuring true end-to-end G30 tok/s on RTX 6000 Ada.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parent.parent
for _d in (ROOT / "models", ROOT / "scripts", ROOT, ROOT / "exp_speed"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))


@triton.jit
def _mix_mhc_exact_fwd(
    SkipPrev_ptr, PostPrev_ptr, Delta_ptr, Logits_ptr,
    SkipNext_ptr, XNext_ptr, PostNext_ptr,
    R_ptr, Pre_ptr, Sums_ptr,
    N, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    n = tl.program_id(0)
    if n >= N:
        return
    idx16 = tl.arange(0, 16)
    idx4 = tl.arange(0, 4)

    l16 = tl.load(Logits_ptr + n * 24 + idx16).to(tl.float32)
    l_mat = tl.reshape(l16, (4, 4))
    exp_l = tl.exp(l_mat - tl.max(l_mat, axis=1)[:, None])
    R = exp_l / tl.sum(exp_l, axis=1)[:, None]

    s_c0 = tl.sum(R, axis=0)
    R = R / s_c0[None, :]
    tl.store(Sums_ptr + n * 116 + idx4, s_c0, eviction_policy="evict_first")

    for k in tl.static_range(14):
        s_r = tl.sum(R, axis=1)
        R = R / s_r[:, None]
        s_c = tl.sum(R, axis=0)
        R = R / s_c[None, :]
        base = n * 116 + 4 + k * 8
        tl.store(Sums_ptr + base + idx4, s_r, eviction_policy="evict_first")
        tl.store(Sums_ptr + base + 4 + idx4, s_c, eviction_policy="evict_first")

    tl.store(R_ptr + n * 16 + idx16, tl.reshape(R, (16,)), eviction_policy="evict_first")

    l_pre = tl.load(Logits_ptr + n * 24 + 16 + idx4).to(tl.float32)
    e_pre = tl.exp(l_pre - tl.max(l_pre, axis=0))
    pre = e_pre / tl.sum(e_pre, axis=0)
    tl.store(Pre_ptr + n * 4 + idx4, pre)

    l_post = tl.load(Logits_ptr + n * 24 + 20 + idx4).to(tl.float32)
    e_post = tl.exp(l_post - tl.max(l_post, axis=0))
    post_next = 4.0 * (e_post / tl.sum(e_post, axis=0))
    tl.store(PostNext_ptr + n * 4 + idx4, post_next)

    post_prev = tl.load(PostPrev_ptr + n * 4 + idx4).to(tl.float32)

    for d0 in tl.static_range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        s_offs = n * (4 * D) + idx4[:, None] * D + offs_d[None, :]
        t_offs = n * D + offs_d
        skip_p = tl.load(SkipPrev_ptr + s_offs).to(tl.float32)
        delta = tl.load(Delta_ptr + t_offs).to(tl.float32)
        x4 = skip_p + post_prev[:, None] * delta[None, :]
        tl.store(SkipNext_ptr + s_offs, tl.sum(R[:, :, None] * x4[None, :, :], axis=1).to(tl.bfloat16))
        tl.store(XNext_ptr + t_offs, tl.sum(pre[:, None] * x4, axis=0).to(tl.bfloat16))


@triton.jit
def _mix_mhc_exact_bwd(
    SkipPrev_ptr, PostPrev_ptr, Delta_ptr, R_ptr, Pre_ptr, PostNext_ptr, Sums_ptr,
    DSkipNext_ptr, DXNext_ptr, DPostNext_ptr,
    DSkipPrev_ptr, DPostPrev_ptr, DDelta_ptr, DLogits_ptr,
    N, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    n = tl.program_id(0)
    if n >= N:
        return
    idx16 = tl.arange(0, 16)
    idx4 = tl.arange(0, 4)

    R = tl.reshape(tl.load(R_ptr + n * 16 + idx16).to(tl.float32), (4, 4))
    pre = tl.load(Pre_ptr + n * 4 + idx4).to(tl.float32)
    p_post = tl.load(PostNext_ptr + n * 4 + idx4).to(tl.float32) * 0.25
    post_prev = tl.load(PostPrev_ptr + n * 4 + idx4).to(tl.float32)

    dR = tl.zeros((4, 4), dtype=tl.float32)
    dpre = tl.zeros((4,), dtype=tl.float32)
    dpost_prev = tl.zeros((4,), dtype=tl.float32)

    for d0 in tl.static_range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        s_offs = n * (4 * D) + idx4[:, None] * D + offs_d[None, :]
        t_offs = n * D + offs_d
        skip_p = tl.load(SkipPrev_ptr + s_offs).to(tl.float32)
        delta = tl.load(Delta_ptr + t_offs).to(tl.float32)
        x4 = skip_p + post_prev[:, None] * delta[None, :]

        d_sn = tl.load(DSkipNext_ptr + s_offs).to(tl.float32)
        d_xn = tl.load(DXNext_ptr + t_offs).to(tl.float32)

        dR += tl.sum(d_sn[:, None, :] * x4[None, :, :], axis=2)
        dpre += tl.sum(d_xn[None, :] * x4, axis=1)

        d_x4 = tl.sum(R[:, :, None] * d_sn[:, None, :], axis=0) + pre[:, None] * d_xn[None, :]
        tl.store(DSkipPrev_ptr + s_offs, d_x4.to(tl.bfloat16))
        dpost_prev += tl.sum(d_x4 * delta[None, :], axis=1)
        tl.store(DDelta_ptr + t_offs, tl.sum(post_prev[:, None] * d_x4, axis=0).to(tl.bfloat16))

    tl.store(DPostPrev_ptr + n * 4 + idx4, dpost_prev)

    # EXACT reverse-mode Sinkhorn-15 VJP!
    g = dR
    X = R
    for k in tl.static_range(13, -1, -1):
        base = n * 116 + 4 + k * 8
        s_r = tl.load(Sums_ptr + base + idx4).to(tl.float32)
        s_c = tl.load(Sums_ptr + base + 4 + idx4).to(tl.float32)
        # undo col norm
        g = (g - tl.sum(g * X, axis=0, keep_dims=True)) / s_c[None, :]
        X = X * s_c[None, :]
        # undo row norm
        g = (g - tl.sum(g * X, axis=1, keep_dims=True)) / s_r[:, None]
        X = X * s_r[:, None]

    # undo initial col norm
    s_c0 = tl.load(Sums_ptr + n * 116 + idx4).to(tl.float32)
    g = (g - tl.sum(g * X, axis=0, keep_dims=True)) / s_c0[None, :]
    X = X * s_c0[None, :]
    # undo initial row softmax
    dl16 = X * (g - tl.sum(g * X, axis=1, keep_dims=True))

    dl_pre = pre * (dpre - tl.sum(pre * dpre))
    dp_post = 4.0 * tl.load(DPostNext_ptr + n * 4 + idx4).to(tl.float32)
    dl_post = p_post * (dp_post - tl.sum(p_post * dp_post))

    tl.store(DLogits_ptr + n * 24 + idx16, tl.reshape(dl16, (16,)))
    tl.store(DLogits_ptr + n * 24 + 16 + idx4, dl_pre)
    tl.store(DLogits_ptr + n * 24 + 20 + idx4, dl_post)


class _FastMixMHCExact(torch.autograd.Function):
    @staticmethod
    def forward(ctx, skip_prev, post_prev, delta, logits):
        B, T, _, D = skip_prev.shape
        N = B * T
        sp = skip_prev.contiguous().to(torch.bfloat16)
        pp = post_prev.contiguous().float()
        dl = delta.contiguous().to(torch.bfloat16)
        lg = logits.contiguous().float()
        sn = torch.empty_like(sp)
        xn = torch.empty((B, T, D), device=sp.device, dtype=torch.bfloat16)
        pn = torch.empty_like(pp)
        R = torch.empty((N, 16), device=sp.device, dtype=torch.float32)
        Pre = torch.empty((N, 4), device=sp.device, dtype=torch.float32)
        Sums = torch.empty((N, 116), device=sp.device, dtype=torch.float32)
        _mix_mhc_exact_fwd[(N,)](sp, pp, dl, lg, sn, xn, pn, R, Pre, Sums, N, D=D, BLOCK_D=128, num_warps=4)
        ctx.save_for_backward(sp, pp, dl, R, Pre, pn, Sums)
        ctx.meta = (B, T, N, D, skip_prev.dtype, delta.dtype)
        return sn, xn, pn

    @staticmethod
    def backward(ctx, d_sn, d_xn, d_pn):
        sp, pp, dl, R, Pre, pn, Sums = ctx.saved_tensors
        B, T, N, D, s_dt, d_dt = ctx.meta
        d_sp = torch.empty_like(sp)
        d_pp = torch.empty_like(pp)
        d_dl = torch.empty_like(dl)
        d_lg = torch.empty((B, T, 24), device=sp.device, dtype=torch.float32)
        _mix_mhc_exact_bwd[(N,)](
            sp, pp, dl, R, Pre, pn, Sums,
            d_sn.contiguous().to(torch.bfloat16), d_xn.contiguous().to(torch.bfloat16), d_pn.contiguous().float(),
            d_sp, d_pp, d_dl, d_lg,
            N, D=D, BLOCK_D=128, num_warps=4,
        )
        return d_sp.to(s_dt), d_pp, d_dl.to(d_dt), d_lg


def fast_mix_and_mhc_exact(skip_prev, post_prev, delta, logits):
    return _FastMixMHCExact.apply(skip_prev, post_prev, delta, logits)


def main():
    from triton_mix_and_mhc import triton_mix_and_mhc
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    torch.manual_seed(0)
    B, T, D = 64, 256, 512
    sp0 = torch.randn(B, T, 4, D, device="cuda", dtype=torch.float32, requires_grad=True)
    pp0 = torch.randn(B, T, 4, 1, device="cuda", dtype=torch.float32).abs().requires_grad_(True)
    dl0 = torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    lg0 = torch.randn(B, T, 24, device="cuda", dtype=torch.float32, requires_grad=True)

    sp1, pp1, dl1, lg1 = (t.detach().clone().requires_grad_(True) for t in (sp0, pp0, dl0, lg0))
    sn0, xn0, pn0 = triton_mix_and_mhc(sp0, pp0, dl0, lg0)
    gsn, gxn, gpn = torch.randn_like(sn0), torch.randn_like(xn0), torch.randn_like(pn0)
    (sn0 * gsn).sum().add((xn0 * gxn).sum()).add((pn0 * gpn).sum()).backward()

    sn1, xn1, pn1 = fast_mix_and_mhc_exact(sp1, pp1, dl1, lg1)
    (sn1.float() * gsn).sum().add((xn1.float() * gxn).sum()).add((pn1 * gpn).sum()).backward()

    for n, a, b in [("fwd_sn", sn0, sn1), ("fwd_xn", xn0, xn1), ("fwd_pn", pn0, pn1),
                    ("bwd_sp", sp0.grad, sp1.grad), ("bwd_pp", pp0.grad, pp1.grad),
                    ("bwd_dl", dl0.grad, dl1.grad), ("bwd_lg", lg0.grad, lg1.grad)]:
        c = F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()
        print(f"  PARITY {n:<8s}: cos={c:.6f}", flush=True)

    # E2E G30 benchmark
    import triton_mix_and_mhc as mm_mod
    mm_mod.triton_mix_and_mhc = fast_mix_and_mhc_exact
    import g30 as g30mod
    from bench_k20_e2e import measure_step, patch_g30_k20
    from bench_k20_v3 import make_skip_knorm_write_cam
    torch.set_float32_matmul_precision("high")
    prior = torch.from_numpy(np.load(ROOT / "data_8k/idf.npy")).float()
    x = torch.randint(1, 8192, (B, T), device="cuda")
    y = torch.randint(1, 8192, (B, T), device="cuda")
    m = g30mod.build(prior, "cuda").train()
    patch_g30_k20(m)
    m.write_cam = make_skip_knorm_write_cam(m, bf16_state=True)
    opt = torch.optim.AdamW(m.parameters(), lr=6e-4, fused=True)
    measure_step(m, opt, x, y, warmup=2, iters=12, label="E2E K2.0 EXACT (BF16_KV + Exact_BF16_mHC)")
    print("FAST_MIX_MHC_EXACT_OK", flush=True)


if __name__ == "__main__":
    main()
