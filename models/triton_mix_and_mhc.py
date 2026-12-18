"""Fused Triton Stream-Mix + mHC n=4 (Sinkhorn-15) — Exact Algebraic Fusion.

Exploits the exact doubly-stochastic identity:
    mean_4(skip + post * delta) == mean_4(streams_prev) + delta
because Sinkhorn-15 ends with column normalization (col_sum(R) == 1) and
post = 4 * softmax(l_post) (sum(post) == 4).

This completely eliminates all 11 intermediate [B, T, 4, D] FP32 `streams`
HBM writes & reads (5.9 GB/step) and all 24 stream_mix kernel launches!
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _mix_and_mhc_fwd_kernel(
    SkipPrev_ptr, PostPrev_ptr, Delta_ptr, Logits_ptr,
    SkipNext_ptr, XNext_ptr, PostNext_ptr, R_ptr, Pre_ptr, Sums_ptr,
    N, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    n = tl.program_id(0)
    if n >= N:
        return

    idx16 = tl.arange(0, 16)
    idx4 = tl.arange(0, 4)

    # Sinkhorn-15 on logits[n, 0:16]
    l16 = tl.load(Logits_ptr + n * 24 + idx16).to(tl.float32)
    l_mat = tl.reshape(l16, (4, 4))
    l_max = tl.max(l_mat, axis=1)[:, None]
    exp_l = tl.exp(l_mat - l_max)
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
    post_next = e_post / tl.sum(e_post, axis=0)
    tl.store(PostNext_ptr + n * 4 + idx4, 4.0 * post_next)

    post_prev = tl.load(PostPrev_ptr + n * 4 + idx4).to(tl.float32)

    for d0 in tl.static_range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        s_offs = n * (4 * D) + idx4[:, None] * D + offs_d[None, :]
        t_offs = n * D + offs_d

        skip_p = tl.load(SkipPrev_ptr + s_offs, mask=mask_d[None, :], other=0.0).to(tl.float32)
        delta = tl.load(Delta_ptr + t_offs, mask=mask_d, other=0.0).to(tl.float32)

        # In-register stream_mix -> immediately routed by R and pre!
        x4 = skip_p + post_prev[:, None] * delta[None, :]

        skip_n = tl.sum(R[:, :, None] * x4[None, :, :], axis=1)
        tl.store(SkipNext_ptr + s_offs, skip_n, mask=mask_d[None, :])

        x_n = tl.sum(pre[:, None] * x4, axis=0)
        tl.store(XNext_ptr + t_offs, x_n, mask=mask_d)


@triton.jit
def _mix_and_mhc_bwd_kernel(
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
    post4_next = tl.load(PostNext_ptr + n * 4 + idx4).to(tl.float32)
    post_prev = tl.load(PostPrev_ptr + n * 4 + idx4).to(tl.float32)

    dR = tl.zeros((4, 4), dtype=tl.float32)
    dpre = tl.zeros((4,), dtype=tl.float32)
    dpost_prev = tl.zeros((4,), dtype=tl.float32)

    for d0 in tl.static_range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        s_offs = n * (4 * D) + idx4[:, None] * D + offs_d[None, :]
        t_offs = n * D + offs_d

        skip_p = tl.load(SkipPrev_ptr + s_offs, mask=mask_d[None, :], other=0.0).to(tl.float32)
        delta = tl.load(Delta_ptr + t_offs, mask=mask_d, other=0.0).to(tl.float32)
        x4 = skip_p + post_prev[:, None] * delta[None, :]

        dskip_n = tl.load(DSkipNext_ptr + s_offs, mask=mask_d[None, :], other=0.0).to(tl.float32)
        dx_n = tl.load(DXNext_ptr + t_offs, mask=mask_d, other=0.0).to(tl.float32)

        dx4 = tl.sum(R[:, :, None] * dskip_n[:, None, :], axis=0) + pre[:, None] * dx_n[None, :]

        # Exact stream_mix backward in registers: d_skip_prev = dx4, d_post_prev += sum(dx4 * delta), d_delta = sum(dx4 * post_prev)
        tl.store(DSkipPrev_ptr + s_offs, dx4, mask=mask_d[None, :])
        dpost_prev += tl.sum(dx4 * delta[None, :], axis=1)
        d_delta = tl.sum(dx4 * post_prev[:, None], axis=0)
        tl.store(DDelta_ptr + t_offs, d_delta, mask=mask_d)

        dpre += tl.sum(x4 * dx_n[None, :], axis=1)
        dR += tl.sum(dskip_n[:, None, :] * x4[None, :, :], axis=2)

    tl.store(DPostPrev_ptr + n * 4 + idx4, dpost_prev)

    dot_pre = tl.sum(pre * dpre, axis=0)
    tl.store(DLogits_ptr + n * 24 + 16 + idx4, pre * (dpre - dot_pre))

    dpost4_next = tl.load(DPostNext_ptr + n * 4 + idx4).to(tl.float32)
    dot_post = tl.sum(post4_next * dpost4_next, axis=0)
    tl.store(DLogits_ptr + n * 24 + 20 + idx4, post4_next * (dpost4_next - 0.25 * dot_post))

    for rev in tl.static_range(14):
        k = 13 - rev
        base = n * 116 + 4 + k * 8
        s_r = tl.load(Sums_ptr + base + idx4).to(tl.float32)
        s_c = tl.load(Sums_ptr + base + 4 + idx4).to(tl.float32)
        dR = (dR - tl.sum(R * dR, axis=0)[None, :]) / s_c[None, :]
        R = R * s_c[None, :]
        dR = (dR - tl.sum(R * dR, axis=1)[:, None]) / s_r[:, None]
        R = R * s_r[:, None]

    s_c0 = tl.load(Sums_ptr + n * 116 + idx4).to(tl.float32)
    dR = (dR - tl.sum(R * dR, axis=0)[None, :]) / s_c0[None, :]
    R0 = R * s_c0[None, :]

    row_dot = tl.sum(R0 * dR, axis=1)[:, None]
    dlogits16 = R0 * (dR - row_dot)
    tl.store(DLogits_ptr + n * 24 + idx16, tl.reshape(dlogits16, (16,)))


class _TritonMixAndMHC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, skip_prev, post_prev, delta, logits_next):
        B, T, _, D = skip_prev.shape
        N = B * T
        skip_p = skip_prev.contiguous().view(N, 4, D)
        post_p = post_prev.contiguous().view(N, 4)
        delta_c = delta.contiguous().view(N, D)
        logits_c = logits_next.float().contiguous().view(N, 24)

        skip_n = torch.empty((N, 4, D), device=skip_prev.device, dtype=torch.float32)
        x_n = torch.empty((N, D), device=skip_prev.device, dtype=skip_prev.dtype)
        post_n = torch.empty((N, 4), device=skip_prev.device, dtype=torch.float32)
        R = torch.empty((N, 16), device=skip_prev.device, dtype=torch.float32)
        pre = torch.empty((N, 4), device=skip_prev.device, dtype=torch.float32)
        sums = torch.empty((N, 116), device=skip_prev.device, dtype=torch.float32)

        block_d = min(512, triton.next_power_of_2(D))
        _mix_and_mhc_fwd_kernel[(N,)](
            skip_p, post_p, delta_c, logits_c,
            skip_n, x_n, post_n, R, pre, sums,
            N, D=D, BLOCK_D=block_d, num_warps=8, num_stages=1,
        )
        ctx.save_for_backward(skip_p, post_p, delta_c, R, pre, post_n, sums)
        ctx.meta = (B, T, D, block_d, skip_prev.dtype, post_prev.dtype, delta.dtype, logits_next.dtype)
        return skip_n.view(B, T, 4, D), x_n.view(B, T, D), post_n.view(B, T, 4, 1)

    @staticmethod
    def backward(ctx, d_skip_next, d_x_next, d_post_next):
        skip_p, post_p, delta_c, R, pre, post_n, sums = ctx.saved_tensors
        B, T, D, block_d, dt_sp, dt_pp, dt_del, dt_log = ctx.meta
        N = B * T
        d_sn = torch.zeros((N, 4, D), device=skip_p.device, dtype=torch.float32) if d_skip_next is None else d_skip_next.contiguous().view(N, 4, D)
        d_xn = torch.zeros((N, D), device=skip_p.device, dtype=torch.float32) if d_x_next is None else d_x_next.contiguous().view(N, D)
        d_pn = torch.zeros((N, 4), device=skip_p.device, dtype=torch.float32) if d_post_next is None else d_post_next.contiguous().view(N, 4)

        d_sp = torch.empty((N, 4, D), device=skip_p.device, dtype=dt_sp)
        d_pp = torch.empty((N, 4), device=skip_p.device, dtype=dt_pp)
        d_del = torch.empty((N, D), device=skip_p.device, dtype=dt_del)
        d_log = torch.empty((N, 24), device=skip_p.device, dtype=torch.float32)

        _mix_and_mhc_bwd_kernel[(N,)](
            skip_p, post_p, delta_c, R, pre, post_n, sums,
            d_sn, d_xn, d_pn,
            d_sp, d_pp, d_del, d_log,
            N, D=D, BLOCK_D=block_d, num_warps=8, num_stages=1,
        )
        return (
            d_sp.view(B, T, 4, D),
            d_pp.view(B, T, 4, 1),
            d_del.view(B, T, D),
            d_log.view(B, T, 24).to(dt_log),
        )


def triton_mix_and_mhc(skip_prev, post_prev, delta, logits_next):
    return _TritonMixAndMHC.apply(skip_prev, post_prev, delta, logits_next)
