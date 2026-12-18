"""Fused Triton mHC n=4 (Sinkhorn-15 + 4-Stream Mix, Exact Fwd + Bwd)."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mhc_fwd_kernel(
    X_ptr, Logits_ptr, Skip_ptr, XIn_ptr, Post_ptr, R_ptr, Pre_ptr, Sums_ptr,
    N, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    n = tl.program_id(0)
    if n >= N:
        return

    idx16 = tl.arange(0, 16)
    idx4 = tl.arange(0, 4)
    l16 = tl.load(Logits_ptr + n * 24 + idx16).to(tl.float32)

    l_mat = tl.reshape(l16, (4, 4))
    l_max = tl.max(l_mat, axis=1)[:, None]
    exp_l = tl.exp(l_mat - l_max)
    R = exp_l / tl.sum(exp_l, axis=1)[:, None]

    # Step 0: col norm
    s_c0 = tl.sum(R, axis=0)
    R = R / s_c0[None, :]
    tl.store(Sums_ptr + n * 116 + idx4, s_c0)

    # Steps 1..14: row norm then col norm
    for k in tl.static_range(14):
        s_r = tl.sum(R, axis=1)
        R = R / s_r[:, None]
        s_c = tl.sum(R, axis=0)
        R = R / s_c[None, :]
        base = n * 116 + 4 + k * 8
        tl.store(Sums_ptr + base + idx4, s_r)
        tl.store(Sums_ptr + base + 4 + idx4, s_c)

    tl.store(R_ptr + n * 16 + idx16, tl.reshape(R, (16,)))

    l_pre = tl.load(Logits_ptr + n * 24 + 16 + idx4).to(tl.float32)
    e_pre = tl.exp(l_pre - tl.max(l_pre, axis=0))
    pre = e_pre / tl.sum(e_pre, axis=0)
    tl.store(Pre_ptr + n * 4 + idx4, pre)

    l_post = tl.load(Logits_ptr + n * 24 + 20 + idx4).to(tl.float32)
    e_post = tl.exp(l_post - tl.max(l_post, axis=0))
    post = e_post / tl.sum(e_post, axis=0)
    tl.store(Post_ptr + n * 4 + idx4, 4.0 * post)

    for d0 in tl.static_range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        x_ptrs = X_ptr + n * (4 * D) + idx4[:, None] * D + offs_d[None, :]
        x4 = tl.load(x_ptrs, mask=mask_d[None, :], other=0.0).to(tl.float32)

        skip = tl.sum(R[:, :, None] * x4[None, :, :], axis=1)
        tl.store(Skip_ptr + n * (4 * D) + idx4[:, None] * D + offs_d[None, :], skip, mask=mask_d[None, :])

        x_in = tl.sum(pre[:, None] * x4, axis=0)
        tl.store(XIn_ptr + n * D + offs_d, x_in, mask=mask_d)


@triton.jit
def _mhc_bwd_kernel(
    X_ptr, R_ptr, Pre_ptr, Post_ptr, Sums_ptr,
    DSkip_ptr, DXIn_ptr, DPost_ptr,
    DX_ptr, DLogits_ptr,
    N, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    n = tl.program_id(0)
    if n >= N:
        return

    idx16 = tl.arange(0, 16)
    idx4 = tl.arange(0, 4)

    R = tl.reshape(tl.load(R_ptr + n * 16 + idx16).to(tl.float32), (4, 4))
    pre = tl.load(Pre_ptr + n * 4 + idx4).to(tl.float32)
    post4 = tl.load(Post_ptr + n * 4 + idx4).to(tl.float32)

    dR = tl.zeros((4, 4), dtype=tl.float32)
    dpre = tl.zeros((4,), dtype=tl.float32)

    for d0 in tl.static_range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        x4 = tl.load(X_ptr + n * (4 * D) + idx4[:, None] * D + offs_d[None, :], mask=mask_d[None, :], other=0.0).to(tl.float32)
        dskip = tl.load(DSkip_ptr + n * (4 * D) + idx4[:, None] * D + offs_d[None, :], mask=mask_d[None, :], other=0.0).to(tl.float32)
        dx_in = tl.load(DXIn_ptr + n * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        dx4 = tl.sum(R[:, :, None] * dskip[:, None, :], axis=0) + pre[:, None] * dx_in[None, :]
        tl.store(DX_ptr + n * (4 * D) + idx4[:, None] * D + offs_d[None, :], dx4, mask=mask_d[None, :])

        dpre += tl.sum(x4 * dx_in[None, :], axis=1)
        dR += tl.sum(dskip[:, None, :] * x4[None, :, :], axis=2)

    dot_pre = tl.sum(pre * dpre, axis=0)
    tl.store(DLogits_ptr + n * 24 + 16 + idx4, pre * (dpre - dot_pre))

    dpost4 = tl.load(DPost_ptr + n * 4 + idx4).to(tl.float32)
    dot_post = tl.sum(post4 * dpost4, axis=0)
    tl.store(DLogits_ptr + n * 24 + 20 + idx4, post4 * (dpost4 - 0.25 * dot_post))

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

    dl16 = R0 * (dR - tl.sum(R0 * dR, axis=1)[:, None])
    tl.store(DLogits_ptr + n * 24 + idx16, tl.reshape(dl16, (16,)))


class _TritonMHC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, logits):
        B, T, S, D = x.shape
        assert S == 4
        N = B * T
        x_flat = x.contiguous().view(N, 4, D)
        l_flat = logits.contiguous().view(N, 24)

        skip = torch.empty((N, 4, D), device=x.device, dtype=torch.float32)
        x_in = torch.empty((N, D), device=x.device, dtype=torch.float32)
        post = torch.empty((N, 4, 1), device=x.device, dtype=torch.float32)
        R = torch.empty((N, 4, 4), device=x.device, dtype=torch.float32)
        pre = torch.empty((N, 4), device=x.device, dtype=torch.float32)
        sums = torch.empty((N, 116), device=x.device, dtype=torch.float32)

        _mhc_fwd_kernel[(N,)](
            x_flat, l_flat, skip, x_in, post, R, pre, sums,
            N, D=D, BLOCK_D=512, num_warps=8,
        )
        ctx.save_for_backward(x_flat, R, pre, post, sums)
        ctx.shape_bt = (B, T, D, x.dtype)
        return skip.view(B, T, 4, D), x_in.view(B, T, D), post.view(B, T, 4, 1)

    @staticmethod
    def backward(ctx, d_skip, d_x_in, d_post):
        x_flat, R, pre, post, sums = ctx.saved_tensors
        B, T, D, x_dtype = ctx.shape_bt
        N = B * T
        d_x = torch.empty((N, 4, D), device=x_flat.device, dtype=x_dtype)
        d_logits = torch.empty((N, 24), device=x_flat.device, dtype=torch.float32)

        _mhc_bwd_kernel[(N,)](
            x_flat, R, pre, post, sums,
            d_skip.contiguous(), d_x_in.contiguous(), d_post.contiguous(),
            d_x, d_logits,
            N, D=D, BLOCK_D=512, num_warps=8,
        )
        return d_x.view(B, T, 4, D), d_logits.view(B, T, 24)


def triton_route(x, proj):
    with torch.autocast(x.device.type, enabled=False):
        logits = F.linear(x.mean(2).float(), proj.weight.float(), proj.bias.float())
    return _TritonMHC.apply(x, logits)
