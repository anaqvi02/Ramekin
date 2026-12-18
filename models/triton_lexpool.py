"""Fused Triton _pool_lexical: zero [B, T, L, D] HBM allocation (Exact Fwd + Bwd)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _lexpool_fwd_kernel(
    X_ptr, S_ptr, Seg_ptr, Good_ptr, Out_ptr, W_ptr,
    B, T, D: tl.constexpr, L_MAX: tl.constexpr, PAD_L: tl.constexpr, LAG_START: tl.constexpr, BLOCK_D: tl.constexpr,
):
    bt = tl.program_id(0)
    b = bt // T
    t = bt % T
    if b >= B:
        return

    seg_t = tl.load(Seg_ptr + b * T + t)
    idx_l = tl.arange(0, PAD_L)
    active_l = idx_l < L_MAX
    lags = LAG_START + idx_l
    t_src = t - lags
    in_bounds = active_l & (t_src >= 0)
    t_safe = tl.maximum(t_src, 0)
    seg_src = tl.load(Seg_ptr + b * T + t_safe, mask=in_bounds, other=-1)
    good_src = tl.load(Good_ptr + b * T + t_safe, mask=in_bounds, other=0) != 0
    valid = in_bounds & ((lags == 0) | ((seg_src == seg_t) & good_src))
    s_vals = tl.load(S_ptr + b * T + t_safe, mask=valid, other=-1e4).to(tl.float32)
    has_any = tl.sum(valid.to(tl.int32), axis=0) > 0
    s_masked = tl.where(valid, s_vals, -1e4)
    s_max = tl.max(s_masked, axis=0)
    exp_s = tl.where(valid, tl.exp(s_masked - s_max), 0.0)
    denom = tl.sum(exp_s, axis=0)
    w = tl.where(has_any & (denom > 0.0), exp_s / denom, 0.0)
    tl.store(W_ptr + bt * L_MAX + idx_l, w, mask=active_l)

    for d0 in tl.static_range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for l_idx in tl.static_range(0, L_MAX):
            l_val = LAG_START + l_idx
            ts = t - l_val
            if ts >= 0:
                is_ok = True if l_val == 0 else (
                    (tl.load(Seg_ptr + b * T + ts) == seg_t) and (tl.load(Good_ptr + b * T + ts) != 0)
                )
                if is_ok:
                    wl = tl.sum(tl.where(idx_l == l_idx, w, 0.0), axis=0)
                    xv = tl.load(X_ptr + (b * T + ts) * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    acc += wl * xv
        tl.store(Out_ptr + bt * D + offs_d, acc, mask=mask_d)


@triton.jit
def _lexpool_bwd_kernel(
    X_ptr, Seg_ptr, Good_ptr, W_ptr, DOut_ptr,
    DX_ptr, DS_ptr,
    B, T, D: tl.constexpr, L_MAX: tl.constexpr, PAD_L: tl.constexpr, LAG_START: tl.constexpr, BLOCK_D: tl.constexpr,
):
    bt = tl.program_id(0)
    b = bt // T
    t = bt % T
    if b >= B:
        return

    seg_t = tl.load(Seg_ptr + b * T + t)
    good_t = tl.load(Good_ptr + b * T + t) != 0
    idx_l = tl.arange(0, PAD_L)
    active_l = idx_l < L_MAX
    w = tl.load(W_ptr + bt * L_MAX + idx_l, mask=active_l, other=0.0).to(tl.float32)

    dw = tl.zeros((PAD_L,), dtype=tl.float32)
    for d0 in tl.static_range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        dout = tl.load(DOut_ptr + bt * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        for l_idx in tl.static_range(0, L_MAX):
            l_val = LAG_START + l_idx
            ts = t - l_val
            if ts >= 0:
                xv = tl.load(X_ptr + (b * T + ts) * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                dot_val = tl.sum(dout * xv, axis=0)
                dw = tl.where(idx_l == l_idx, dw + dot_val, dw)

    ds_local = w * (dw - tl.sum(w * dw, axis=0))
    for l_idx in tl.static_range(0, L_MAX):
        l_val = LAG_START + l_idx
        ts = t - l_val
        if ts >= 0:
            val = tl.sum(tl.where(idx_l == l_idx, ds_local, 0.0), axis=0)
            tl.atomic_add(DS_ptr + b * T + ts, val)

    for d0 in tl.static_range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        dx_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for l_idx in tl.static_range(0, L_MAX):
            l_val = LAG_START + l_idx
            td = t + l_val
            if td < T:
                is_ok = True if l_val == 0 else ((tl.load(Seg_ptr + b * T + td) == seg_t) and good_t)
                if is_ok:
                    w_td = tl.load(W_ptr + (b * T + td) * L_MAX + l_idx).to(tl.float32)
                    dout_td = tl.load(DOut_ptr + (b * T + td) * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    dx_acc += w_td * dout_td
        tl.store(DX_ptr + bt * D + offs_d, dx_acc, mask=mask_d)


class _TritonLexPool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_emb, s_tok, seg, good, lag_start: int, l_max: int):
        B, T, D = x_emb.shape
        x_c = x_emb.contiguous()
        s_c = s_tok.contiguous()
        seg_c = seg.contiguous()
        good_c = good.to(torch.int8).contiguous()
        out = torch.empty((B, T, D), device=x_emb.device, dtype=x_emb.dtype)
        w = torch.empty((B, T, l_max), device=x_emb.device, dtype=torch.float32)
        pad_l = triton.next_power_of_2(l_max)
        _lexpool_fwd_kernel[(B * T,)](
            x_c, s_c, seg_c, good_c, out, w,
            B, T, D=D, L_MAX=l_max, PAD_L=pad_l, LAG_START=lag_start, BLOCK_D=128, num_warps=4,
        )
        ctx.save_for_backward(x_c, seg_c, good_c, w)
        ctx.meta = (B, T, D, lag_start, l_max, pad_l, s_c.dtype)
        return out

    @staticmethod
    def backward(ctx, d_out):
        x_c, seg_c, good_c, w = ctx.saved_tensors
        B, T, D, lag_start, l_max, pad_l, s_dtype = ctx.meta
        dx = torch.empty_like(x_c)
        ds = torch.zeros((B, T), device=x_c.device, dtype=torch.float32)
        _lexpool_bwd_kernel[(B * T,)](
            x_c, seg_c, good_c, w, d_out.contiguous(),
            dx, ds,
            B, T, D=D, L_MAX=l_max, PAD_L=pad_l, LAG_START=lag_start, BLOCK_D=128, num_warps=4,
        )
        return dx, ds.to(s_dtype), None, None, None, None


def triton_lex_pool(x_emb, s_tok, seg, good, lag_start: int, l_max: int):
    return _TritonLexPool.apply(x_emb, s_tok, seg, good, lag_start, l_max)
