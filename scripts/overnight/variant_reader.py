"""G3.0 Triton sparse top-4 CAM reader with softmax1 null-slot sink (Exact Fwd + Bwd)."""
import torch
import triton
import triton.language as tl


COS_SINK = tl.constexpr(0.30)


@triton.jit
def _cam_read_g30_fwd_kernel(Q, K, V, Used, Vis, Out, Indices, Prob, Tau,
                             H: tl.constexpr, M: tl.constexpr, S: tl.constexpr,
                             DK: tl.constexpr, DV: tl.constexpr, PM: tl.constexpr):
    pid = tl.program_id(0)
    bn, h = pid // H, pid % H
    inv_tau = 1.0 / tl.load(Tau + h)
    s = tl.arange(0, S)
    m = tl.arange(0, PM)
    d = tl.arange(0, DK)
    v = tl.arange(0, DV)

    rows = (bn * S + s) * H + h
    q = tl.load(Q + rows[:, None] * DK + d[None, :]).to(tl.float32)
    k = tl.load(K + ((bn * M + m) * H + h)[:, None] * DK + d[None, :], m[:, None] < M, 0.).to(tl.float32)
    used = tl.load(Used + bn * M + m, m < M, 0.)
    scores = tl.dot(q, tl.trans(k), input_precision="ieee")
    scores = tl.where(used[None, :] >= 0.5, scores, -float('inf'))

    ranks = tl.arange(0, 4)
    idx = tl.zeros((S, 4), tl.int32)
    weights = tl.zeros((S, 4), tl.float32)
    for r in tl.static_range(4):
        best, col = tl.max(scores, axis=1, return_indices=True, return_indices_tie_break_left=True)
        if r == 0:
            peak = tl.maximum(tl.where(best > -1e30, best, COS_SINK), COS_SINK)
        w = tl.where(best > -1e30, tl.exp((best - peak) * inv_tau), 0.)
        weights = tl.where(ranks[None, :] == r, w[:, None], weights)
        idx = tl.where(ranks[None, :] == r, col[:, None], idx)
        scores = tl.where(m[None, :] == col[:, None], -float('inf'), scores)

    w_sink = tl.exp((COS_SINK - peak) * inv_tau)
    p = weights / (tl.sum(weights, axis=1) + w_sink)[:, None]
    saved = (pid * S + s[:, None]) * 4 + ranks[None, :]
    tl.store(Indices + saved, idx)
    tl.store(Prob + saved, p)
    selected = (bn * M + idx) * H + h
    vals = tl.load(V + selected[:, :, None] * DV + v[None, None, :], p[:, :, None] > 0., 0.).to(tl.float32)
    vis = tl.load(Vis + bn * S + s)
    out = tl.sum(p[:, :, None] * vals, axis=1) * vis[:, None]
    tl.store(Out + rows[:, None] * DV + v[None, :], out)


@triton.jit
def _cam_read_g30_bwd_kernel(Q, K, V, Vis, Indices, Prob, DO, DQ, DK_out, DV_out, Tau, DT,
                             H: tl.constexpr, M: tl.constexpr, S: tl.constexpr,
                             DK: tl.constexpr, DV: tl.constexpr):
    pid = tl.program_id(0)
    bn, h = pid // H, pid % H
    inv_tau = 1.0 / tl.load(Tau + h)
    s = tl.arange(0, S)
    d = tl.arange(0, DK)
    v = tl.arange(0, DV)
    rows = (bn * S + s) * H + h
    saved = (pid * S + s[:, None]) * 4 + tl.arange(0, 4)[None, :]
    idx = tl.load(Indices + saved)
    p = tl.load(Prob + saved)
    selected = (bn * M + idx) * H + h
    kv = selected[:, :, None] * DV + v[None, None, :]
    kk = selected[:, :, None] * DK + d[None, None, :]
    active = p[:, :, None] > 0.
    vis = tl.load(Vis + bn * S + s)
    do = tl.load(DO + rows[:, None] * DV + v[None, :]).to(tl.float32) * vis[:, None]
    vals = tl.load(V + kv, active, 0.).to(tl.float32)
    dp = tl.sum(do[:, None, :] * vals, axis=2)
    # Exact for softmax1 too: d(out)/d(s_k) = p_k * (dp_k - sum_r p_r * dp_r) / tau
    ds = p * (dp - tl.sum(p * dp, axis=1)[:, None]) * inv_tau
    keys = tl.load(K + kk, active, 0.)
    dq = tl.sum(ds[:, :, None] * keys, axis=1)
    tl.store(DQ + rows[:, None] * DK + d[None, :], dq)
    q = tl.load(Q + rows[:, None] * DK + d[None, :])
    scores = tl.sum(keys * q[:, None, :], axis=2)
    dt = -inv_tau * tl.sum(ds * (scores - COS_SINK))
    tl.store(DT + pid, dt)
    tl.atomic_add(DK_out + kk, ds[:, :, None] * q[:, None, :], active, sem='relaxed')
    tl.atomic_add(DV_out + kv, p[:, :, None] * do[:, None, :], active, sem='relaxed')


class _TritonCAMReadG30(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qh, Kh, Vh, used, vis, tau, hook, j):
        B, NB, S, H, DK = qh.shape
        M, DV = Kh.size(2), Vh.size(4)
        q, k, v = qh.float().contiguous(), Kh.float().contiguous(), Vh.contiguous()
        vis = vis.reshape(B, NB, S).float().contiguous()
        out = v.new_empty((B, NB, S, H, DV))
        idx = q.new_empty((B * NB * H, S, 4), dtype=torch.int32)
        p = q.new_empty(idx.shape)
        grid = (B * NB * H,)
        _cam_read_g30_fwd_kernel[grid](q, k, v, used.float().contiguous(), vis, out, idx, p, tau,
                                       H, M, S, DK, DV, max(16, triton.next_power_of_2(M)))
        if hook is not None:
            shape = (B, NB, H, S, 4)
            hook(j, idx.view(shape), p.view(shape), vis)
        ctx.save_for_backward(q, k, v, vis, idx, p, tau)
        ctx.input_types = qh.dtype, Kh.dtype
        return out

    @staticmethod
    def backward(ctx, d_out):
        q, k, v, vis, idx, p, tau = ctx.saved_tensors
        B, NB, S, H, DK = q.shape
        dq = torch.empty_like(q)
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(v, dtype=torch.float32)
        grid = (B * NB * H,)
        dt = q.new_empty((B * NB, H))
        _cam_read_g30_bwd_kernel[grid](q, k, v, vis, idx, p, d_out.contiguous(), dq, dk, dv, tau, dt,
                                       H, k.size(2), S, DK, v.size(4))
        dt_q, dt_k = ctx.input_types
        return dq.to(dt_q), dk.to(dt_k), dv.to(v.dtype), None, None, dt.sum(0), None, None
