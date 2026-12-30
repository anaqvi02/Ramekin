#!/usr/bin/env python3
"""exp_r10/cam_ops_r10.py — Isolated CleanCAM Triton writer (configurable prio_decay)
and reader (configurable cos_sink) for exp_r10/ without editing tracked models/*.py.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _cam_write_r10_fwd_kernel(
    Keys_ptr, Vals_ptr, Gates_ptr, Valid_ptr, Keep_ptr,
    K_init_ptr, V_init_ptr, Used_init_ptr, Prio_init_ptr,
    MCap_ptr,
    K_snaps_ptr, V_snaps_ptr, Used_snaps_ptr,
    K_fin_ptr, V_fin_ptr, Used_fin_ptr, Prio_fin_ptr,
    K_work_ptr, V_work_ptr,
    B, N_BLKS: tl.constexpr, M: tl.constexpr,
    THETA_HIT: tl.constexpr, PRIO_DECAY: tl.constexpr,
):
    b = tl.program_id(0)
    if b >= B:
        return

    slots = tl.arange(0, M)
    d32 = tl.arange(0, 32)
    d64 = tl.arange(0, 64)
    m_cap = tl.load(MCap_ptr)
    cap_mask = slots < m_cap

    used = tl.load(Used_init_ptr + b * M + slots).to(tl.float32)
    prio = tl.load(Prio_init_ptr + b * M + slots).to(tl.float32)

    kw_base = K_work_ptr + b * (M * 128)
    vw_base = V_work_ptr + b * (M * 256)
    ki_base = K_init_ptr + b * (M * 128)
    vi_base = V_init_ptr + b * (M * 256)
    for h in tl.static_range(4):
        k0 = tl.load(ki_base + slots[:, None] * 128 + h * 32 + d32[None, :]).to(tl.float32)
        tl.store(kw_base + slots[:, None] * 128 + h * 32 + d32[None, :], k0)
        v0 = tl.load(vi_base + slots[:, None] * 256 + h * 64 + d64[None, :]).to(tl.float32)
        tl.store(vw_base + slots[:, None] * 256 + h * 64 + d64[None, :], v0)

    S_W = N_BLKS * 4
    for blk in range(N_BLKS):
        ks_base = K_snaps_ptr + (b * N_BLKS + blk) * (M * 128)
        vs_base = V_snaps_ptr + (b * N_BLKS + blk) * (M * 256)
        for h in tl.static_range(4):
            tl.store(ks_base + slots[:, None] * 128 + h * 32 + d32[None, :],
                     tl.load(kw_base + slots[:, None] * 128 + h * 32 + d32[None, :]))
            tl.store(vs_base + slots[:, None] * 256 + h * 64 + d64[None, :],
                     tl.load(vw_base + slots[:, None] * 256 + h * 64 + d64[None, :]))
        tl.store(Used_snaps_ptr + (b * N_BLKS + blk) * M + slots, used)

        retain = tl.load(Keep_ptr + b * N_BLKS + blk) != 0
        if not retain:
            used = tl.zeros((M,), dtype=tl.float32)
            prio = tl.zeros((M,), dtype=tl.float32)
            z32 = tl.zeros((M, 32), dtype=tl.float32)
            z64 = tl.zeros((M, 64), dtype=tl.float32)
            for h in tl.static_range(4):
                tl.store(kw_base + slots[:, None] * 128 + h * 32 + d32[None, :], z32)
                tl.store(vw_base + slots[:, None] * 256 + h * 64 + d64[None, :], z64)

        prio *= PRIO_DECAY
        for j in tl.static_range(4):
            ii = blk * 4 + j
            step_idx = b * S_W + ii
            live = tl.load(Valid_ptr + step_idx).to(tl.float32)
            pt = tl.load(Gates_ptr + step_idx).to(tl.float32)

            occ_cap = (used >= 0.5) & cap_mask
            has_occ = (tl.sum(occ_cap.to(tl.int32), axis=0) > 0).to(tl.float32)

            sim = tl.zeros((M,), dtype=tl.float32)
            for h in tl.static_range(4):
                K_h = tl.load(kw_base + slots[:, None] * 128 + h * 32 + d32[None, :]).to(tl.float32)
                kt_h = tl.load(Keys_ptr + step_idx * 128 + h * 32 + d32).to(tl.float32)
                kt_n = kt_h / tl.sqrt(tl.sum(kt_h * kt_h, axis=0) + 1e-8)
                K_n = K_h / tl.sqrt(tl.sum(K_h * K_h, axis=1) + 1e-8)[:, None]
                sim += 0.25 * tl.sum(K_n * kt_n[None, :], axis=1)

            sim_occ = tl.where(occ_cap, sim, -1e4)
            s_star = tl.max(sim_occ, axis=0)
            phi_hit = tl.sigmoid(16.0 * (s_star - THETA_HIT)) * has_occ
            e_hit = tl.exp((sim_occ - s_star) * 50.0)
            w_hit = (e_hit / tl.sum(e_hit, axis=0)) * has_occ

            prio_occ = tl.where(cap_mask, prio, 1e4)
            m_min = tl.argmin(prio_occ, axis=0)
            p_min = tl.min(prio_occ, axis=0)
            sig_evict = tl.sigmoid(20.0 * (pt - p_min - 0.05))
            sig_pt = tl.where(p_min > 0.0, sig_evict, 1.0)
            phi_admit = (1.0 - phi_hit) * sig_pt

            w_admit = (slots == m_min).to(tl.float32)
            raw_w = phi_hit * w_hit + phi_admit * w_admit
            w_write = tl.minimum(raw_w, 1.0) * live

            for h in tl.static_range(4):
                K_h = tl.load(kw_base + slots[:, None] * 128 + h * 32 + d32[None, :]).to(tl.float32)
                kt_h = tl.load(Keys_ptr + step_idx * 128 + h * 32 + d32).to(tl.float32)
                tl.store(kw_base + slots[:, None] * 128 + h * 32 + d32[None, :],
                         (1.0 - w_write[:, None]) * K_h + w_write[:, None] * kt_h[None, :])
                V_h = tl.load(vw_base + slots[:, None] * 256 + h * 64 + d64[None, :]).to(tl.float32)
                vt_h = tl.load(Vals_ptr + step_idx * 256 + h * 64 + d64).to(tl.float32)
                tl.store(vw_base + slots[:, None] * 256 + h * 64 + d64[None, :],
                         (1.0 - w_write[:, None]) * V_h + w_write[:, None] * vt_h[None, :])

            used = tl.minimum(used + (w_write > 0.1).to(tl.float32), 1.0)
            prio = tl.where(w_write > 0.1, tl.maximum(prio, w_write * pt), prio)

    kf_base = K_fin_ptr + b * (M * 128)
    vf_base = V_fin_ptr + b * (M * 256)
    for h in tl.static_range(4):
        tl.store(kf_base + slots[:, None] * 128 + h * 32 + d32[None, :],
                 tl.load(kw_base + slots[:, None] * 128 + h * 32 + d32[None, :]))
        tl.store(vf_base + slots[:, None] * 256 + h * 64 + d64[None, :],
                 tl.load(vw_base + slots[:, None] * 256 + h * 64 + d64[None, :]))
    tl.store(Used_fin_ptr + b * M + slots, used)
    tl.store(Prio_fin_ptr + b * M + slots, prio)


def cam_write_r10_eval(keys, vals, gates, valid, keep, K_init, V_init, used_init, prio_init,
                       m_cap, theta_hit, prio_decay=0.999):
    B, S_W, _ = keys.shape
    N_BLKS = S_W // 4
    M = K_init.size(1)
    dev = keys.device
    K_snaps = torch.empty((B, N_BLKS, M, 128), device=dev, dtype=torch.float32)
    V_snaps = torch.empty((B, N_BLKS, M, 256), device=dev, dtype=torch.float32)
    used_snaps = torch.empty((B, N_BLKS, M), device=dev, dtype=torch.float32)
    K_fin = torch.empty((B, M, 128), device=dev, dtype=torch.float32)
    V_fin = torch.empty((B, M, 256), device=dev, dtype=torch.float32)
    used_fin = torch.empty((B, M), device=dev, dtype=torch.float32)
    prio_fin = torch.empty((B, M), device=dev, dtype=torch.float32)
    K_work = torch.empty((B, M, 128), device=dev, dtype=torch.float32)
    V_work = torch.empty((B, M, 256), device=dev, dtype=torch.float32)
    _cam_write_r10_fwd_kernel[(B,)](
        keys.contiguous(), vals.contiguous(), gates.contiguous(),
        valid.contiguous().to(torch.int8), keep.contiguous().to(torch.int8),
        K_init.contiguous(), V_init.contiguous(), used_init.contiguous(), prio_init.contiguous(),
        m_cap, K_snaps, V_snaps, used_snaps, K_fin, V_fin, used_fin, prio_fin,
        K_work, V_work, B, N_BLKS=N_BLKS, M=M,
        THETA_HIT=float(theta_hit), PRIO_DECAY=float(prio_decay),
        num_warps=8 if M >= 256 else 4,
    )
    return K_snaps, V_snaps, used_snaps, K_fin, V_fin, used_fin, prio_fin


@triton.jit
def _cam_read_r10_fwd_kernel(Q, K, V, Used, Vis, Out, Indices, Prob,
                             H: tl.constexpr, M: tl.constexpr, S: tl.constexpr,
                             DK: tl.constexpr, DV: tl.constexpr, PM: tl.constexpr,
                             INV_TAU: tl.constexpr, COS_SINK: tl.constexpr):
    pid = tl.program_id(0)
    bn, h = pid // H, pid % H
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
        w = tl.where(best > -1e30, tl.exp((best - peak) * INV_TAU), 0.)
        weights = tl.where(ranks[None, :] == r, w[:, None], weights)
        idx = tl.where(ranks[None, :] == r, col[:, None], idx)
        scores = tl.where(m[None, :] == col[:, None], -float('inf'), scores)

    w_sink = tl.exp((COS_SINK - peak) * INV_TAU)
    p = weights / (tl.sum(weights, axis=1) + w_sink)[:, None]
    saved = (pid * S + s[:, None]) * 4 + ranks[None, :]
    tl.store(Indices + saved, idx)
    tl.store(Prob + saved, p)
    selected = (bn * M + idx) * H + h
    vals = tl.load(V + selected[:, :, None] * DV + v[None, None, :], p[:, :, None] > 0., 0.).to(tl.float32)
    vis = tl.load(Vis + bn * S + s)
    out = tl.sum(p[:, :, None] * vals, axis=1) * vis[:, None]
    tl.store(Out + rows[:, None] * DV + v[None, :], out)


def cam_read_r10_eval(qh, Kh, Vh, used, vis, fixed_tau=None, reader_hook=None, j=0, cos_sink=0.30):
    B, NB, S, H, DK = qh.shape
    M, DV = Kh.size(2), Vh.size(4)
    q, k, v = qh.float().contiguous(), Kh.float().contiguous(), Vh.contiguous()
    vis_c = vis.reshape(B, NB, S).float().contiguous()
    out = v.new_empty((B, NB, S, H, DV))
    idx = q.new_empty((B * NB * H, S, 4), dtype=torch.int32)
    p = q.new_empty(idx.shape)
    if torch.is_tensor(fixed_tau):
        inv_tau = 1.0 / float(fixed_tau.flatten()[0].item())
    elif fixed_tau is not None:
        inv_tau = 1.0 / float(fixed_tau)
    else:
        inv_tau = 1.0 / 0.07
    _cam_read_r10_fwd_kernel[(B * NB * H,)](
        q, k, v, used.float().contiguous(), vis_c, out, idx, p,
        H, M, S, DK, DV, max(16, triton.next_power_of_2(M)),
        INV_TAU=inv_tau, COS_SINK=float(cos_sink),
    )
    if reader_hook is not None:
        reader_hook(j, idx.view(B, NB, H, S, 4), p.view(B, NB, H, S, 4), vis_c)
    return out
