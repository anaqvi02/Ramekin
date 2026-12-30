#!/usr/bin/env python3
"""exp_speed/fast_cortex_autograd.py — Fused single-launch Triton fwd+bwd for ParallelBlockCortex.

Forward:  grid=(B,), loops blk = 0 .. NB-1. Saves H_PREV[B,NB,N,D] & F_PREV[B,NB,N,DF,DF] (bf16).
Backward: grid=(B,), loops blk = NB-1 .. 0. Recomputes 1 block from saved (h_prev, F_prev),
          propagates (dh_next, dF_next) on-chip, accumulates per-CTA weight grads [B, ...]
          (zero atomic contention, deterministic), and sums over B once after kernel exit.

All head ops use flat 2D [64, 16] Tensor-Core tl.dot tiles (for hh in range(4)).
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parent.parent
for _d in (ROOT / "models", ROOT / "scripts", ROOT, ROOT / "exp_speed"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))


@triton.jit
def _softmax_64(x):
    x_max = tl.max(x, axis=1, keep_dims=True)
    num = tl.exp(x - x_max)
    return num / tl.sum(num, axis=1, keep_dims=True)


@triton.jit
def _cortex_fwd_save_kernel(
    INP_ptr, RST_ptr, H_IN_ptr, F_IN_ptr,
    TAU_ptr, GEOM_ptr, I_ptr,
    G_ROUTE_ptr, G_LAT_ptr, CN_W_ptr,
    WQ_ptr, WK_ptr, WVD_ptr, WVN_ptr,
    WNMDA_ptr, BNMDA_ptr,
    WGH_ptr, WGU_ptr, BG_ptr,
    WFQ_ptr, WFOUT_ptr,
    WFK_ptr, WFV_ptr, WFA_ptr, BFA_ptr, WFB_ptr, BFB_ptr,
    OUT_ptr, H_OUT_ptr, F_OUT_ptr,
    H_SAVE_ptr, F_SAVE_ptr,
    NB: tl.constexpr, N: tl.constexpr, D: tl.constexpr,
    DH: tl.constexpr, DF: tl.constexpr, KTICKS: tl.constexpr,
    EPS: tl.constexpr, INV_SQRT_DH: tl.constexpr, INV_D: tl.constexpr,
    SAVE_FOR_BWD: tl.constexpr,
):
    b = tl.program_id(0)
    offs_n = tl.arange(0, N)
    offs_d = tl.arange(0, D)
    offs_dh = tl.arange(0, DH)
    offs_df = tl.arange(0, DF)

    idx_nn = offs_n[:, None] * N + offs_n[None, :]
    idx_nd = offs_n[:, None] * D + offs_d[None, :]
    idx_dd = offs_d[:, None] * D + offs_d[None, :]
    idx_ddh = offs_d[:, None] * DH + offs_dh[None, :]
    idx_dhd = offs_dh[:, None] * D + offs_d[None, :]
    idx_ddf = offs_d[:, None] * DF + offs_df[None, :]
    idx_dfd = offs_df[:, None] * D + offs_d[None, :]
    idx_dff = offs_df[:, None] * DF + offs_df[None, :]

    g_route = tl.load(G_ROUTE_ptr).to(tl.float32)
    g_lat = tl.load(G_LAT_ptr).to(tl.float32)
    cn_w = tl.load(CN_W_ptr + offs_d).to(tl.float32)
    b_nmda = tl.load(BNMDA_ptr + offs_d).to(tl.float32)
    b_g = tl.load(BG_ptr + offs_d).to(tl.float32)
    b_fa = tl.load(BFA_ptr).to(tl.float32)
    b_fb = tl.load(BFB_ptr).to(tl.float32)

    h_prev = tl.load(H_IN_ptr + b * N * D + idx_nd).to(tl.float32)
    f_in_base = F_IN_ptr + b * N * DF * DF
    f_out_base = F_OUT_ptr + b * N * DF * DF
    for ni in range(N):
        tl.store(f_out_base + ni * DF * DF + idx_dff, tl.load(f_in_base + ni * DF * DF + idx_dff))

    w_fa = tl.load(WFA_ptr + offs_d).to(tl.float32)
    w_fb = tl.load(WFB_ptr + offs_d).to(tl.float32)

    for blk in range(NB):
        rst_b = tl.load(RST_ptr + b * NB + blk) != 0
        h_prev = tl.where(rst_b, 0.0, h_prev)

        if SAVE_FOR_BWD:
            tl.store(H_SAVE_ptr + (b * NB + blk) * N * D + idx_nd, h_prev.to(tl.bfloat16))

        is_inp = offs_n[:, None] < 16
        inp_val = tl.load(INP_ptr + (b * NB + blk) * 16 * D + idx_nd, mask=is_inp, other=0.0).to(tl.float32)
        h_cur = h_prev + inp_val

        rms_p = tl.rsqrt(tl.sum(h_prev * h_prev, axis=1, keep_dims=True) * INV_D + EPS)
        hn_prev = (h_prev * rms_p * cn_w[None, :]).to(tl.bfloat16)

        w_fq = tl.load(WFQ_ptr + idx_ddf).to(tl.bfloat16)
        qf = tl.dot(hn_prev, w_fq).to(tl.float32)
        qf = qf * tl.rsqrt(tl.maximum(tl.sum(qf * qf, axis=1, keep_dims=True), 1e-16))

        f_msg_raw = tl.zeros((N, DF), dtype=tl.float32)
        for j in range(DF):
            qj = tl.load(f_out_base + offs_n[:, None] * (DF * DF) + offs_df[None, :] * DF + j).to(tl.float32)
            qj = tl.where(rst_b, 0.0, qj)
            if rst_b:
                tl.store(f_out_base + offs_n[:, None] * (DF * DF) + offs_df[None, :] * DF + j, qj)
            if SAVE_FOR_BWD:
                tl.store(F_SAVE_ptr + (b * NB + blk) * N * DF * DF + offs_n[:, None] * (DF * DF) + offs_df[None, :] * DF + j, qj.to(tl.bfloat16))
            q_col = tl.sum(tl.where(offs_df[None, :] == j, qf, 0.0), axis=1, keep_dims=True)
            f_msg_raw += qj * q_col
        w_fout = tl.load(WFOUT_ptr + idx_dfd).to(tl.bfloat16)
        f_msg = tl.dot(f_msg_raw.to(tl.bfloat16), w_fout).to(tl.bfloat16)

        tau = tl.load(TAU_ptr + idx_nn).to(tl.float32)
        one_m_tau = 1.0 - tau

        for _tick in range(KTICKS):
            rms_c = tl.rsqrt(tl.sum(h_cur * h_cur, axis=1, keep_dims=True) * INV_D + EPS)
            hn_cur = (h_cur * rms_c * cn_w[None, :]).to(tl.bfloat16)

            A_bar = tl.zeros((N, N), dtype=tl.float32)
            nmda_acc = tl.zeros((N, D), dtype=tl.float32)
            m_drive = tl.zeros((N, D), dtype=tl.float32)

            for hh in range(4):
                wkh = tl.load(WK_ptr + hh * D * DH + idx_ddh).to(tl.bfloat16)
                wvdh = tl.load(WVD_ptr + hh * D * DH + idx_ddh).to(tl.bfloat16)
                wvnh = tl.load(WVN_ptr + hh * D * DH + idx_ddh).to(tl.bfloat16)
                wqh = tl.load(WQ_ptr + hh * D * DH + idx_ddh).to(tl.bfloat16)

                kph = tl.dot(hn_prev, wkh).to(tl.bfloat16)
                vdph = tl.dot(hn_prev, wvdh).to(tl.bfloat16)
                vnph = tl.dot(hn_prev, wvnh).to(tl.bfloat16)

                qh = tl.dot(hn_cur, wqh).to(tl.bfloat16)
                kch = tl.dot(hn_cur, wkh).to(tl.bfloat16)
                vdch = tl.dot(hn_cur, wvdh).to(tl.bfloat16)
                vnch = tl.dot(hn_cur, wvnh).to(tl.bfloat16)

                gh = tl.load(GEOM_ptr + hh * N * N + idx_nn).to(tl.float32)
                lh = (one_m_tau * tl.dot(qh, tl.trans(kch)).to(tl.float32)
                      + tau * tl.dot(qh, tl.trans(kph)).to(tl.float32)) * INV_SQRT_DH + gh
                Ah = _softmax_64(lh)
                A_bar += 0.25 * Ah

                Afh = (Ah * one_m_tau).to(tl.bfloat16)
                Ash = (Ah * tau).to(tl.bfloat16)
                mdh = (tl.dot(Afh, vdch).to(tl.float32) + tl.dot(Ash, vdph).to(tl.float32)).to(tl.bfloat16)
                mnh = (tl.dot(Afh, vnch).to(tl.float32) + tl.dot(Ash, vnph).to(tl.float32)).to(tl.bfloat16)

                wnh = tl.load(WNMDA_ptr + hh * DH * D + idx_dhd).to(tl.bfloat16)
                nmda_acc += tl.dot(mnh, wnh).to(tl.float32)

                eh = tl.where((offs_dh[:, None] + hh * DH) == offs_d[None, :], 1.0, 0.0).to(tl.bfloat16)
                m_drive += tl.dot(mdh, eh).to(tl.float32)

            A_bar_bf = A_bar.to(tl.bfloat16)
            m_drive += tl.dot(A_bar_bf, f_msg).to(tl.float32)
            nmda_sig = tl.sigmoid(nmda_acc + b_nmda[None, :])
            u = m_drive * nmda_sig

            m_norm = tl.sqrt(tl.sum(m_drive * m_drive, axis=1, keep_dims=True) + 1e-6)
            u_norm = tl.sqrt(tl.sum(u * u, axis=1, keep_dims=True) + 1e-6)
            u_rms = tl.sqrt(tl.sum(u * u, axis=1, keep_dims=True) * INV_D + 1e-6)

            I_ij = tl.load(I_ptr + idx_nn).to(tl.bfloat16)
            route_col = tl.sum(tl.dot(A_bar_bf, tl.broadcast_to(m_norm.to(tl.bfloat16), (N, DH))).to(tl.float32), axis=1, keep_dims=True) * (1.0 / DH)
            lat_col = tl.sum(tl.dot(I_ij, tl.broadcast_to(u_norm.to(tl.bfloat16), (N, DH))).to(tl.float32), axis=1, keep_dims=True) * (1.0 / DH)
            denom = u_rms * (1.0 + g_route * route_col + g_lat * lat_col)
            u_hat = u / denom

            u_bf = u_hat.to(tl.bfloat16)
            w_gh = tl.load(WGH_ptr + idx_dd).to(tl.bfloat16)
            g_logit = tl.dot(h_cur.to(tl.bfloat16), w_gh).to(tl.float32) + b_g[None, :]
            for hh in range(4):
                eh_t = tl.where((offs_dh[None, :] + hh * DH) == offs_d[:, None], 1.0, 0.0).to(tl.bfloat16)
                uhh = tl.dot(u_bf, eh_t).to(tl.bfloat16)
                wguh = tl.load(WGU_ptr + hh * DH * D + idx_dhd).to(tl.bfloat16)
                g_logit += tl.dot(uhh, wguh).to(tl.float32)
            g = tl.sigmoid(g_logit)
            h_cur = (1.0 - g) * h_cur + g * u_hat

        h_bf = h_cur.to(tl.bfloat16)
        w_fk = tl.load(WFK_ptr + idx_ddf).to(tl.bfloat16)
        w_fv = tl.load(WFV_ptr + idx_ddf).to(tl.bfloat16)
        kf = tl.dot(h_bf, w_fk).to(tl.float32)
        kf = kf * tl.rsqrt(tl.maximum(tl.sum(kf * kf, axis=1, keep_dims=True), 1e-16))
        vf = tl.dot(h_bf, w_fv).to(tl.float32)
        af = tl.sigmoid(tl.sum(h_cur * w_fa[None, :], axis=1, keep_dims=True) + b_fa)
        bf = tl.sigmoid(tl.sum(h_cur * w_fb[None, :], axis=1, keep_dims=True) + b_fb)

        Fk = tl.zeros((N, DF), dtype=tl.float32)
        for j in range(DF):
            Fj = tl.load(f_out_base + offs_n[:, None] * (DF * DF) + offs_df[None, :] * DF + j).to(tl.float32)
            Fj = af * Fj
            k_col = tl.sum(tl.where(offs_df[None, :] == j, kf, 0.0), axis=1, keep_dims=True)
            Fk += Fj * k_col
        err = bf * (vf - Fk)
        for j in range(DF):
            Fj = tl.load(f_out_base + offs_n[:, None] * (DF * DF) + offs_df[None, :] * DF + j).to(tl.float32)
            k_col = tl.sum(tl.where(offs_df[None, :] == j, kf, 0.0), axis=1, keep_dims=True)
            tl.store(f_out_base + offs_n[:, None] * (DF * DF) + offs_df[None, :] * DF + j, af * Fj + err * k_col)

        h_prev = h_cur
        is_out = offs_n[:, None] >= 48
        tl.store(OUT_ptr + (b * NB + blk) * 16 * D + (offs_n[:, None] - 48) * D + offs_d[None, :], h_cur, mask=is_out)

    tl.store(H_OUT_ptr + b * N * D + idx_nd, h_prev)


@triton.jit
def _cortex_bwd_kernel(
    # Saved & forward inputs
    INP_ptr, RST_ptr, H_SAVE_ptr, F_SAVE_ptr,
    TAU_ptr, GEOM_ptr, I_ptr,
    G_ROUTE_ptr, G_LAT_ptr, CN_W_ptr,
    WQ_ptr, WK_ptr, WVD_ptr, WVN_ptr,
    WNMDA_ptr, BNMDA_ptr,
    WGH_ptr, WGU_ptr, BG_ptr,
    WFQ_ptr, WFOUT_ptr,
    WFK_ptr, WFV_ptr, WFA_ptr, BFA_ptr, WFB_ptr, BFB_ptr,
    # Upstream grads
    DOUT_ptr, DH_OUT_ptr, DF_OUT_ptr,
    # Input grads (per-batch, exact)
    DINP_ptr, DH_IN_ptr, DF_IN_ptr,
    # Per-CTA workspace for weight/geom grads (summed over B outside kernel, ZERO atomics!)
    DWQ_ptr, DWK_ptr, DWVD_ptr, DWVN_ptr,
    DWNMDA_ptr, DBNMDA_ptr,
    DWGH_ptr, DWGU_ptr, DBG_ptr,
    DWFQ_ptr, DWFOUT_ptr,
    DWFK_ptr, DWFV_ptr, DWFA_ptr, DBFA_ptr, DWFB_ptr, DBFB_ptr,
    DCN_W_ptr, DTAU_ptr, DGEOM_ptr, DI_ptr, DGR_ptr, DGL_ptr,
    # Scratch for running dF [B, N, DF, DF]
    DF_WORK_ptr,
    NB: tl.constexpr, N: tl.constexpr, D: tl.constexpr,
    DH: tl.constexpr, DF: tl.constexpr,
    EPS: tl.constexpr, INV_SQRT_DH: tl.constexpr, INV_D: tl.constexpr,
):
    """Reverse scan blk = NB-1 .. 0 for KTICKS=2."""
    b = tl.program_id(0)
    offs_n = tl.arange(0, N)
    offs_d = tl.arange(0, D)
    offs_dh = tl.arange(0, DH)
    offs_df = tl.arange(0, DF)

    idx_nn = offs_n[:, None] * N + offs_n[None, :]
    idx_nd = offs_n[:, None] * D + offs_d[None, :]
    idx_dd = offs_d[:, None] * D + offs_d[None, :]
    idx_ddh = offs_d[:, None] * DH + offs_dh[None, :]
    idx_dhd = offs_dh[:, None] * D + offs_d[None, :]
    idx_ddf = offs_d[:, None] * DF + offs_df[None, :]
    idx_dfd = offs_df[:, None] * D + offs_d[None, :]
    idx_dff = offs_df[:, None] * DF + offs_df[None, :]

    g_route = tl.load(G_ROUTE_ptr).to(tl.float32)
    g_lat = tl.load(G_LAT_ptr).to(tl.float32)
    cn_w = tl.load(CN_W_ptr + offs_d).to(tl.float32)
    b_nmda = tl.load(BNMDA_ptr + offs_d).to(tl.float32)
    b_g = tl.load(BG_ptr + offs_d).to(tl.float32)
    b_fa = tl.load(BFA_ptr).to(tl.float32)
    b_fb = tl.load(BFB_ptr).to(tl.float32)
    w_fa = tl.load(WFA_ptr + offs_d).to(tl.float32)
    w_fb = tl.load(WFB_ptr + offs_d).to(tl.float32)

    tau = tl.load(TAU_ptr + idx_nn).to(tl.bfloat16).to(tl.float32)
    one_m_tau = 1.0 - tau
    I_bf = tl.load(I_ptr + idx_nn).to(tl.bfloat16)

    # Init running downstream gradients
    dh_next = tl.load(DH_OUT_ptr + b * N * D + idx_nd).to(tl.float32)
    df_work_base = DF_WORK_ptr + b * N * DF * DF
    df_out_base = DF_OUT_ptr + b * N * DF * DF
    for ni in range(N):
        tl.store(df_work_base + ni * DF * DF + idx_dff, tl.load(df_out_base + ni * DF * DF + idx_dff))

    # Per-CTA accumulators for small vectors/matrices (all others updated directly in workspace)
    acc_cn_w = tl.zeros((D,), dtype=tl.float32)
    acc_bnmda = tl.zeros((D,), dtype=tl.float32)
    acc_bg = tl.zeros((D,), dtype=tl.float32)
    acc_wfa = tl.zeros((D,), dtype=tl.float32)
    acc_wfb = tl.zeros((D,), dtype=tl.float32)
    acc_bfa = 0.0
    acc_bfb = 0.0
    acc_gr = 0.0
    acc_gl = 0.0
    acc_wfq = tl.zeros((D, DF), dtype=tl.float32)
    acc_wfout = tl.zeros((DF, D), dtype=tl.float32)
    acc_wfk = tl.zeros((D, DF), dtype=tl.float32)
    acc_wfv = tl.zeros((D, DF), dtype=tl.float32)

    # Zero per-CTA L2-hot [64, 64] accumulators (saves 48KB SMEM!)
    tl.store(DTAU_ptr + b * N * N + idx_nn, 0.0)
    tl.store(DI_ptr + b * N * N + idx_nn, 0.0)
    tl.store(DWGH_ptr + b * D * D + idx_dd, 0.0)

    # Zero per-head workspaces (WQ/WK/WVD/WVN/WNMDA/WGU/GEOM)
    for hh in range(4):
        tl.store(DWQ_ptr + (b * 4 + hh) * D * DH + idx_ddh, 0.0)
        tl.store(DWK_ptr + (b * 4 + hh) * D * DH + idx_ddh, 0.0)
        tl.store(DWVD_ptr + (b * 4 + hh) * D * DH + idx_ddh, 0.0)
        tl.store(DWVN_ptr + (b * 4 + hh) * D * DH + idx_ddh, 0.0)
        tl.store(DWNMDA_ptr + (b * 4 + hh) * DH * D + idx_dhd, 0.0)
        tl.store(DWGU_ptr + (b * 4 + hh) * DH * D + idx_dhd, 0.0)
        tl.store(DGEOM_ptr + (b * 4 + hh) * N * N + idx_nn, 0.0)

    w_fq = tl.load(WFQ_ptr + idx_ddf).to(tl.bfloat16)
    w_fout = tl.load(WFOUT_ptr + idx_dfd).to(tl.bfloat16)
    w_fk = tl.load(WFK_ptr + idx_ddf).to(tl.bfloat16)
    w_fv = tl.load(WFV_ptr + idx_ddf).to(tl.bfloat16)
    w_gh = tl.load(WGH_ptr + idx_dd).to(tl.bfloat16)

    for step_idx in range(NB):
        blk = NB - 1 - step_idx
        rst_b = tl.load(RST_ptr + b * NB + blk) != 0

        # Add output gradient on rows 48..63
        is_out = offs_n[:, None] >= 48
        d_out_blk = tl.load(DOUT_ptr + (b * NB + blk) * 16 * D + (offs_n[:, None] - 48) * D + offs_d[None, :], mask=is_out, other=0.0).to(tl.float32)
        dh_cur = dh_next + d_out_blk

        # Load saved block-entry state (post-reset!)
        h_prev = tl.load(H_SAVE_ptr + (b * NB + blk) * N * D + idx_nd).to(tl.float32)
        is_inp = offs_n[:, None] < 16
        inp_val = tl.load(INP_ptr + (b * NB + blk) * 16 * D + idx_nd, mask=is_inp, other=0.0).to(tl.float32)
        h0 = h_prev + inp_val

        # Recompute hn_prev and f_msg
        r2_p = tl.sum(h_prev * h_prev, axis=1, keep_dims=True) * INV_D + EPS
        rms_p = tl.rsqrt(r2_p)
        hn_prev_f = h_prev * rms_p * cn_w[None, :]
        hn_prev = hn_prev_f.to(tl.bfloat16)

        qf_raw = tl.dot(hn_prev, w_fq).to(tl.float32)
        qf_n2 = tl.maximum(tl.sum(qf_raw * qf_raw, axis=1, keep_dims=True), 1e-16)
        qf_inv = tl.rsqrt(qf_n2)
        qf = qf_raw * qf_inv

        f_save_base = F_SAVE_ptr + (b * NB + blk) * N * DF * DF
        f_msg_raw = tl.zeros((N, DF), dtype=tl.float32)
        for j in range(DF):
            Fj = tl.load(f_save_base + offs_n[:, None] * (DF * DF) + offs_df[None, :] * DF + j).to(tl.float32)
            q_col = tl.sum(tl.where(offs_df[None, :] == j, qf, 0.0), axis=1, keep_dims=True)
            f_msg_raw += Fj * q_col
        f_msg_bf = tl.dot(f_msg_raw.to(tl.bfloat16), w_fout).to(tl.bfloat16)

        # ---- Recompute tick 0 -> h1 ----
        r2_0 = tl.sum(h0 * h0, axis=1, keep_dims=True) * INV_D + EPS
        rms_0 = tl.rsqrt(r2_0)
        hn0 = (h0 * rms_0 * cn_w[None, :]).to(tl.bfloat16)
        Abar0 = tl.zeros((N, N), dtype=tl.float32)
        nmda0 = tl.zeros((N, D), dtype=tl.float32)
        md0 = tl.zeros((N, D), dtype=tl.float32)
        for hh in range(4):
            wkh = tl.load(WK_ptr + hh * D * DH + idx_ddh).to(tl.bfloat16)
            wvdh = tl.load(WVD_ptr + hh * D * DH + idx_ddh).to(tl.bfloat16)
            wvnh = tl.load(WVN_ptr + hh * D * DH + idx_ddh).to(tl.bfloat16)
            wqh = tl.load(WQ_ptr + hh * D * DH + idx_ddh).to(tl.bfloat16)
            kph = tl.dot(hn_prev, wkh).to(tl.bfloat16)
            vdph = tl.dot(hn_prev, wvdh).to(tl.bfloat16)
            vnph = tl.dot(hn_prev, wvnh).to(tl.bfloat16)
            qh = tl.dot(hn0, wqh).to(tl.bfloat16)
            kch = tl.dot(hn0, wkh).to(tl.bfloat16)
            vdch = tl.dot(hn0, wvdh).to(tl.bfloat16)
            vnch = tl.dot(hn0, wvnh).to(tl.bfloat16)
            gh = tl.load(GEOM_ptr + hh * N * N + idx_nn).to(tl.float32)
            Ah = _softmax_64((one_m_tau * tl.dot(qh, tl.trans(kch)).to(tl.float32) + tau * tl.dot(qh, tl.trans(kph)).to(tl.float32)) * INV_SQRT_DH + gh)
            Abar0 += 0.25 * Ah
            Afh = (Ah * one_m_tau).to(tl.bfloat16)
            Ash = (Ah * tau).to(tl.bfloat16)
            mdh = (tl.dot(Afh, vdch).to(tl.float32) + tl.dot(Ash, vdph).to(tl.float32)).to(tl.bfloat16)
            mnh = (tl.dot(Afh, vnch).to(tl.float32) + tl.dot(Ash, vnph).to(tl.float32)).to(tl.bfloat16)
            nmda0 += tl.dot(mnh, tl.load(WNMDA_ptr + hh * DH * D + idx_dhd).to(tl.bfloat16)).to(tl.float32)
            eh = tl.where((offs_dh[:, None] + hh * DH) == offs_d[None, :], 1.0, 0.0).to(tl.bfloat16)
            md0 += tl.dot(mdh, eh).to(tl.float32)
        Abar0_bf = Abar0.to(tl.bfloat16)
        md0 += tl.dot(Abar0_bf, f_msg_bf).to(tl.float32)
        sig_n0 = tl.sigmoid(nmda0 + b_nmda[None, :])
        u0 = md0 * sig_n0
        mn0 = tl.sqrt(tl.sum(md0 * md0, axis=1, keep_dims=True) + 1e-6)
        un0 = tl.sqrt(tl.sum(u0 * u0, axis=1, keep_dims=True) + 1e-6)
        urms0 = tl.sqrt(tl.sum(u0 * u0, axis=1, keep_dims=True) * INV_D + 1e-6)
        rc0 = tl.sum(tl.dot(Abar0_bf, tl.broadcast_to(mn0.to(tl.bfloat16), (N, DH))).to(tl.float32), axis=1, keep_dims=True) * (1.0 / DH)
        lc0 = tl.sum(tl.dot(I_bf, tl.broadcast_to(un0.to(tl.bfloat16), (N, DH))).to(tl.float32), axis=1, keep_dims=True) * (1.0 / DH)
        s0 = 1.0 + g_route * rc0 + g_lat * lc0
        den0 = urms0 * s0
        uh0 = u0 / den0
        uh0_bf = uh0.to(tl.bfloat16)
        gl0 = tl.dot(h0.to(tl.bfloat16), w_gh).to(tl.float32) + b_g[None, :]
        for hh in range(4):
            eh_t = tl.where((offs_dh[None, :] + hh * DH) == offs_d[:, None], 1.0, 0.0).to(tl.bfloat16)
            gl0 += tl.dot(tl.dot(uh0_bf, eh_t).to(tl.bfloat16), tl.load(WGU_ptr + hh * DH * D + idx_dhd).to(tl.bfloat16)).to(tl.float32)
        g0 = tl.sigmoid(gl0)
        h1 = (1.0 - g0) * h0 + g0 * uh0

        # ---- Recompute tick 1 -> h2 (final h_cur) ----
        r2_1 = tl.sum(h1 * h1, axis=1, keep_dims=True) * INV_D + EPS
        rms_1 = tl.rsqrt(r2_1)
        hn1 = (h1 * rms_1 * cn_w[None, :]).to(tl.bfloat16)
        Abar1 = tl.zeros((N, N), dtype=tl.float32)
        nmda1 = tl.zeros((N, D), dtype=tl.float32)
        md1 = tl.zeros((N, D), dtype=tl.float32)
        for hh in range(4):
            wkh = tl.load(WK_ptr + hh * D * DH + idx_ddh).to(tl.bfloat16)
            wvdh = tl.load(WVD_ptr + hh * D * DH + idx_ddh).to(tl.bfloat16)
            wvnh = tl.load(WVN_ptr + hh * D * DH + idx_ddh).to(tl.bfloat16)
            wqh = tl.load(WQ_ptr + hh * D * DH + idx_ddh).to(tl.bfloat16)
            kph = tl.dot(hn_prev, wkh).to(tl.bfloat16)
            vdph = tl.dot(hn_prev, wvdh).to(tl.bfloat16)
            vnph = tl.dot(hn_prev, wvnh).to(tl.bfloat16)
            qh = tl.dot(hn1, wqh).to(tl.bfloat16)
            kch = tl.dot(hn1, wkh).to(tl.bfloat16)
            vdch = tl.dot(hn1, wvdh).to(tl.bfloat16)
            vnch = tl.dot(hn1, wvnh).to(tl.bfloat16)
            gh = tl.load(GEOM_ptr + hh * N * N + idx_nn).to(tl.float32)
            Ah = _softmax_64((one_m_tau * tl.dot(qh, tl.trans(kch)).to(tl.float32) + tau * tl.dot(qh, tl.trans(kph)).to(tl.float32)) * INV_SQRT_DH + gh)
            Abar1 += 0.25 * Ah
            Afh = (Ah * one_m_tau).to(tl.bfloat16)
            Ash = (Ah * tau).to(tl.bfloat16)
            mdh = (tl.dot(Afh, vdch).to(tl.float32) + tl.dot(Ash, vdph).to(tl.float32)).to(tl.bfloat16)
            mnh = (tl.dot(Afh, vnch).to(tl.float32) + tl.dot(Ash, vnph).to(tl.float32)).to(tl.bfloat16)
            nmda1 += tl.dot(mnh, tl.load(WNMDA_ptr + hh * DH * D + idx_dhd).to(tl.bfloat16)).to(tl.float32)
            eh = tl.where((offs_dh[:, None] + hh * DH) == offs_d[None, :], 1.0, 0.0).to(tl.bfloat16)
            md1 += tl.dot(mdh, eh).to(tl.float32)
        Abar1_bf = Abar1.to(tl.bfloat16)
        md1 += tl.dot(Abar1_bf, f_msg_bf).to(tl.float32)
        sig_n1 = tl.sigmoid(nmda1 + b_nmda[None, :])
        u1 = md1 * sig_n1
        mn1 = tl.sqrt(tl.sum(md1 * md1, axis=1, keep_dims=True) + 1e-6)
        un1 = tl.sqrt(tl.sum(u1 * u1, axis=1, keep_dims=True) + 1e-6)
        urms1 = tl.sqrt(tl.sum(u1 * u1, axis=1, keep_dims=True) * INV_D + 1e-6)
        rc1 = tl.sum(tl.dot(Abar1_bf, tl.broadcast_to(mn1.to(tl.bfloat16), (N, DH))).to(tl.float32), axis=1, keep_dims=True) * (1.0 / DH)
        lc1 = tl.sum(tl.dot(I_bf, tl.broadcast_to(un1.to(tl.bfloat16), (N, DH))).to(tl.float32), axis=1, keep_dims=True) * (1.0 / DH)
        s1 = 1.0 + g_route * rc1 + g_lat * lc1
        den1 = urms1 * s1
        uh1 = u1 / den1
        uh1_bf = uh1.to(tl.bfloat16)
        gl1 = tl.dot(h1.to(tl.bfloat16), w_gh).to(tl.float32) + b_g[None, :]
        for hh in range(4):
            eh_t = tl.where((offs_dh[None, :] + hh * DH) == offs_d[:, None], 1.0, 0.0).to(tl.bfloat16)
            gl1 += tl.dot(tl.dot(uh1_bf, eh_t).to(tl.bfloat16), tl.load(WGU_ptr + hh * DH * D + idx_dhd).to(tl.bfloat16)).to(tl.float32)
        g1 = tl.sigmoid(gl1)
        h2 = (1.0 - g1) * h1 + g1 * uh1

        # ---- Backward through F-update ----
        h2_bf = h2.to(tl.bfloat16)
        kf_raw = tl.dot(h2_bf, w_fk).to(tl.float32)
        kf_inv = tl.rsqrt(tl.maximum(tl.sum(kf_raw * kf_raw, axis=1, keep_dims=True), 1e-16))
        kf = kf_raw * kf_inv
        vf = tl.dot(h2_bf, w_fv).to(tl.float32)
        af = tl.sigmoid(tl.sum(h2 * w_fa[None, :], axis=1, keep_dims=True) + b_fa)
        bf = tl.sigmoid(tl.sum(h2 * w_fb[None, :], axis=1, keep_dims=True) + b_fb)

        # Pass 1: recompute Fk = af * (F_prev @ kf) and d_err = dF_cur @ kf
        Fk = tl.zeros((N, DF), dtype=tl.float32)
        d_err = tl.zeros((N, DF), dtype=tl.float32)
        for j in range(DF):
            Fj = tl.load(f_save_base + offs_n[:, None] * (DF * DF) + offs_df[None, :] * DF + j).to(tl.float32)
            dFj = tl.load(df_work_base + offs_n[:, None] * (DF * DF) + offs_df[None, :] * DF + j).to(tl.float32)
            k_col = tl.sum(tl.where(offs_df[None, :] == j, kf, 0.0), axis=1, keep_dims=True)
            Fk += (af * Fj) * k_col
            d_err += dFj * k_col
        diff_vf = vf - Fk
        err = bf * diff_vf
        d_bf = tl.sum(d_err * diff_vf, axis=1, keep_dims=True)
        d_vf = bf * d_err
        d_Fk = -bf * d_err

        # Pass 2: d_kf, d_af, update df_work -> dF_prev (for next reverse blk)
        d_kf = tl.zeros((N, DF), dtype=tl.float32)
        d_af = tl.zeros((N, 1), dtype=tl.float32)
        for j in range(DF):
            Fj = tl.load(f_save_base + offs_n[:, None] * (DF * DF) + offs_df[None, :] * DF + j).to(tl.float32)
            dFj = tl.load(df_work_base + offs_n[:, None] * (DF * DF) + offs_df[None, :] * DF + j).to(tl.float32)
            k_col = tl.sum(tl.where(offs_df[None, :] == j, kf, 0.0), axis=1, keep_dims=True)
            # d_kf[:, j] = sum_i dFj[:, i] * err[:, i] + sum_i (af * Fj[:, i]) * d_Fk[:, i]
            dk_j = tl.sum(dFj * err + (af * Fj) * d_Fk, axis=1, keep_dims=True)
            d_kf += tl.where(offs_df[None, :] == j, dk_j, 0.0)
            dF_dec_j = dFj + d_Fk * k_col
            d_af += tl.sum(dF_dec_j * Fj, axis=1, keep_dims=True)
            tl.store(df_work_base + offs_n[:, None] * (DF * DF) + offs_df[None, :] * DF + j, af * dF_dec_j)

        # Backprop through kf, vf, af, bf -> dh_cur
        d_kf_raw = (d_kf - kf * tl.sum(d_kf * kf, axis=1, keep_dims=True)) * kf_inv
        d_af_pre = d_af * af * (1.0 - af)
        d_bf_pre = d_bf * bf * (1.0 - bf)
        acc_wfk += tl.dot(tl.trans(h2_bf), d_kf_raw.to(tl.bfloat16)).to(tl.float32)
        acc_wfv += tl.dot(tl.trans(h2_bf), d_vf.to(tl.bfloat16)).to(tl.float32)
        acc_wfa += tl.sum(h2 * d_af_pre, axis=0)
        acc_wfb += tl.sum(h2 * d_bf_pre, axis=0)
        acc_bfa += tl.sum(d_af_pre)
        acc_bfb += tl.sum(d_bf_pre)
        dh_cur += (
            tl.dot(d_kf_raw.to(tl.bfloat16), tl.trans(w_fk)).to(tl.float32)
            + tl.dot(d_vf.to(tl.bfloat16), tl.trans(w_fv)).to(tl.float32)
            + d_af_pre * w_fa[None, :]
            + d_bf_pre * w_fb[None, :]
        )

        # ---- Accumulators across both ticks for hn_prev and f_msg ----
        d_hn_prev = tl.zeros((N, D), dtype=tl.float32)
        d_f_msg = tl.zeros((N, D), dtype=tl.float32)

        # ==================== BACKWARD TICK 1 ====================
        dg1 = dh_cur * (uh1 - h1)
        dgl1 = dg1 * g1 * (1.0 - g1)
        d_uh1 = dh_cur * g1
        dh1 = dh_cur * (1.0 - g1)

        dgl1_bf = dgl1.to(tl.bfloat16)
        acc_bg += tl.sum(dgl1, axis=0)
        tl.store(DWGH_ptr + b * D * D + idx_dd, tl.load(DWGH_ptr + b * D * D + idx_dd) + tl.dot(tl.trans(h1.to(tl.bfloat16)), dgl1_bf).to(tl.float32))
        dh1 += tl.dot(dgl1_bf, tl.trans(w_gh)).to(tl.float32)
        for hh in range(4):
            eh = tl.where((offs_dh[:, None] + hh * DH) == offs_d[None, :], 1.0, 0.0).to(tl.bfloat16)
            eh_t = tl.trans(eh)
            uhh = tl.dot(uh1_bf, eh_t).to(tl.bfloat16)
            wguh = tl.load(WGU_ptr + hh * DH * D + idx_dhd).to(tl.bfloat16)
            dwgu = tl.load(DWGU_ptr + (b * 4 + hh) * DH * D + idx_dhd).to(tl.float32)
            tl.store(DWGU_ptr + (b * 4 + hh) * DH * D + idx_dhd, dwgu + tl.dot(tl.trans(uhh), dgl1_bf).to(tl.float32))
            d_uh1 += tl.dot(tl.dot(dgl1_bf, tl.trans(wguh)).to(tl.bfloat16), eh).to(tl.float32)

        # Normalization backward (tick 1)
        d_u1 = d_uh1 / den1
        d_den1 = -tl.sum(d_uh1 * uh1, axis=1, keep_dims=True) / den1
        d_urms1 = d_den1 * s1
        d_s1 = d_den1 * urms1
        d_u1 += u1 * (d_urms1 * INV_D / urms1)
        acc_gr += tl.sum(d_s1 * rc1)
        acc_gl += tl.sum(d_s1 * lc1)
        d_rc1 = d_s1 * g_route
        d_lc1 = d_s1 * g_lat
        d_rc_b = tl.broadcast_to(d_rc1.to(tl.bfloat16), (N, DH))
        d_lc_b = tl.broadcast_to(d_lc1.to(tl.bfloat16), (N, DH))
        d_mn1 = tl.sum(tl.dot(tl.trans(Abar1_bf), d_rc_b).to(tl.float32), axis=1, keep_dims=True) * (1.0 / DH)
        d_un1 = tl.sum(tl.dot(tl.trans(I_bf), d_lc_b).to(tl.float32), axis=1, keep_dims=True) * (1.0 / DH)
        d_Abar1 = tl.dot(d_rc_b, tl.trans(tl.broadcast_to(mn1.to(tl.bfloat16), (N, DH)))).to(tl.float32) * (1.0 / DH)
        tl.store(DI_ptr + b * N * N + idx_nn, tl.load(DI_ptr + b * N * N + idx_nn) + tl.dot(d_lc_b, tl.trans(tl.broadcast_to(un1.to(tl.bfloat16), (N, DH)))).to(tl.float32) * (1.0 / DH))
        d_u1 += u1 * (d_un1 / un1)

        d_md1 = d_u1 * sig_n1 + md1 * (d_mn1 / mn1)
        d_nmda1 = d_u1 * md1 * sig_n1 * (1.0 - sig_n1)
        d_nmda1_bf = d_nmda1.to(tl.bfloat16)
        acc_bnmda += tl.sum(d_nmda1, axis=0)

        d_Abar1 += tl.dot(d_md1.to(tl.bfloat16), tl.trans(f_msg_bf)).to(tl.float32)
        d_f_msg += tl.dot(tl.trans(Abar1_bf), d_md1.to(tl.bfloat16)).to(tl.float32)

        d_hn1 = tl.zeros((N, D), dtype=tl.float32)
        for hh in range(4):
            wkh = tl.load(WK_ptr + hh * D * DH + idx_ddh).to(tl.bfloat16)
            wvdh = tl.load(WVD_ptr + hh * D * DH + idx_ddh).to(tl.bfloat16)
            wvnh = tl.load(WVN_ptr + hh * D * DH + idx_ddh).to(tl.bfloat16)
            wqh = tl.load(WQ_ptr + hh * D * DH + idx_ddh).to(tl.bfloat16)
            wnh = tl.load(WNMDA_ptr + hh * DH * D + idx_dhd).to(tl.bfloat16)
            eh = tl.where((offs_dh[:, None] + hh * DH) == offs_d[None, :], 1.0, 0.0).to(tl.bfloat16)
            eh_t = tl.trans(eh)

            kph = tl.dot(hn_prev, wkh).to(tl.bfloat16)
            vdph = tl.dot(hn_prev, wvdh).to(tl.bfloat16)
            vnph = tl.dot(hn_prev, wvnh).to(tl.bfloat16)
            qh = tl.dot(hn1, wqh).to(tl.bfloat16)
            kch = tl.dot(hn1, wkh).to(tl.bfloat16)
            vdch = tl.dot(hn1, wvdh).to(tl.bfloat16)
            vnch = tl.dot(hn1, wvnh).to(tl.bfloat16)

            skc = tl.dot(qh, tl.trans(kch)).to(tl.float32)
            skp = tl.dot(qh, tl.trans(kph)).to(tl.float32)
            gh = tl.load(GEOM_ptr + hh * N * N + idx_nn).to(tl.float32)
            Ah = _softmax_64((one_m_tau * skc + tau * skp) * INV_SQRT_DH + gh)
            Afh = (Ah * one_m_tau).to(tl.bfloat16)
            Ash = (Ah * tau).to(tl.bfloat16)
            mnh = (tl.dot(Afh, vnch).to(tl.float32) + tl.dot(Ash, vnph).to(tl.float32)).to(tl.bfloat16)

            d_mdh = tl.dot(d_md1.to(tl.bfloat16), eh_t).to(tl.float32)
            d_mnh = tl.dot(d_nmda1_bf, tl.trans(wnh)).to(tl.float32)
            dwnh = tl.load(DWNMDA_ptr + (b * 4 + hh) * DH * D + idx_dhd).to(tl.float32)
            tl.store(DWNMDA_ptr + (b * 4 + hh) * DH * D + idx_dhd, dwnh + tl.dot(tl.trans(mnh), d_nmda1_bf).to(tl.float32))

            d_mdh_bf = d_mdh.to(tl.bfloat16)
            d_mnh_bf = d_mnh.to(tl.bfloat16)
            d_Afh = tl.dot(d_mdh_bf, tl.trans(vdch)).to(tl.float32) + tl.dot(d_mnh_bf, tl.trans(vnch)).to(tl.float32)
            d_Ash = tl.dot(d_mdh_bf, tl.trans(vdph)).to(tl.float32) + tl.dot(d_mnh_bf, tl.trans(vnph)).to(tl.float32)
            d_vdch = tl.dot(tl.trans(Afh), d_mdh_bf).to(tl.float32)
            d_vdph = tl.dot(tl.trans(Ash), d_mdh_bf).to(tl.float32)
            d_vnch = tl.dot(tl.trans(Afh), d_mnh_bf).to(tl.float32)
            d_vnph = tl.dot(tl.trans(Ash), d_mnh_bf).to(tl.float32)

            d_Ah = 0.25 * d_Abar1 + d_Afh * one_m_tau + d_Ash * tau
            dtau_cur = (d_Ash - d_Afh) * Ah
            d_lh = Ah * (d_Ah - tl.sum(Ah * d_Ah, axis=1, keep_dims=True))

            dgh = tl.load(DGEOM_ptr + (b * 4 + hh) * N * N + idx_nn).to(tl.float32)
            tl.store(DGEOM_ptr + (b * 4 + hh) * N * N + idx_nn, dgh + d_lh)
            tl.store(DTAU_ptr + b * N * N + idx_nn, tl.load(DTAU_ptr + b * N * N + idx_nn) + dtau_cur + d_lh * (skp - skc) * INV_SQRT_DH)
            d_skc = (d_lh * one_m_tau * INV_SQRT_DH).to(tl.bfloat16)
            d_skp = (d_lh * tau * INV_SQRT_DH).to(tl.bfloat16)
            d_qh = tl.dot(d_skc, kch).to(tl.float32) + tl.dot(d_skp, kph).to(tl.float32)
            d_kch = tl.dot(tl.trans(d_skc), qh).to(tl.float32)
            d_kph = tl.dot(tl.trans(d_skp), qh).to(tl.float32)

            d_qh_bf = d_qh.to(tl.bfloat16)
            d_kch_bf = d_kch.to(tl.bfloat16)
            d_kph_bf = d_kph.to(tl.bfloat16)
            d_vdch_bf = d_vdch.to(tl.bfloat16)
            d_vdph_bf = d_vdph.to(tl.bfloat16)
            d_vnch_bf = d_vnch.to(tl.bfloat16)
            d_vnph_bf = d_vnph.to(tl.bfloat16)

            tl.store(DWQ_ptr + (b * 4 + hh) * D * DH + idx_ddh, tl.load(DWQ_ptr + (b * 4 + hh) * D * DH + idx_ddh) + tl.dot(tl.trans(hn1), d_qh_bf).to(tl.float32))
            tl.store(DWK_ptr + (b * 4 + hh) * D * DH + idx_ddh, tl.load(DWK_ptr + (b * 4 + hh) * D * DH + idx_ddh) + tl.dot(tl.trans(hn1), d_kch_bf).to(tl.float32) + tl.dot(tl.trans(hn_prev), d_kph_bf).to(tl.float32))
            tl.store(DWVD_ptr + (b * 4 + hh) * D * DH + idx_ddh, tl.load(DWVD_ptr + (b * 4 + hh) * D * DH + idx_ddh) + tl.dot(tl.trans(hn1), d_vdch_bf).to(tl.float32) + tl.dot(tl.trans(hn_prev), d_vdph_bf).to(tl.float32))
            tl.store(DWVN_ptr + (b * 4 + hh) * D * DH + idx_ddh, tl.load(DWVN_ptr + (b * 4 + hh) * D * DH + idx_ddh) + tl.dot(tl.trans(hn1), d_vnch_bf).to(tl.float32) + tl.dot(tl.trans(hn_prev), d_vnph_bf).to(tl.float32))

            d_hn1 += tl.dot(d_qh_bf, tl.trans(wqh)).to(tl.float32) + tl.dot(d_kch_bf, tl.trans(wkh)).to(tl.float32) + tl.dot(d_vdch_bf, tl.trans(wvdh)).to(tl.float32) + tl.dot(d_vnch_bf, tl.trans(wvnh)).to(tl.float32)
            d_hn_prev += tl.dot(d_kph_bf, tl.trans(wkh)).to(tl.float32) + tl.dot(d_vdph_bf, tl.trans(wvdh)).to(tl.float32) + tl.dot(d_vnph_bf, tl.trans(wvnh)).to(tl.float32)

        # RMSNorm backward (tick 1)
        xnorm1 = h1 * rms_1
        acc_cn_w += tl.sum(d_hn1 * xnorm1, axis=0)
        d_xn1 = d_hn1 * cn_w[None, :]
        dh1 += rms_1 * (d_xn1 - xnorm1 * (tl.sum(d_xn1 * xnorm1, axis=1, keep_dims=True) * INV_D))

        # ==================== BACKWARD TICK 0 ====================
        dg0 = dh1 * (uh0 - h0)
        dgl0 = dg0 * g0 * (1.0 - g0)
        d_uh0 = dh1 * g0
        dh0 = dh1 * (1.0 - g0)

        dgl0_bf = dgl0.to(tl.bfloat16)
        acc_bg += tl.sum(dgl0, axis=0)
        tl.store(DWGH_ptr + b * D * D + idx_dd, tl.load(DWGH_ptr + b * D * D + idx_dd) + tl.dot(tl.trans(h0.to(tl.bfloat16)), dgl0_bf).to(tl.float32))
        dh0 += tl.dot(dgl0_bf, tl.trans(w_gh)).to(tl.float32)
        for hh in range(4):
            eh = tl.where((offs_dh[:, None] + hh * DH) == offs_d[None, :], 1.0, 0.0).to(tl.bfloat16)
            eh_t = tl.trans(eh)
            uhh = tl.dot(uh0_bf, eh_t).to(tl.bfloat16)
            wguh = tl.load(WGU_ptr + hh * DH * D + idx_dhd).to(tl.bfloat16)
            dwgu = tl.load(DWGU_ptr + (b * 4 + hh) * DH * D + idx_dhd).to(tl.float32)
            tl.store(DWGU_ptr + (b * 4 + hh) * DH * D + idx_dhd, dwgu + tl.dot(tl.trans(uhh), dgl0_bf).to(tl.float32))
            d_uh0 += tl.dot(tl.dot(dgl0_bf, tl.trans(wguh)).to(tl.bfloat16), eh).to(tl.float32)

        d_u0 = d_uh0 / den0
        d_den0 = -tl.sum(d_uh0 * uh0, axis=1, keep_dims=True) / den0
        d_urms0 = d_den0 * s0
        d_s0 = d_den0 * urms0
        d_u0 += u0 * (d_urms0 * INV_D / urms0)
        acc_gr += tl.sum(d_s0 * rc0)
        acc_gl += tl.sum(d_s0 * lc0)
        d_rc0 = d_s0 * g_route
        d_lc0 = d_s0 * g_lat
        d_rc_b = tl.broadcast_to(d_rc0.to(tl.bfloat16), (N, DH))
        d_lc_b = tl.broadcast_to(d_lc0.to(tl.bfloat16), (N, DH))
        d_mn0 = tl.sum(tl.dot(tl.trans(Abar0_bf), d_rc_b).to(tl.float32), axis=1, keep_dims=True) * (1.0 / DH)
        d_un0 = tl.sum(tl.dot(tl.trans(I_bf), d_lc_b).to(tl.float32), axis=1, keep_dims=True) * (1.0 / DH)
        d_Abar0 = tl.dot(d_rc_b, tl.trans(tl.broadcast_to(mn0.to(tl.bfloat16), (N, DH)))).to(tl.float32) * (1.0 / DH)
        tl.store(DI_ptr + b * N * N + idx_nn, tl.load(DI_ptr + b * N * N + idx_nn) + tl.dot(d_lc_b, tl.trans(tl.broadcast_to(un0.to(tl.bfloat16), (N, DH)))).to(tl.float32) * (1.0 / DH))
        d_u0 += u0 * (d_un0 / un0)

        d_md0 = d_u0 * sig_n0 + md0 * (d_mn0 / mn0)
        d_nmda0 = d_u0 * md0 * sig_n0 * (1.0 - sig_n0)
        d_nmda0_bf = d_nmda0.to(tl.bfloat16)
        acc_bnmda += tl.sum(d_nmda0, axis=0)

        d_Abar0 += tl.dot(d_md0.to(tl.bfloat16), tl.trans(f_msg_bf)).to(tl.float32)
        d_f_msg += tl.dot(tl.trans(Abar0_bf), d_md0.to(tl.bfloat16)).to(tl.float32)

        d_hn0 = tl.zeros((N, D), dtype=tl.float32)
        for hh in range(4):
            wkh = tl.load(WK_ptr + hh * D * DH + idx_ddh).to(tl.bfloat16)
            wvdh = tl.load(WVD_ptr + hh * D * DH + idx_ddh).to(tl.bfloat16)
            wvnh = tl.load(WVN_ptr + hh * D * DH + idx_ddh).to(tl.bfloat16)
            wqh = tl.load(WQ_ptr + hh * D * DH + idx_ddh).to(tl.bfloat16)
            wnh = tl.load(WNMDA_ptr + hh * DH * D + idx_dhd).to(tl.bfloat16)
            eh = tl.where((offs_dh[:, None] + hh * DH) == offs_d[None, :], 1.0, 0.0).to(tl.bfloat16)
            eh_t = tl.trans(eh)

            kph = tl.dot(hn_prev, wkh).to(tl.bfloat16)
            vdph = tl.dot(hn_prev, wvdh).to(tl.bfloat16)
            vnph = tl.dot(hn_prev, wvnh).to(tl.bfloat16)
            qh = tl.dot(hn0, wqh).to(tl.bfloat16)
            kch = tl.dot(hn0, wkh).to(tl.bfloat16)
            vdch = tl.dot(hn0, wvdh).to(tl.bfloat16)
            vnch = tl.dot(hn0, wvnh).to(tl.bfloat16)

            skc = tl.dot(qh, tl.trans(kch)).to(tl.float32)
            skp = tl.dot(qh, tl.trans(kph)).to(tl.float32)
            gh = tl.load(GEOM_ptr + hh * N * N + idx_nn).to(tl.float32)
            Ah = _softmax_64((one_m_tau * skc + tau * skp) * INV_SQRT_DH + gh)
            Afh = (Ah * one_m_tau).to(tl.bfloat16)
            Ash = (Ah * tau).to(tl.bfloat16)
            mnh = (tl.dot(Afh, vnch).to(tl.float32) + tl.dot(Ash, vnph).to(tl.float32)).to(tl.bfloat16)

            d_mdh = tl.dot(d_md0.to(tl.bfloat16), eh_t).to(tl.float32)
            d_mnh = tl.dot(d_nmda0_bf, tl.trans(wnh)).to(tl.float32)
            dwnh = tl.load(DWNMDA_ptr + (b * 4 + hh) * DH * D + idx_dhd).to(tl.float32)
            tl.store(DWNMDA_ptr + (b * 4 + hh) * DH * D + idx_dhd, dwnh + tl.dot(tl.trans(mnh), d_nmda0_bf).to(tl.float32))

            d_mdh_bf = d_mdh.to(tl.bfloat16)
            d_mnh_bf = d_mnh.to(tl.bfloat16)
            d_Afh = tl.dot(d_mdh_bf, tl.trans(vdch)).to(tl.float32) + tl.dot(d_mnh_bf, tl.trans(vnch)).to(tl.float32)
            d_Ash = tl.dot(d_mdh_bf, tl.trans(vdph)).to(tl.float32) + tl.dot(d_mnh_bf, tl.trans(vnph)).to(tl.float32)
            d_vdch = tl.dot(tl.trans(Afh), d_mdh_bf).to(tl.float32)
            d_vdph = tl.dot(tl.trans(Ash), d_mdh_bf).to(tl.float32)
            d_vnch = tl.dot(tl.trans(Afh), d_mnh_bf).to(tl.float32)
            d_vnph = tl.dot(tl.trans(Ash), d_mnh_bf).to(tl.float32)

            d_Ah = 0.25 * d_Abar0 + d_Afh * one_m_tau + d_Ash * tau
            dtau_cur = (d_Ash - d_Afh) * Ah
            d_lh = Ah * (d_Ah - tl.sum(Ah * d_Ah, axis=1, keep_dims=True))

            dgh = tl.load(DGEOM_ptr + (b * 4 + hh) * N * N + idx_nn).to(tl.float32)
            tl.store(DGEOM_ptr + (b * 4 + hh) * N * N + idx_nn, dgh + d_lh)
            tl.store(DTAU_ptr + b * N * N + idx_nn, tl.load(DTAU_ptr + b * N * N + idx_nn) + dtau_cur + d_lh * (skp - skc) * INV_SQRT_DH)
            d_skc = (d_lh * one_m_tau * INV_SQRT_DH).to(tl.bfloat16)
            d_skp = (d_lh * tau * INV_SQRT_DH).to(tl.bfloat16)
            d_qh = tl.dot(d_skc, kch).to(tl.float32) + tl.dot(d_skp, kph).to(tl.float32)
            d_kch = tl.dot(tl.trans(d_skc), qh).to(tl.float32)
            d_kph = tl.dot(tl.trans(d_skp), qh).to(tl.float32)

            d_qh_bf = d_qh.to(tl.bfloat16)
            d_kch_bf = d_kch.to(tl.bfloat16)
            d_kph_bf = d_kph.to(tl.bfloat16)
            d_vdch_bf = d_vdch.to(tl.bfloat16)
            d_vdph_bf = d_vdph.to(tl.bfloat16)
            d_vnch_bf = d_vnch.to(tl.bfloat16)
            d_vnph_bf = d_vnph.to(tl.bfloat16)

            tl.store(DWQ_ptr + (b * 4 + hh) * D * DH + idx_ddh, tl.load(DWQ_ptr + (b * 4 + hh) * D * DH + idx_ddh) + tl.dot(tl.trans(hn0), d_qh_bf).to(tl.float32))
            tl.store(DWK_ptr + (b * 4 + hh) * D * DH + idx_ddh, tl.load(DWK_ptr + (b * 4 + hh) * D * DH + idx_ddh) + tl.dot(tl.trans(hn0), d_kch_bf).to(tl.float32) + tl.dot(tl.trans(hn_prev), d_kph_bf).to(tl.float32))
            tl.store(DWVD_ptr + (b * 4 + hh) * D * DH + idx_ddh, tl.load(DWVD_ptr + (b * 4 + hh) * D * DH + idx_ddh) + tl.dot(tl.trans(hn0), d_vdch_bf).to(tl.float32) + tl.dot(tl.trans(hn_prev), d_vdph_bf).to(tl.float32))
            tl.store(DWVN_ptr + (b * 4 + hh) * D * DH + idx_ddh, tl.load(DWVN_ptr + (b * 4 + hh) * D * DH + idx_ddh) + tl.dot(tl.trans(hn0), d_vnch_bf).to(tl.float32) + tl.dot(tl.trans(hn_prev), d_vnph_bf).to(tl.float32))

            d_hn0 += tl.dot(d_qh_bf, tl.trans(wqh)).to(tl.float32) + tl.dot(d_kch_bf, tl.trans(wkh)).to(tl.float32) + tl.dot(d_vdch_bf, tl.trans(wvdh)).to(tl.float32) + tl.dot(d_vnch_bf, tl.trans(wvnh)).to(tl.float32)
            d_hn_prev += tl.dot(d_kph_bf, tl.trans(wkh)).to(tl.float32) + tl.dot(d_vdph_bf, tl.trans(wvdh)).to(tl.float32) + tl.dot(d_vnph_bf, tl.trans(wvnh)).to(tl.float32)

        # RMSNorm backward (tick 0)
        xnorm0 = h0 * rms_0
        acc_cn_w += tl.sum(d_hn0 * xnorm0, axis=0)
        d_xn0 = d_hn0 * cn_w[None, :]
        dh0 += rms_0 * (d_xn0 - xnorm0 * (tl.sum(d_xn0 * xnorm0, axis=1, keep_dims=True) * INV_D))

        # Store d_inp_blk [16, D]
        tl.store(DINP_ptr + (b * NB + blk) * 16 * D + idx_nd, dh0, mask=is_inp)

        # Backward through f_msg = f_msg_raw @ w_fout, f_msg_raw = F_prev @ qf
        d_f_msg_bf = d_f_msg.to(tl.bfloat16)
        acc_wfout += tl.dot(tl.trans(f_msg_raw.to(tl.bfloat16)), d_f_msg_bf).to(tl.float32)
        d_f_msg_raw = tl.dot(d_f_msg_bf, tl.trans(w_fout)).to(tl.float32)
        d_qf = tl.zeros((N, DF), dtype=tl.float32)
        for j in range(DF):
            Fj = tl.load(f_save_base + offs_n[:, None] * (DF * DF) + offs_df[None, :] * DF + j).to(tl.float32)
            dFj = tl.load(df_work_base + offs_n[:, None] * (DF * DF) + offs_df[None, :] * DF + j).to(tl.float32)
            q_col = tl.sum(tl.where(offs_df[None, :] == j, qf, 0.0), axis=1, keep_dims=True)
            dq_j = tl.sum(d_f_msg_raw * Fj, axis=1, keep_dims=True)
            d_qf += tl.where(offs_df[None, :] == j, dq_j, 0.0)
            tl.store(df_work_base + offs_n[:, None] * (DF * DF) + offs_df[None, :] * DF + j, dFj + d_f_msg_raw * q_col)
        d_qf_raw = (d_qf - qf * tl.sum(d_qf * qf, axis=1, keep_dims=True)) * qf_inv
        acc_wfq += tl.dot(tl.trans(hn_prev), d_qf_raw.to(tl.bfloat16)).to(tl.float32)
        d_hn_prev += tl.dot(d_qf_raw.to(tl.bfloat16), tl.trans(w_fq)).to(tl.float32)

        # RMSNorm backward (hn_prev)
        xnorm_p = h_prev * rms_p
        acc_cn_w += tl.sum(d_hn_prev * xnorm_p, axis=0)
        d_xn_p = d_hn_prev * cn_w[None, :]
        dh_prev = dh0 + rms_p * (d_xn_p - xnorm_p * (tl.sum(d_xn_p * xnorm_p, axis=1, keep_dims=True) * INV_D))

        # Apply reset mask to flowing gradients
        dh_next = tl.where(rst_b, 0.0, dh_prev)
        if rst_b:
            for j in range(DF):
                tl.store(df_work_base + offs_n[:, None] * (DF * DF) + offs_df[None, :] * DF + j, 0.0)

    # Write final input & state grads
    tl.store(DH_IN_ptr + b * N * D + idx_nd, dh_next)
    df_in_base = DF_IN_ptr + b * N * DF * DF
    for ni in range(N):
        tl.store(DF_IN_ptr + b * N * DF * DF + ni * DF * DF + idx_dff, tl.load(df_work_base + ni * DF * DF + idx_dff))

    # Write per-CTA weight/geom grads
    tl.store(DCN_W_ptr + b * D + offs_d, acc_cn_w)
    tl.store(DBNMDA_ptr + b * D + offs_d, acc_bnmda)
    tl.store(DBG_ptr + b * D + offs_d, acc_bg)
    tl.store(DWFA_ptr + b * D + offs_d, acc_wfa)
    tl.store(DWFB_ptr + b * D + offs_d, acc_wfb)
    tl.store(DBFA_ptr + b, acc_bfa)
    tl.store(DBFB_ptr + b, acc_bfb)
    tl.store(DGR_ptr + b, acc_gr)
    tl.store(DGL_ptr + b, acc_gl)
    tl.store(DWFQ_ptr + b * D * DF + idx_ddf, acc_wfq)
    tl.store(DWFOUT_ptr + b * DF * D + idx_dfd, acc_wfout)
    tl.store(DWFK_ptr + b * D * DF + idx_ddf, acc_wfk)
    tl.store(DWFV_ptr + b * D * DF + idx_ddf, acc_wfv)


def pack_weights(cort):
    H, D, DH = cort.n_heads, cort.d_c, cort.d_h
    wq = cort.q_proj.weight.t().contiguous().view(D, H, DH).permute(1, 0, 2).contiguous().bfloat16()
    wk = cort.k_proj.weight.t().contiguous().view(D, H, DH).permute(1, 0, 2).contiguous().bfloat16()
    wvd = cort.v_drive_proj.weight.t().contiguous().view(D, H, DH).permute(1, 0, 2).contiguous().bfloat16()
    wvn = cort.v_nmda_proj.weight.t().contiguous().view(D, H, DH).permute(1, 0, 2).contiguous().bfloat16()
    wnmda = cort.w_nmda.weight.t().contiguous().view(H, DH, D).contiguous().bfloat16()
    bnmda = cort.w_nmda.bias.contiguous().float()
    wgh = cort.gate_proj.weight[:, :D].t().contiguous().bfloat16()
    wgu = cort.gate_proj.weight[:, D:].t().contiguous().view(H, DH, D).contiguous().bfloat16()
    bg = cort.gate_proj.bias.contiguous().float()
    wfq = cort.fq_proj.weight.t().contiguous().bfloat16()
    wfout = cort.f_out_proj.weight.t().contiguous().bfloat16()
    wfk = cort.fk_proj.weight.t().contiguous().bfloat16()
    wfv = cort.fv_proj.weight.t().contiguous().bfloat16()
    wfa = cort.fa_proj.weight.squeeze(0).contiguous().float()
    bfa = cort.fa_proj.bias.contiguous().float()
    wfb = cort.fb_proj.weight.squeeze(0).contiguous().float()
    bfb = cort.fb_proj.bias.contiguous().float()
    return wq, wk, wvd, wvn, wnmda, bnmda, wgh, wgu, bg, wfq, wfout, wfk, wfv, wfa, bfa, wfb, bfb


def main():
    from nicefish_g2_5 import ParallelBlockCortex
    device = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    torch.manual_seed(42)
    cort = ParallelBlockCortex().to(device)
    B, NB, N, D, DF = 64, 32, 64, 64, 16
    inp_blk = torch.randn(B, NB, 16, D, device=device, dtype=torch.float32, requires_grad=True)
    rst_blk = (torch.rand(B, NB, device=device) < 0.03)
    h_prev = (torch.randn(B, N, D, device=device, dtype=torch.float32) * 0.1).requires_grad_(True)
    F_prev = (torch.randn(B, N, DF, DF, device=device, dtype=torch.float32) * 0.05).requires_grad_(True)

    p, d_ij, B_ij, tau_ij, I_ij, _ = cort.precompute_geometry()
    s_pen = F.softplus(cort.s_dist).view(1, cort.n_heads, 1, 1)
    geom_bias = (-s_pen * d_ij.view(1, 1, N, N) + B_ij.view(1, 1, N, N)).detach().requires_grad_(True)
    tau_d = tau_ij.detach().requires_grad_(True)
    I_d = I_ij.detach().requires_grad_(True)
    gr_d = F.softplus(cort.gamma_route).detach().requires_grad_(True)
    gl_d = F.softplus(cort.gamma_lat).detach().requires_grad_(True)

    # Reference fwd + bwd
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o0, h0, f0 = cort._scan_impl(inp_blk, rst_blk, h_prev, F_prev, tau_d, geom_bias, I_d, gr_d, gl_d)
    d_out = torch.randn_like(o0) * 0.1
    d_h = torch.randn_like(h0) * 0.1
    d_f = torch.randn_like(f0) * 0.1
    (o0 * d_out).sum().add((h0 * d_h).sum()).add((f0 * d_f).sum()).backward()

    ref = {
        "inp_blk": inp_blk.grad.clone(),
        "h_prev": h_prev.grad.clone(),
        "F_prev": F_prev.grad.clone(),
        "q_proj": cort.q_proj.weight.grad.clone(),
        "k_proj": cort.k_proj.weight.grad.clone(),
        "v_drive": cort.v_drive_proj.weight.grad.clone(),
        "v_nmda": cort.v_nmda_proj.weight.grad.clone(),
        "w_nmda": cort.w_nmda.weight.grad.clone(),
        "gate_proj": cort.gate_proj.weight.grad.clone(),
        "fk_proj": cort.fk_proj.weight.grad.clone(),
        "fv_proj": cort.fv_proj.weight.grad.clone(),
        "fq_proj": cort.fq_proj.weight.grad.clone(),
        "f_out": cort.f_out_proj.weight.grad.clone(),
        "col_norm": cort.col_norm.weight.grad.clone(),
        "tau": tau_d.grad.clone(),
        "geom": geom_bias.grad.clone(),
        "I_ij": I_d.grad.clone(),
    }

    # Triton fwd + bwd
    weights = pack_weights(cort)
    wq, wk, wvd, wvn, wnmda, bnmda, wgh, wgu, bg, wfq, wfout, wfk, wfv, wfa, bfa, wfb, bfb = weights
    out = torch.empty(B, NB, 16 * D, device=device, dtype=torch.float32)
    h_out = torch.empty_like(h_prev)
    F_out = torch.empty_like(F_prev)
    h_save = torch.empty(B, NB, N, D, device=device, dtype=torch.bfloat16)
    F_save = torch.empty(B, NB, N, DF, DF, device=device, dtype=torch.bfloat16)
    rst_i8 = rst_blk.to(torch.int8).contiguous()

    def run_fwd():
        _cortex_fwd_save_kernel[(B,)](
            inp_blk.detach().contiguous(), rst_i8, h_prev.detach().contiguous(), F_prev.detach().contiguous(),
            tau_d.detach().contiguous(), geom_bias.detach().contiguous(), I_d.detach().contiguous(),
            gr_d.detach().contiguous(), gl_d.detach().contiguous(), cort.col_norm.weight.detach().contiguous(),
            wq, wk, wvd, wvn, wnmda, bnmda, wgh, wgu, bg, wfq, wfout, wfk, wfv, wfa, bfa, wfb, bfb,
            out, h_out, F_out, h_save, F_save,
            NB=NB, N=N, D=D, DH=16, DF=DF, KTICKS=2,
            EPS=1e-5, INV_SQRT_DH=0.25, INV_D=1.0 / D, SAVE_FOR_BWD=True,
            num_warps=8, num_stages=1,
        )

    dinp = torch.empty_like(inp_blk)
    dh_in = torch.empty_like(h_prev)
    dF_in = torch.empty_like(F_prev)
    dF_work = torch.empty_like(F_prev)
    dwq = torch.empty(B, 4, D, 16, device=device, dtype=torch.float32)
    dwk = torch.empty(B, 4, D, 16, device=device, dtype=torch.float32)
    dwvd = torch.empty(B, 4, D, 16, device=device, dtype=torch.float32)
    dwvn = torch.empty(B, 4, D, 16, device=device, dtype=torch.float32)
    dwnmda = torch.empty(B, 4, 16, D, device=device, dtype=torch.float32)
    dbnmda = torch.empty(B, D, device=device, dtype=torch.float32)
    dwgh = torch.empty(B, D, D, device=device, dtype=torch.float32)
    dwgu = torch.empty(B, 4, 16, D, device=device, dtype=torch.float32)
    dbg = torch.empty(B, D, device=device, dtype=torch.float32)
    dwfq = torch.empty(B, D, DF, device=device, dtype=torch.float32)
    dwfout = torch.empty(B, DF, D, device=device, dtype=torch.float32)
    dwfk = torch.empty(B, D, DF, device=device, dtype=torch.float32)
    dwfv = torch.empty(B, D, DF, device=device, dtype=torch.float32)
    dwfa = torch.empty(B, D, device=device, dtype=torch.float32)
    dbfa = torch.empty(B, device=device, dtype=torch.float32)
    dwfb = torch.empty(B, D, device=device, dtype=torch.float32)
    dbfb = torch.empty(B, device=device, dtype=torch.float32)
    dcn_w = torch.empty(B, D, device=device, dtype=torch.float32)
    dtau = torch.empty(B, N, N, device=device, dtype=torch.float32)
    dgeom = torch.empty(B, 4, N, N, device=device, dtype=torch.float32)
    dI = torch.empty(B, N, N, device=device, dtype=torch.float32)
    dgr = torch.empty(B, device=device, dtype=torch.float32)
    dgl = torch.empty(B, device=device, dtype=torch.float32)

    def run_bwd(nw=4):
        _cortex_bwd_kernel[(B,)](
            inp_blk.detach().contiguous(), rst_i8, h_save, F_save,
            tau_d.detach().contiguous(), geom_bias.detach().contiguous(), I_d.detach().contiguous(),
            gr_d.detach().contiguous(), gl_d.detach().contiguous(), cort.col_norm.weight.detach().contiguous(),
            wq, wk, wvd, wvn, wnmda, bnmda, wgh, wgu, bg, wfq, wfout, wfk, wfv, wfa, bfa, wfb, bfb,
            d_out.contiguous(), d_h.contiguous(), d_f.contiguous(),
            dinp, dh_in, dF_in,
            dwq, dwk, dwvd, dwvn, dwnmda, dbnmda, dwgh, dwgu, dbg,
            dwfq, dwfout, dwfk, dwfv, dwfa, dbfa, dwfb, dbfb,
            dcn_w, dtau, dgeom, dI, dgr, dgl, dF_work,
            NB=NB, N=N, D=D, DH=16, DF=DF,
            EPS=1e-5, INV_SQRT_DH=0.25, INV_D=1.0 / D,
            num_warps=nw, num_stages=1,
        )

    run_fwd()
    used_nw = None
    for _nw in (4, 2):
        try:
            run_bwd(nw=_nw)
            torch.cuda.synchronize()
            used_nw = _nw
            print(f"  BWD compiled OK with num_warps={_nw}", flush=True)
            break
        except Exception as e:
            print(f"  BWD nw={_nw} failed: {e}", flush=True)
    if used_nw is None:
        raise RuntimeError("No num_warps fit in SMEM")
    torch.cuda.synchronize()

    # Parity check
    def chk(name, a, b):
        c = F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()
        md = (a.float() - b.float()).abs().max().item()
        print(f"  PARITY {name:<12s}: cos={c:.6f}  max_d={md:.2e}", flush=True)

    chk("FWD out", o0, out)
    chk("inp_blk", ref["inp_blk"], dinp)
    chk("h_prev", ref["h_prev"], dh_in)
    chk("F_prev", ref["F_prev"], dF_in)
    chk("q_proj", ref["q_proj"], dwq.sum(0).permute(1, 0, 2).reshape(D, D).t())
    chk("k_proj", ref["k_proj"], dwk.sum(0).permute(1, 0, 2).reshape(D, D).t())
    chk("v_drive", ref["v_drive"], dwvd.sum(0).permute(1, 0, 2).reshape(D, D).t())
    chk("v_nmda", ref["v_nmda"], dwvn.sum(0).permute(1, 0, 2).reshape(D, D).t())
    chk("w_nmda", ref["w_nmda"], dwnmda.sum(0).reshape(D, D).t())
    chk("gate_proj", ref["gate_proj"], torch.cat([dwgh.sum(0).t(), dwgu.sum(0).reshape(D, D).t()], dim=1))
    chk("fk_proj", ref["fk_proj"], dwfk.sum(0).t())
    chk("fv_proj", ref["fv_proj"], dwfv.sum(0).t())
    chk("fq_proj", ref["fq_proj"], dwfq.sum(0).t())
    chk("f_out", ref["f_out"], dwfout.sum(0).t())
    chk("col_norm", ref["col_norm"], dcn_w.sum(0))
    chk("tau", ref["tau"], dtau.sum(0))
    chk("geom", ref["geom"], dgeom.sum(0).unsqueeze(0))
    chk("I_ij", ref["I_ij"], dI.sum(0))

    # Timings
    for _ in range(3):
        run_fwd(); run_bwd(nw=used_nw)
    torch.cuda.synchronize()
    s0, s1, s2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    tf, tb = 0.0, 0.0
    for _ in range(15):
        s0.record(); run_fwd(); s1.record(); run_bwd(nw=used_nw); s2.record()
        torch.cuda.synchronize()
        tf += s0.elapsed_time(s1); tb += s1.elapsed_time(s2)
    tf /= 15.0; tb /= 15.0
    print(f"\n  TIMING (nw={used_nw}): fwd={tf:5.2f} ms | bwd={tb:5.2f} ms | 4-chunk={(tf+tb)*4:6.2f} ms/step", flush=True)
    print("FAST_CORTEX_AUTOGRAD_OK", flush=True)


if __name__ == "__main__":
    main()
