#!/usr/bin/env python3
"""exp_speed/fast_cam.py — Zero-History Recomputation CAM Writer + Native BF16 CAM Reader.

Breakthroughs vs scripts/cam_write_arm1.py & models/triton_cam_read_g30.py:
1. ZERO `K_hist` / `V_hist` (drops 6.44 GB/step HBM + ~6.44 GB VRAM at B=64, 4x256, M=256!).
   In backward, replays the 4 micro-steps of each block from `K_snaps[blk]` / `V_snaps[blk]`
   (already saved!) into a tiny per-CTA scratch buffer (`K_tmp`/`V_tmp` of shape [B, 4, M, D],
   only 16x smaller than [B, S_W, M, D] and L2-resident on L40S!).
2. Stores `K_snaps` / `V_snaps` optionally in BF16 (2x smaller snapshot HBM: 1.61 GB -> 0.80 GB/step).
3. `triton_cam_read_fast`: native BF16 `q, k, v` + Tensor Core `tl.dot(q, tl.trans(k))`
   (drops `.float().contiguous()` copy of `K_snaps` = -2.15 GB/step and `input_precision="ieee"`).

Strictly isolated under exp_speed/; does NOT touch models/*.py or scripts/cam_write_arm1.py.
"""
import torch
import triton
import triton.language as tl

INV_TAU = tl.constexpr(1.0 / 0.07)
COS_SINK = tl.constexpr(0.30)


@triton.jit
def _cam_write_fast_fwd_kernel(
    Keys_ptr, Vals_ptr, Gates_ptr, Valid_ptr, Keep_ptr,
    K_init_ptr, V_init_ptr, Used_init_ptr, Prio_init_ptr,
    MCap_ptr,
    K_snaps_ptr, V_snaps_ptr, Used_snaps_ptr,
    K_fin_ptr, V_fin_ptr, Used_fin_ptr, Prio_fin_ptr,
    Alpha_hist_ptr, WHit_hist_ptr,
    Occ_hist_ptr, Scalar_hist_ptr,
    K_work_ptr, V_work_ptr,
    B, N_BLKS: tl.constexpr, M: tl.constexpr, THETA_HIT: tl.constexpr,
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
        # Save pre-block snapshot ONLY (no K_hist / V_hist!)
        ks_base = K_snaps_ptr + (b * N_BLKS + blk) * (M * 128)
        vs_base = V_snaps_ptr + (b * N_BLKS + blk) * (M * 256)
        for h in tl.static_range(4):
            ktmp = tl.load(kw_base + slots[:, None] * 128 + h * 32 + d32[None, :])
            tl.store(ks_base + slots[:, None] * 128 + h * 32 + d32[None, :], ktmp)
            vtmp = tl.load(vw_base + slots[:, None] * 256 + h * 64 + d64[None, :])
            tl.store(vs_base + slots[:, None] * 256 + h * 64 + d64[None, :], vtmp)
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

        prio *= 0.999
        for j in tl.static_range(4):
            ii = blk * 4 + j
            step_idx = b * S_W + ii
            live = tl.load(Valid_ptr + step_idx).to(tl.float32)
            pt = tl.load(Gates_ptr + step_idx).to(tl.float32)

            occ_cap = (used >= 0.5) & cap_mask
            has_occ = (tl.sum(occ_cap.to(tl.int32), axis=0) > 0).to(tl.float32)
            tl.store(Occ_hist_ptr + step_idx * M + slots, occ_cap.to(tl.int8))

            sim = tl.zeros((M,), dtype=tl.float32)
            for h in tl.static_range(4):
                K_h = tl.load(kw_base + slots[:, None] * 128 + h * 32 + d32[None, :]).to(tl.float32)
                kt_h = tl.load(Keys_ptr + step_idx * 128 + h * 32 + d32).to(tl.float32)
                kt_n = kt_h / tl.sqrt(tl.sum(kt_h * kt_h, axis=0) + 1e-8)
                K_n = K_h / tl.sqrt(tl.sum(K_h * K_h, axis=1) + 1e-8)[:, None]
                sim += 0.25 * tl.sum(K_n * kt_n[None, :], axis=1)

            sim_occ = tl.where(occ_cap, sim, -1e4)
            s_star = tl.max(sim_occ, axis=0)
            m_star = tl.argmax(sim_occ, axis=0)
            phi_hit = tl.sigmoid(16.0 * (s_star - THETA_HIT)) * has_occ
            e_hit = tl.exp((sim_occ - s_star) * 50.0)
            w_hit = (e_hit / tl.sum(e_hit, axis=0)) * has_occ

            prio_occ = tl.where(cap_mask, prio, 1e4)
            m_min = tl.argmin(prio_occ, axis=0)
            p_min = tl.min(prio_occ, axis=0)
            is_occupied_min = (p_min > 0.0).to(tl.float32)
            sig_evict = tl.sigmoid(20.0 * (pt - p_min - 0.05))
            sig_pt = tl.where(p_min > 0.0, sig_evict, 1.0)
            phi_admit = (1.0 - phi_hit) * sig_pt

            w_admit = (slots == m_min).to(tl.float32)
            raw_w = phi_hit * w_hit + phi_admit * w_admit
            w_write = tl.minimum(raw_w, 1.0) * live

            tl.store(Alpha_hist_ptr + step_idx * M + slots, w_write)
            tl.store(WHit_hist_ptr + step_idx * M + slots, w_hit)
            sc_base = Scalar_hist_ptr + step_idx * 8
            tl.store(sc_base + 0, phi_hit)
            tl.store(sc_base + 1, sig_pt)
            tl.store(sc_base + 2, is_occupied_min)
            tl.store(sc_base + 3, m_min.to(tl.float32))
            tl.store(sc_base + 4, m_star.to(tl.float32))
            tl.store(sc_base + 5, has_occ)
            tl.store(sc_base + 6, live)
            tl.store(sc_base + 7, 0.0)

            for h in tl.static_range(4):
                K_h = tl.load(kw_base + slots[:, None] * 128 + h * 32 + d32[None, :]).to(tl.float32)
                kt_h = tl.load(Keys_ptr + step_idx * 128 + h * 32 + d32).to(tl.float32)
                K_new = (1.0 - w_write[:, None]) * K_h + w_write[:, None] * kt_h[None, :]
                tl.store(kw_base + slots[:, None] * 128 + h * 32 + d32[None, :], K_new)

                V_h = tl.load(vw_base + slots[:, None] * 256 + h * 64 + d64[None, :]).to(tl.float32)
                vt_h = tl.load(Vals_ptr + step_idx * 256 + h * 64 + d64).to(tl.float32)
                V_new = (1.0 - w_write[:, None]) * V_h + w_write[:, None] * vt_h[None, :]
                tl.store(vw_base + slots[:, None] * 256 + h * 64 + d64[None, :], V_new)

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


@triton.jit
def _cam_write_fast_bwd_kernel(
    Keys_ptr, Vals_ptr, Keep_ptr,
    K_snaps_ptr, V_snaps_ptr,
    Alpha_hist_ptr, WHit_hist_ptr,
    Occ_hist_ptr, Scalar_hist_ptr,
    DK_snaps_ptr, DV_snaps_ptr,
    DKeys_ptr, DVals_ptr, DGates_ptr,
    DK_work_ptr, DV_work_ptr,
    K_blk_ptr, V_blk_ptr,  # L2-resident 4-step scratch: [B, 4, M, D] (16x smaller than K_hist!)
    B, N_BLKS: tl.constexpr, M: tl.constexpr, SEED: tl.constexpr,
):
    b = tl.program_id(0)
    if b >= B:
        return

    slots = tl.arange(0, M)
    d32 = tl.arange(0, 32)
    d64 = tl.arange(0, 64)
    S_W = N_BLKS * 4

    dkw_base = DK_work_ptr + b * (M * 128)
    dvw_base = DV_work_ptr + b * (M * 256)
    kb_base = K_blk_ptr + b * (4 * M * 128)
    vb_base = V_blk_ptr + b * (4 * M * 256)
    z32 = tl.zeros((M, 32), dtype=tl.float32)
    z64 = tl.zeros((M, 64), dtype=tl.float32)

    if not SEED:
        for h in tl.static_range(4):
            tl.store(dkw_base + slots[:, None] * 128 + h * 32 + d32[None, :], z32)
            tl.store(dvw_base + slots[:, None] * 256 + h * 64 + d64[None, :], z64)

    for rev_blk in range(N_BLKS):
        blk = N_BLKS - 1 - rev_blk
        retain = tl.load(Keep_ptr + b * N_BLKS + blk) != 0

        # 1. Recompute the 4 micro-steps of this block from K_snaps[blk]/V_snaps[blk] into L2-resident scratch
        ks_base = K_snaps_ptr + (b * N_BLKS + blk) * (M * 128)
        vs_base = V_snaps_ptr + (b * N_BLKS + blk) * (M * 256)
        for h in tl.static_range(4):
            kcur = tl.load(ks_base + slots[:, None] * 128 + h * 32 + d32[None, :]).to(tl.float32) if retain else z32
            vcur = tl.load(vs_base + slots[:, None] * 256 + h * 64 + d64[None, :]).to(tl.float32) if retain else z64
            for j in tl.static_range(4):
                step_idx = b * S_W + blk * 4 + j
                tl.store(kb_base + j * (M * 128) + slots[:, None] * 128 + h * 32 + d32[None, :], kcur)
                tl.store(vb_base + j * (M * 256) + slots[:, None] * 256 + h * 64 + d64[None, :], vcur)
                if j < 3:
                    wj = tl.load(Alpha_hist_ptr + step_idx * M + slots).to(tl.float32)
                    kt_h = tl.load(Keys_ptr + step_idx * 128 + h * 32 + d32).to(tl.float32)
                    vt_h = tl.load(Vals_ptr + step_idx * 256 + h * 64 + d64).to(tl.float32)
                    kcur = (1.0 - wj[:, None]) * kcur + wj[:, None] * kt_h[None, :]
                    vcur = (1.0 - wj[:, None]) * vcur + wj[:, None] * vt_h[None, :]

        # 2. Reverse through j = 3..0 reading L2-resident K_blk/V_blk
        for rev_j in tl.static_range(4):
            j = 3 - rev_j
            ii = blk * 4 + j
            step_idx = b * S_W + ii

            sc_base = Scalar_hist_ptr + step_idx * 8
            phi_hit = tl.load(sc_base + 0)
            sig_pt = tl.load(sc_base + 1)
            is_occ_min = tl.load(sc_base + 2)
            m_min = tl.load(sc_base + 3).to(tl.int32)
            m_star = tl.load(sc_base + 4).to(tl.int32)
            has_occ = tl.load(sc_base + 5)
            live = tl.load(sc_base + 6)

            w_write = tl.load(Alpha_hist_ptr + step_idx * M + slots).to(tl.float32)
            w_hit = tl.load(WHit_hist_ptr + step_idx * M + slots).to(tl.float32)
            occ_cap = tl.load(Occ_hist_ptr + step_idx * M + slots) != 0

            w_admit = (slots == m_min).to(tl.float32)
            phi_admit = (1.0 - phi_hit) * sig_pt
            raw_w = phi_hit * w_hit + phi_admit * w_admit
            cmask = (raw_w <= 1.0).to(tl.float32) * live

            kh_base = kb_base + j * (M * 128)
            vh_base = vb_base + j * (M * 256)

            d_w = tl.zeros((M,), dtype=tl.float32)
            for h in tl.static_range(4):
                kt_h = tl.load(Keys_ptr + step_idx * 128 + h * 32 + d32).to(tl.float32)
                K_pre = tl.load(kh_base + slots[:, None] * 128 + h * 32 + d32[None, :]).to(tl.float32)
                dK_h = tl.load(dkw_base + slots[:, None] * 128 + h * 32 + d32[None, :]).to(tl.float32)
                d_w += tl.sum(dK_h * (kt_h[None, :] - K_pre), axis=1)

                vt_h = tl.load(Vals_ptr + step_idx * 256 + h * 64 + d64).to(tl.float32)
                V_pre = tl.load(vh_base + slots[:, None] * 256 + h * 64 + d64[None, :]).to(tl.float32)
                dV_h = tl.load(dvw_base + slots[:, None] * 256 + h * 64 + d64[None, :]).to(tl.float32)
                d_w += tl.sum(dV_h * (vt_h[None, :] - V_pre), axis=1)

            d_raw_w = d_w * cmask
            d_phi_admit = tl.sum(d_raw_w * w_admit, axis=0)
            d_hit_sum = tl.sum(d_raw_w * w_hit, axis=0)
            d_phi_hit = d_hit_sum - d_phi_admit * sig_pt
            d_w_hit = phi_hit * d_raw_w

            d_sig_pt = d_phi_admit * (1.0 - phi_hit) * is_occ_min
            d_pt = d_sig_pt * sig_pt * (1.0 - sig_pt) * 20.0
            tl.store(DGates_ptr + step_idx, d_pt)

            dot_wh = tl.sum(w_hit * d_w_hit, axis=0)
            d_sim_occ = 50.0 * w_hit * (d_w_hit - dot_wh)
            d_s_star = d_phi_hit * phi_hit * (1.0 - phi_hit) * 16.0 * has_occ
            d_sim_occ += tl.where(slots == m_star, d_s_star, 0.0)
            d_sim = tl.where(occ_cap, d_sim_occ, 0.0)

            for h in tl.static_range(4):
                kt_h = tl.load(Keys_ptr + step_idx * 128 + h * 32 + d32).to(tl.float32)
                K_pre = tl.load(kh_base + slots[:, None] * 128 + h * 32 + d32[None, :]).to(tl.float32)
                dK_h = tl.load(dkw_base + slots[:, None] * 128 + h * 32 + d32[None, :]).to(tl.float32)

                d_kt_h = tl.sum(w_write[:, None] * dK_h, axis=0)
                dK_next = (1.0 - w_write[:, None]) * dK_h

                kt_inv = 1.0 / tl.sqrt(tl.sum(kt_h * kt_h, axis=0) + 1e-8)
                kt_n = kt_h * kt_inv
                K_inv = 1.0 / tl.sqrt(tl.sum(K_pre * K_pre, axis=1) + 1e-8)
                K_n = K_pre * K_inv[:, None]
                s_h = tl.sum(K_n * kt_n[None, :], axis=1)
                g_s = 0.25 * d_sim

                d_kt_n = tl.sum(g_s[:, None] * K_n, axis=0)
                d_kt_h += kt_inv * (d_kt_n - kt_n * tl.sum(d_kt_n * kt_n, axis=0))
                dK_next += K_inv[:, None] * (g_s[:, None] * kt_n[None, :] - K_n * (g_s * s_h)[:, None])
                tl.store(DKeys_ptr + step_idx * 128 + h * 32 + d32, d_kt_h)
                tl.store(dkw_base + slots[:, None] * 128 + h * 32 + d32[None, :], dK_next)

                dV_h = tl.load(dvw_base + slots[:, None] * 256 + h * 64 + d64[None, :]).to(tl.float32)
                d_vt_h = tl.sum(w_write[:, None] * dV_h, axis=0)
                tl.store(DVals_ptr + step_idx * 256 + h * 64 + d64, d_vt_h)
                tl.store(dvw_base + slots[:, None] * 256 + h * 64 + d64[None, :], (1.0 - w_write[:, None]) * dV_h)

        dks_base = DK_snaps_ptr + (b * N_BLKS + blk) * (M * 128)
        dvs_base = DV_snaps_ptr + (b * N_BLKS + blk) * (M * 256)
        for h in tl.static_range(4):
            dK_cur = tl.load(dkw_base + slots[:, None] * 128 + h * 32 + d32[None, :]).to(tl.float32)
            dV_cur = tl.load(dvw_base + slots[:, None] * 256 + h * 64 + d64[None, :]).to(tl.float32)
            if not retain:
                dK_cur = z32
                dV_cur = z64
            dK_cur += tl.load(dks_base + slots[:, None] * 128 + h * 32 + d32[None, :]).to(tl.float32)
            dV_cur += tl.load(dvs_base + slots[:, None] * 256 + h * 64 + d64[None, :]).to(tl.float32)
            tl.store(dkw_base + slots[:, None] * 128 + h * 32 + d32[None, :], dK_cur)
            tl.store(dvw_base + slots[:, None] * 256 + h * 64 + d64[None, :], dV_cur)


class _TritonCAMWriteFast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, keys, vals, gates, valid, keep, K_init, V_init, used_init, prio_init, m_cap, theta_hit):
        B, S_W, _ = keys.shape
        N_BLKS = S_W // 4
        M = K_init.size(1)
        dev, dt = keys.device, K_init.dtype

        keys_c = keys.contiguous()
        vals_c = vals.contiguous()
        gates_c = gates.contiguous()
        valid_c = valid.to(torch.int8).contiguous()
        keep_c = keep.to(torch.int8).contiguous()

        K_snaps = torch.empty((B, N_BLKS, M, 128), device=dev, dtype=dt)
        V_snaps = torch.empty((B, N_BLKS, M, 256), device=dev, dtype=dt)
        used_snaps = torch.empty((B, N_BLKS, M), device=dev, dtype=torch.float32)
        K_fin = torch.empty((B, M, 128), device=dev, dtype=dt)
        V_fin = torch.empty((B, M, 256), device=dev, dtype=dt)
        used_fin = torch.empty((B, M), device=dev, dtype=torch.float32)
        prio_fin = torch.empty((B, M), device=dev, dtype=torch.float32)

        # NO K_hist / V_hist! (Saves 6.44 GB/step at B=64, 4x256, M=256!)
        Alpha_hist = torch.empty((B, S_W, M), device=dev, dtype=torch.float32)
        WHit_hist = torch.empty((B, S_W, M), device=dev, dtype=torch.float32)
        Occ_hist = torch.empty((B, S_W, M), device=dev, dtype=torch.int8)
        Scalar_hist = torch.empty((B, S_W, 8), device=dev, dtype=torch.float32)
        K_work = torch.empty((B, M, 128), device=dev, dtype=torch.float32)
        V_work = torch.empty((B, M, 256), device=dev, dtype=torch.float32)

        _cam_write_fast_fwd_kernel[(B,)](
            keys_c, vals_c, gates_c, valid_c, keep_c,
            K_init.contiguous(), V_init.contiguous(), used_init.contiguous(), prio_init.contiguous(),
            m_cap,
            K_snaps, V_snaps, used_snaps,
            K_fin, V_fin, used_fin, prio_fin,
            Alpha_hist, WHit_hist, Occ_hist, Scalar_hist,
            K_work, V_work,
            B, N_BLKS=N_BLKS, M=M, THETA_HIT=float(theta_hit),
            num_warps=8 if M >= 256 else 4,
        )
        ctx.save_for_backward(keys_c, vals_c, keep_c, K_snaps, V_snaps, Alpha_hist, WHit_hist, Occ_hist, Scalar_hist)
        ctx.meta = (B, N_BLKS, M, keys.dtype, vals.dtype, gates.dtype)
        return K_snaps, V_snaps, used_snaps, K_fin, V_fin, used_fin, prio_fin

    @staticmethod
    def backward(ctx, dK_snaps, dV_snaps, d_used_snaps, dK_fin, dV_fin, d_used_fin, d_prio_fin):
        keys_c, vals_c, keep_c, K_snaps, V_snaps, Alpha_hist, WHit_hist, Occ_hist, Scalar_hist = ctx.saved_tensors
        B, N_BLKS, M, k_dt, v_dt, g_dt = ctx.meta
        dev = keys_c.device

        dKeys = torch.empty_like(keys_c, dtype=torch.float32)
        dVals = torch.empty_like(vals_c, dtype=torch.float32)
        dGates = torch.empty((B, N_BLKS * 4), device=dev, dtype=torch.float32)
        dK_work = torch.zeros((B, M, 128), device=dev, dtype=torch.float32)
        dV_work = torch.zeros((B, M, 256), device=dev, dtype=torch.float32)
        K_blk = torch.empty((B, 4, M, 128), device=dev, dtype=torch.float32)
        V_blk = torch.empty((B, 4, M, 256), device=dev, dtype=torch.float32)

        seed = dK_fin is not None or dV_fin is not None
        if dK_fin is not None:
            dK_work += dK_fin.float()
        if dV_fin is not None:
            dV_work += dV_fin.float()

        _cam_write_fast_bwd_kernel[(B,)](
            keys_c, vals_c, keep_c, K_snaps, V_snaps,
            Alpha_hist, WHit_hist, Occ_hist, Scalar_hist,
            dK_snaps.contiguous(), dV_snaps.contiguous(),
            dKeys, dVals, dGates, dK_work, dV_work,
            K_blk, V_blk,
            B, N_BLKS=N_BLKS, M=M, SEED=seed,
            num_warps=8 if M >= 256 else 4,
        )
        return (dKeys.to(k_dt), dVals.to(v_dt), dGates.to(g_dt), None, None,
                dK_work.to(k_dt), dV_work.to(v_dt), None, None, None, None)


def triton_cam_write_fast(keys, vals, gates, valid, keep, K_init, V_init, used_init, prio_init, m_cap, theta_hit):
    return _TritonCAMWriteFast.apply(keys, vals, gates, valid, keep, K_init, V_init, used_init, prio_init, m_cap, theta_hit)


# ---------------- Native BF16 Tensor-Core CAM Reader ----------------
@triton.jit
def _cam_read_fast_fwd_kernel(Q, K, V, Used, Vis, Out, Indices, Prob,
                              H: tl.constexpr, M: tl.constexpr, S: tl.constexpr,
                              DK: tl.constexpr, DV: tl.constexpr, PM: tl.constexpr):
    pid = tl.program_id(0)
    bn, h = pid // H, pid % H
    s = tl.arange(0, S)
    m = tl.arange(0, PM)
    d = tl.arange(0, DK)
    v = tl.arange(0, DV)

    rows = (bn * S + s) * H + h
    # Keep q, k in native dtype (BF16) -> SM 8.9 Tensor Cores! (No IEEE FP32 fallback.)
    q = tl.load(Q + rows[:, None] * DK + d[None, :])
    k = tl.load(K + ((bn * M + m) * H + h)[:, None] * DK + d[None, :], m[:, None] < M, 0.)
    used = tl.load(Used + bn * M + m, m < M, 0.)
    scores = tl.dot(q, tl.trans(k))  # BF16 TC -> FP32 accum
    scores = tl.where(used[None, :] >= 0.5, scores, -float("inf"))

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
        scores = tl.where(m[None, :] == col[:, None], -float("inf"), scores)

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


@triton.jit
def _cam_read_fast_bwd_kernel(Q, K, V, Vis, Indices, Prob, DO, DQ, DK_out, DV_out,
                              H: tl.constexpr, M: tl.constexpr, S: tl.constexpr,
                              DK: tl.constexpr, DV: tl.constexpr):
    pid = tl.program_id(0)
    bn, h = pid // H, pid % H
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
    ds = p * (dp - tl.sum(p * dp, axis=1)[:, None]) * INV_TAU
    keys = tl.load(K + kk, active, 0.).to(tl.float32)
    dq = tl.sum(ds[:, :, None] * keys, axis=1)
    tl.store(DQ + rows[:, None] * DK + d[None, :], dq)
    q = tl.load(Q + rows[:, None] * DK + d[None, :]).to(tl.float32)
    tl.atomic_add(DK_out + kk, ds[:, :, None] * q[:, None, :], active, sem="relaxed")
    tl.atomic_add(DV_out + kv, p[:, :, None] * do[:, None, :], active, sem="relaxed")


class _TritonCAMReadFast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qh, Kh, Vh, used, vis):
        B, NB, S, H, DK = qh.shape
        M, DV = Kh.size(2), Vh.size(4)
        # Keep q, k, v in BF16 (no 2.15 GB FP32 copy!)
        q = qh.to(torch.bfloat16).contiguous()
        k = Kh.to(torch.bfloat16).contiguous()
        v = Vh.to(torch.bfloat16).contiguous()
        vis = vis.reshape(B, NB, S).float().contiguous()
        out = v.new_empty((B, NB, S, H, DV))
        idx = torch.empty((B * NB * H, S, 4), device=q.device, dtype=torch.int32)
        p = torch.empty(idx.shape, device=q.device, dtype=torch.float32)
        _cam_read_fast_fwd_kernel[(B * NB * H,)](
            q, k, v, used.float().contiguous(), vis, out, idx, p,
            H, M, S, DK, DV, max(16, triton.next_power_of_2(M)),
        )
        ctx.save_for_backward(q, k, v, vis, idx, p)
        ctx.input_types = (qh.dtype, Kh.dtype, Vh.dtype)
        return out

    @staticmethod
    def backward(ctx, d_out):
        q, k, v, vis, idx, p = ctx.saved_tensors
        B, NB, S, H, DK = q.shape
        dq = torch.empty((B, NB, S, H, DK), device=q.device, dtype=torch.float32)
        dk = torch.zeros(k.shape, device=q.device, dtype=torch.float32)
        dv = torch.zeros(v.shape, device=q.device, dtype=torch.float32)
        _cam_read_fast_bwd_kernel[(B * NB * H,)](
            q, k, v, vis, idx, p, d_out.contiguous(), dq, dk, dv,
            H, k.size(2), S, DK, v.size(4),
        )
        dt_q, dt_k, dt_v = ctx.input_types
        return dq.to(dt_q), dk.to(dt_k), dv.to(dt_v), None, None


def triton_cam_read_fast(qh, Kh, Vh, used, vis):
    return _TritonCAMReadFast.apply(qh, Kh, Vh, used, vis)
