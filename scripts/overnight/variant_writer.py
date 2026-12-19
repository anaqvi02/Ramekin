"""G3.0 Persistent Triton CAM Writer: clean hit-overwrite / free-admit, zero novelty bloat (Exact Fwd + Bwd)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _cam_write_g30_fwd_kernel(
    Keys_ptr, Vals_ptr, Gates_ptr, Valid_ptr, Keep_ptr,
    K_init_ptr, V_init_ptr, Used_init_ptr, Prio_init_ptr,
    MCap_ptr,
    K_snaps_ptr, V_snaps_ptr, Used_snaps_ptr,
    K_fin_ptr, V_fin_ptr, Used_fin_ptr, Prio_fin_ptr,
    K_hist_ptr, V_hist_ptr, Alpha_hist_ptr, WHit_hist_ptr,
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
        # 1. Save pre-block snapshot
        ks_base = K_snaps_ptr + (b * N_BLKS + blk) * (M * 128)
        vs_base = V_snaps_ptr + (b * N_BLKS + blk) * (M * 256)
        for h in tl.static_range(4):
            ktmp = tl.load(kw_base + slots[:, None] * 128 + h * 32 + d32[None, :])
            tl.store(ks_base + slots[:, None] * 128 + h * 32 + d32[None, :], ktmp)
            vtmp = tl.load(vw_base + slots[:, None] * 256 + h * 64 + d64[None, :])
            tl.store(vs_base + slots[:, None] * 256 + h * 64 + d64[None, :], vtmp)
        tl.store(Used_snaps_ptr + (b * N_BLKS + blk) * M + slots, used)

        # 2. Reset on segment boundary if keep == 0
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

            # Full 4-head cosine similarity for hit detection (no extra v_pre softmax!)
            sim = tl.zeros((M,), dtype=tl.float32)
            kh_base = K_hist_ptr + step_idx * (M * 128)
            vh_base = V_hist_ptr + step_idx * (M * 256)
            for h in tl.static_range(4):
                K_h = tl.load(kw_base + slots[:, None] * 128 + h * 32 + d32[None, :]).to(tl.float32)
                tl.store(kh_base + slots[:, None] * 128 + h * 32 + d32[None, :], K_h, eviction_policy="evict_first")
                kt_h = tl.load(Keys_ptr + step_idx * 128 + h * 32 + d32).to(tl.float32)
                kt_n = kt_h / tl.sqrt(tl.sum(kt_h * kt_h, axis=0) + 1e-8)
                K_n = K_h / tl.sqrt(tl.sum(K_h * K_h, axis=1) + 1e-8)[:, None]
                sim += 0.25 * tl.sum(K_n * kt_n[None, :], axis=1)

                V_h = tl.load(vw_base + slots[:, None] * 256 + h * 64 + d64[None, :]).to(tl.float32)
                tl.store(vh_base + slots[:, None] * 256 + h * 64 + d64[None, :], V_h, eviction_policy="evict_first")

            sim_occ = tl.where(occ_cap, sim, -1e4)
            s_star = tl.max(sim_occ, axis=0)
            m_star = tl.argmax(sim_occ, axis=0)
            phi_hit = tl.sigmoid(16.0 * (s_star - THETA_HIT)) * has_occ
            e_hit = tl.exp((sim_occ - s_star) * 50.0)
            w_hit = (e_hit / tl.sum(e_hit, axis=0)) * has_occ

            prio_occ = tl.where(cap_mask, prio, 1e4)
            m_min = tl.argmin(prio_occ, axis=0)
            p_min = tl.min(prio_occ, axis=0)
            # Empty slot (p_min == 0): full-strength admission (sig_pt = 1.0), zero norm attenuation.
            is_occupied_min = (p_min > 0.0).to(tl.float32)
            sig_evict = tl.sigmoid(20.0 * (pt - p_min - 0.05))
            sig_pt = tl.where(p_min > 0.0, sig_evict, 1.0)
            phi_admit = (1.0 - phi_hit) * sig_pt

            w_admit = (slots == m_min).to(tl.float32)
            # Clean in-place overwrite on hit (1.0 * w_hit) and full-strength admit on miss.
            raw_w = phi_hit * w_hit + phi_admit * w_admit
            # Hard last-write-wins branch: constant interpolation, no routing gradient.
            overwrite = (s_star >= 0.7) & (has_occ > 0)
            raw_w = tl.where(overwrite, 0.9 * (slots == m_star).to(tl.float32), raw_w)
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
            tl.store(sc_base + 7, overwrite.to(tl.float32))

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
        tl.store(kf_base + slots[:, None] * 128 + h * 32 + d32[None, :], tl.load(kw_base + slots[:, None] * 128 + h * 32 + d32[None, :]))
        tl.store(vf_base + slots[:, None] * 256 + h * 64 + d64[None, :], tl.load(vw_base + slots[:, None] * 256 + h * 64 + d64[None, :]))
    tl.store(Used_fin_ptr + b * M + slots, used)
    tl.store(Prio_fin_ptr + b * M + slots, prio)


@triton.jit
def _cam_write_g30_bwd_kernel(
    Keys_ptr, Vals_ptr, Keep_ptr,
    K_hist_ptr, V_hist_ptr, Alpha_hist_ptr, WHit_hist_ptr,
    Occ_hist_ptr, Scalar_hist_ptr,
    DK_snaps_ptr, DV_snaps_ptr,
    DKeys_ptr, DVals_ptr, DGates_ptr,
    DK_work_ptr, DV_work_ptr,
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
    z32 = tl.zeros((M, 32), dtype=tl.float32)
    z64 = tl.zeros((M, 64), dtype=tl.float32)
    if not SEED:
        for h in tl.static_range(4):
            tl.store(dkw_base + slots[:, None] * 128 + h * 32 + d32[None, :], z32)
            tl.store(dvw_base + slots[:, None] * 256 + h * 64 + d64[None, :], z64)

    for rev_blk in range(N_BLKS):
        blk = N_BLKS - 1 - rev_blk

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
            overwrite = tl.load(sc_base + 7)
            cmask = (1.0 - overwrite) * (raw_w <= 1.0).to(tl.float32) * live

            kh_base = K_hist_ptr + step_idx * (M * 128)
            vh_base = V_hist_ptr + step_idx * (M * 256)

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

        retain = tl.load(Keep_ptr + b * N_BLKS + blk) != 0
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


class _TritonCAMWriteG30(torch.autograd.Function):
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

        K_hist = torch.empty((B, S_W, M, 128), device=dev, dtype=dt)
        V_hist = torch.empty((B, S_W, M, 256), device=dev, dtype=dt)
        Alpha_hist = torch.empty((B, S_W, M), device=dev, dtype=torch.float32)
        WHit_hist = torch.empty((B, S_W, M), device=dev, dtype=torch.float32)
        Occ_hist = torch.empty((B, S_W, M), device=dev, dtype=torch.int8)
        Scalar_hist = torch.empty((B, S_W, 8), device=dev, dtype=torch.float32)

        K_work = torch.empty((B, M, 128), device=dev, dtype=torch.float32)
        V_work = torch.empty((B, M, 256), device=dev, dtype=torch.float32)

        _cam_write_g30_fwd_kernel[(B,)](
            keys_c, vals_c, gates_c, valid_c, keep_c,
            K_init.contiguous(), V_init.contiguous(), used_init.contiguous(), prio_init.contiguous(),
            m_cap,
            K_snaps, V_snaps, used_snaps,
            K_fin, V_fin, used_fin, prio_fin,
            K_hist, V_hist, Alpha_hist, WHit_hist, Occ_hist, Scalar_hist,
            K_work, V_work,
            B, N_BLKS=N_BLKS, M=M, THETA_HIT=float(theta_hit), num_warps=8 if M >= 256 else 4,
        )
        ctx.save_for_backward(keys_c, vals_c, keep_c, K_hist, V_hist, Alpha_hist, WHit_hist, Occ_hist, Scalar_hist)
        ctx.meta = (B, N_BLKS, M, keys.dtype, vals.dtype, gates.dtype)
        return K_snaps, V_snaps, used_snaps, K_fin, V_fin, used_fin, prio_fin

    @staticmethod
    def backward(ctx, dK_snaps, dV_snaps, d_used_snaps, dK_fin, dV_fin, d_used_fin, d_prio_fin):
        keys_c, vals_c, keep_c, K_hist, V_hist, Alpha_hist, WHit_hist, Occ_hist, Scalar_hist = ctx.saved_tensors
        B, N_BLKS, M, k_dt, v_dt, g_dt = ctx.meta
        dev = keys_c.device

        dKeys = torch.empty_like(keys_c, dtype=torch.float32)
        dVals = torch.empty_like(vals_c, dtype=torch.float32)
        dGates = torch.empty((B, N_BLKS * 4), device=dev, dtype=torch.float32)
        dK_work = torch.zeros((B, M, 128), device=dev, dtype=torch.float32)
        dV_work = torch.zeros((B, M, 256), device=dev, dtype=torch.float32)

        # ARM 1 / ENTRY: seed the reverse scan with the incoming carry gradient.
        # When dK_fin is present (i.e. a later chunk backpropagated through this
        # state), the scan must start from it, not from zero -- otherwise the
        # gradient path from later chunks into K_init/V_init is severed.
        seed = dK_fin is not None or dV_fin is not None
        if dK_fin is not None:
            dK_work += dK_fin.float()
        if dV_fin is not None:
            dV_work += dV_fin.float()

        _cam_write_g30_bwd_kernel[(B,)](
            keys_c, vals_c, keep_c,
            K_hist, V_hist, Alpha_hist, WHit_hist, Occ_hist, Scalar_hist,
            dK_snaps.contiguous(), dV_snaps.contiguous(),
            dKeys, dVals, dGates, dK_work, dV_work,
            B, N_BLKS=N_BLKS, M=M, SEED=seed, num_warps=8 if M >= 256 else 4,
        )
        # ARM 1 / EXIT: dK_work/dV_work now hold d/dK_init, d/dV_init.
        return (dKeys.to(k_dt), dVals.to(v_dt), dGates.to(g_dt), None, None,
                dK_work.to(k_dt), dV_work.to(v_dt), None, None, None, None)


def triton_cam_write_g30(keys, vals, gates, valid, keep, K_init, V_init, used_init, prio_init, m_cap, theta_hit):
    return _TritonCAMWriteG30.apply(keys, vals, gates, valid, keep, K_init, V_init, used_init, prio_init, m_cap, theta_hit)
