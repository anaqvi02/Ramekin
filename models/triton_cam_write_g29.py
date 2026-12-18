"""Persistent Triton DeltaCAM Writer (Exact Fwd + Bwd, supports M=64 for T=256 and M=256 for 8k)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _cam_write_fwd_kernel(
    Keys_ptr, Vals_ptr, Gates_ptr, Valid_ptr, Keep_ptr,
    K_init_ptr, V_init_ptr, Used_init_ptr, Prio_init_ptr,
    MCap_ptr, ThetaNov_ptr,
    K_snaps_ptr, V_snaps_ptr, Used_snaps_ptr,
    K_fin_ptr, V_fin_ptr, Used_fin_ptr, Prio_fin_ptr,
    K_hist_ptr, V_hist_ptr, VPre_hist_ptr, Alpha_hist_ptr, WHit_hist_ptr,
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
    theta_nov = tl.load(ThetaNov_ptr).to(tl.float32)

    # Load initial used & prio into registers
    used = tl.load(Used_init_ptr + b * M + slots).to(tl.float32)
    prio = tl.load(Prio_init_ptr + b * M + slots).to(tl.float32)

    # Initialize K_work and V_work in L2 from K_init, V_init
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

        # Age existing priorities once, before any of the four writes.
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
            err_num2 = 0.0
            vt_n2 = 0.0

            kh_base = K_hist_ptr + step_idx * (M * 128)
            vh_base = V_hist_ptr + step_idx * (M * 256)
            vp_base = VPre_hist_ptr + step_idx * 256

            for h in tl.static_range(4):
                kt_h = tl.load(Keys_ptr + step_idx * 128 + h * 32 + d32).to(tl.float32)
                K_h = tl.load(kw_base + slots[:, None] * 128 + h * 32 + d32[None, :]).to(tl.float32)
                tl.store(kh_base + slots[:, None] * 128 + h * 32 + d32[None, :], K_h, eviction_policy="evict_first")

                kt_n = kt_h / tl.sqrt(tl.sum(kt_h * kt_h, axis=0) + 1e-8)
                K_n = K_h / tl.sqrt(tl.sum(K_h * K_h, axis=1) + 1e-8)[:, None]
                s_h = tl.sum(K_n * kt_n[None, :], axis=1)
                # Only lexical heads route hits; all heads predict novelty.
                if h < 2:
                    sim += 0.5 * s_h

                s_h_occ = tl.where(occ_cap, s_h, -1e4) / 0.07
                s_h_max = tl.max(s_h_occ, axis=0)
                e_h = tl.exp(s_h_occ - s_h_max)
                w_pre_h = (e_h / tl.sum(e_h, axis=0)) * has_occ

                V_h = tl.load(vw_base + slots[:, None] * 256 + h * 64 + d64[None, :]).to(tl.float32)
                tl.store(vh_base + slots[:, None] * 256 + h * 64 + d64[None, :], V_h, eviction_policy="evict_first")
                vt_h = tl.load(Vals_ptr + step_idx * 256 + h * 64 + d64).to(tl.float32)

                v_pre_h = tl.sum(w_pre_h[:, None] * V_h, axis=0)
                tl.store(vp_base + h * 64 + d64, v_pre_h)
                diff_h = vt_h - v_pre_h
                err_num2 += tl.sum(diff_h * diff_h, axis=0)
                vt_n2 += tl.sum(vt_h * vt_h, axis=0)

            sim_occ = tl.where(occ_cap, sim, -1e4)
            s_star = tl.max(sim_occ, axis=0)
            m_star = tl.argmax(sim_occ, axis=0)
            phi_hit = tl.sigmoid(16.0 * (s_star - THETA_HIT))
            e_hit = tl.exp((sim_occ - s_star) * 50.0)
            w_hit = e_hit / tl.sum(e_hit, axis=0)

            prio_occ = tl.where(cap_mask, prio, 1e4)
            m_min = tl.argmin(prio_occ, axis=0)
            p_min = tl.min(prio_occ, axis=0)
            # No eviction hysteresis when writing into an empty slot (p_min == 0).
            evict_margin = tl.where(p_min > 0.0, 0.10, 0.0)
            sig_pt = tl.sigmoid(20.0 * (pt - p_min - evict_margin))

            err_t = tl.sqrt(err_num2) / (tl.sqrt(vt_n2) + 1e-6)
            sig_nov = tl.sigmoid(12.0 * (err_t - theta_nov))
            phi_admit = (1.0 - phi_hit) * sig_pt * sig_nov

            w_admit = (slots == m_min).to(tl.float32)
            raw_w = phi_hit * w_hit * 0.85 * sig_nov + phi_admit * w_admit
            w_write = tl.minimum(raw_w, 1.0) * live
            sel = tl.minimum(phi_hit * w_hit + phi_admit * w_admit, 1.0) * live

            tl.store(Alpha_hist_ptr + step_idx * M + slots, w_write)
            tl.store(WHit_hist_ptr + step_idx * M + slots, w_hit)
            sc_base = Scalar_hist_ptr + step_idx * 10
            tl.store(sc_base + 0, phi_hit)
            tl.store(sc_base + 1, sig_pt)
            tl.store(sc_base + 2, sig_nov)
            tl.store(sc_base + 3, err_t)
            tl.store(sc_base + 4, m_min.to(tl.float32))
            tl.store(sc_base + 5, m_star.to(tl.float32))
            tl.store(sc_base + 6, has_occ)
            tl.store(sc_base + 7, live)
            tl.store(sc_base + 8, tl.sqrt(err_num2))
            tl.store(sc_base + 9, tl.sqrt(vt_n2))

            # Update K_work and V_work
            for h in tl.static_range(4):
                kt_h = tl.load(Keys_ptr + step_idx * 128 + h * 32 + d32).to(tl.float32)
                K_h = tl.load(kw_base + slots[:, None] * 128 + h * 32 + d32[None, :]).to(tl.float32)
                K_new = (1.0 - w_write[:, None]) * K_h + w_write[:, None] * kt_h[None, :]
                tl.store(kw_base + slots[:, None] * 128 + h * 32 + d32[None, :], K_new)

                vt_h = tl.load(Vals_ptr + step_idx * 256 + h * 64 + d64).to(tl.float32)
                V_h = tl.load(vw_base + slots[:, None] * 256 + h * 64 + d64[None, :]).to(tl.float32)
                V_new = (1.0 - w_write[:, None]) * V_h + w_write[:, None] * vt_h[None, :]
                tl.store(vw_base + slots[:, None] * 256 + h * 64 + d64[None, :], V_new)

            used = tl.minimum(used + (sel > 0.1).to(tl.float32), 1.0)
            prio = tl.maximum(prio, sel * pt)

    # Store final state
    kf_base = K_fin_ptr + b * (M * 128)
    vf_base = V_fin_ptr + b * (M * 256)
    for h in tl.static_range(4):
        tl.store(kf_base + slots[:, None] * 128 + h * 32 + d32[None, :], tl.load(kw_base + slots[:, None] * 128 + h * 32 + d32[None, :]))
        tl.store(vf_base + slots[:, None] * 256 + h * 64 + d64[None, :], tl.load(vw_base + slots[:, None] * 256 + h * 64 + d64[None, :]))
    tl.store(Used_fin_ptr + b * M + slots, used)
    tl.store(Prio_fin_ptr + b * M + slots, prio)


@triton.jit
def _cam_write_bwd_kernel(
    Keys_ptr, Vals_ptr, Keep_ptr,
    K_hist_ptr, V_hist_ptr, VPre_hist_ptr, Alpha_hist_ptr, WHit_hist_ptr,
    Occ_hist_ptr, Scalar_hist_ptr,
    DK_snaps_ptr, DV_snaps_ptr,
    DKeys_ptr, DVals_ptr, DGates_ptr, DThetaNov_ptr,
    DK_work_ptr, DV_work_ptr,
    B, N_BLKS: tl.constexpr, M: tl.constexpr,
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
    for h in tl.static_range(4):
        tl.store(dkw_base + slots[:, None] * 128 + h * 32 + d32[None, :], z32)
        tl.store(dvw_base + slots[:, None] * 256 + h * 64 + d64[None, :], z64)

    d_theta_nov_acc = 0.0

    for rev_blk in range(N_BLKS):
        blk = N_BLKS - 1 - rev_blk

        # Reverse 4 top-k writes
        for rev_j in tl.static_range(4):
            j = 3 - rev_j
            ii = blk * 4 + j
            step_idx = b * S_W + ii

            sc_base = Scalar_hist_ptr + step_idx * 10
            phi_hit = tl.load(sc_base + 0)
            sig_pt = tl.load(sc_base + 1)
            sig_nov = tl.load(sc_base + 2)
            err_t = tl.load(sc_base + 3)
            m_min = tl.load(sc_base + 4).to(tl.int32)
            m_star = tl.load(sc_base + 5).to(tl.int32)
            has_occ = tl.load(sc_base + 6)
            live = tl.load(sc_base + 7)
            err_num = tl.load(sc_base + 8)
            vt_norm = tl.load(sc_base + 9)

            w_write = tl.load(Alpha_hist_ptr + step_idx * M + slots).to(tl.float32)
            w_hit = tl.load(WHit_hist_ptr + step_idx * M + slots).to(tl.float32)
            occ_cap = tl.load(Occ_hist_ptr + step_idx * M + slots) != 0

            w_admit = (slots == m_min).to(tl.float32)
            phi_admit = (1.0 - phi_hit) * sig_pt * sig_nov
            raw_w = phi_hit * w_hit * 0.85 * sig_nov + phi_admit * w_admit
            cmask = ((raw_w < 1.0).to(tl.float32)) * live

            kh_base = K_hist_ptr + step_idx * (M * 128)
            vh_base = V_hist_ptr + step_idx * (M * 256)
            vp_base = VPre_hist_ptr + step_idx * 256

            # 1. Compute d_w[M] and direct d_kt, d_vt, update dV_work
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
            d_hit_blend = 0.85 * tl.sum(d_raw_w * w_hit, axis=0)
            d_phi_hit = sig_nov * (d_hit_blend - d_phi_admit * sig_pt)
            d_w_hit = 0.85 * phi_hit * sig_nov * d_raw_w

            d_sig_pt = d_phi_admit * (1.0 - phi_hit) * sig_nov
            d_pt = d_sig_pt * sig_pt * (1.0 - sig_pt) * 20.0
            tl.store(DGates_ptr + step_idx, d_pt)

            d_sig_nov = d_hit_blend * phi_hit + d_phi_admit * (1.0 - phi_hit) * sig_pt
            d_err_t = d_sig_nov * sig_nov * (1.0 - sig_nov) * 12.0
            d_theta_nov_acc += -d_err_t

            # d_sim_occ
            dot_wh = tl.sum(w_hit * d_w_hit, axis=0)
            d_sim_occ = 50.0 * w_hit * (d_w_hit - dot_wh)
            d_s_star = d_phi_hit * phi_hit * (1.0 - phi_hit) * 16.0 * has_occ
            d_sim_occ += tl.where(slots == m_star, d_s_star, 0.0)
            d_sim = tl.where(occ_cap, d_sim_occ, 0.0)

            inv_den = 1.0 / (vt_norm + 1e-6)
            inv_en = 1.0 / tl.maximum(err_num, 1e-12)
            inv_vn = 1.0 / tl.maximum(vt_norm, 1e-12)

            # 2. Propagate gradients to Keys, Vals, K_work, V_work
            for h in tl.static_range(4):
                kt_h = tl.load(Keys_ptr + step_idx * 128 + h * 32 + d32).to(tl.float32)
                K_pre = tl.load(kh_base + slots[:, None] * 128 + h * 32 + d32[None, :]).to(tl.float32)
                dK_h = tl.load(dkw_base + slots[:, None] * 128 + h * 32 + d32[None, :]).to(tl.float32)

                d_kt_h = tl.sum(w_write[:, None] * dK_h, axis=0)
                dK_next = (1.0 - w_write[:, None]) * dK_h

                if h < 2:
                    # Gradient through cosine similarity
                    kt_inv = 1.0 / tl.sqrt(tl.sum(kt_h * kt_h, axis=0) + 1e-8)
                    kt_n = kt_h * kt_inv
                    K_inv = 1.0 / tl.sqrt(tl.sum(K_pre * K_pre, axis=1) + 1e-8)
                    K_n = K_pre * K_inv[:, None]
                    s_h = tl.sum(K_n * kt_n[None, :], axis=1)
                    g_s = 0.5 * d_sim

                    d_kt_n = tl.sum(g_s[:, None] * K_n, axis=0)
                    d_kt_h += kt_inv * (d_kt_n - kt_n * tl.sum(d_kt_n * kt_n, axis=0))
                    dK_next += K_inv[:, None] * (g_s[:, None] * kt_n[None, :] - K_n * (g_s * s_h)[:, None])
                tl.store(DKeys_ptr + step_idx * 128 + h * 32 + d32, d_kt_h)
                tl.store(dkw_base + slots[:, None] * 128 + h * 32 + d32[None, :], dK_next)

                # Value gradients
                vt_h = tl.load(Vals_ptr + step_idx * 256 + h * 64 + d64).to(tl.float32)
                vp_h = tl.load(vp_base + h * 64 + d64).to(tl.float32)
                dV_h = tl.load(dvw_base + slots[:, None] * 256 + h * 64 + d64[None, :]).to(tl.float32)
                d_vt_h = tl.sum(w_write[:, None] * dV_h, axis=0)
                d_vt_err = d_err_t * inv_den * ((vt_h - vp_h) * inv_en - err_t * vt_h * inv_vn)
                tl.store(DVals_ptr + step_idx * 256 + h * 64 + d64, d_vt_h + d_vt_err)
                tl.store(dvw_base + slots[:, None] * 256 + h * 64 + d64[None, :], (1.0 - w_write[:, None]) * dV_h)

        # Apply keep mask before adding pre-block snapshot gradient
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

    tl.atomic_add(DThetaNov_ptr, d_theta_nov_acc)


class _TritonCAMWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, keys, vals, gates, valid, keep, K_init, V_init, used_init, prio_init, m_cap, theta_hit, theta_novel):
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
        VPre_hist = torch.empty((B, S_W, 256), device=dev, dtype=torch.float32)
        Alpha_hist = torch.empty((B, S_W, M), device=dev, dtype=torch.float32)
        WHit_hist = torch.empty((B, S_W, M), device=dev, dtype=torch.float32)
        Occ_hist = torch.empty((B, S_W, M), device=dev, dtype=torch.int8)
        Scalar_hist = torch.empty((B, S_W, 10), device=dev, dtype=torch.float32)

        K_work = torch.empty((B, M, 128), device=dev, dtype=torch.float32)
        V_work = torch.empty((B, M, 256), device=dev, dtype=torch.float32)

        _cam_write_fwd_kernel[(B,)](
            keys_c, vals_c, gates_c, valid_c, keep_c,
            K_init.contiguous(), V_init.contiguous(), used_init.contiguous(), prio_init.contiguous(),
            m_cap, theta_novel,
            K_snaps, V_snaps, used_snaps,
            K_fin, V_fin, used_fin, prio_fin,
            K_hist, V_hist, VPre_hist, Alpha_hist, WHit_hist, Occ_hist, Scalar_hist,
            K_work, V_work,
            B, N_BLKS=N_BLKS, M=M, THETA_HIT=float(theta_hit), num_warps=8 if M >= 256 else 4,
        )
        ctx.save_for_backward(keys_c, vals_c, keep_c, K_hist, V_hist, VPre_hist, Alpha_hist, WHit_hist, Occ_hist, Scalar_hist)
        ctx.meta = (B, N_BLKS, M, keys.dtype, vals.dtype, gates.dtype)
        return K_snaps, V_snaps, used_snaps, K_fin, V_fin, used_fin, prio_fin

    @staticmethod
    def backward(ctx, dK_snaps, dV_snaps, d_used_snaps, dK_fin, dV_fin, d_used_fin, d_prio_fin):
        keys_c, vals_c, keep_c, K_hist, V_hist, VPre_hist, Alpha_hist, WHit_hist, Occ_hist, Scalar_hist = ctx.saved_tensors
        B, N_BLKS, M, k_dt, v_dt, g_dt = ctx.meta
        S_W = N_BLKS * 4
        dev = keys_c.device

        dKeys = torch.empty((B, S_W, 128), device=dev, dtype=k_dt)
        dVals = torch.empty((B, S_W, 256), device=dev, dtype=v_dt)
        dGates = torch.empty((B, S_W), device=dev, dtype=g_dt)
        dThetaNov = torch.zeros((1,), device=dev, dtype=torch.float32)
        dK_work = torch.empty((B, M, 128), device=dev, dtype=torch.float32)
        dV_work = torch.empty((B, M, 256), device=dev, dtype=torch.float32)

        _cam_write_bwd_kernel[(B,)](
            keys_c, vals_c, keep_c,
            K_hist, V_hist, VPre_hist, Alpha_hist, WHit_hist, Occ_hist, Scalar_hist,
            dK_snaps.contiguous(), dV_snaps.contiguous(),
            dKeys, dVals, dGates, dThetaNov,
            dK_work, dV_work,
            B, N_BLKS=N_BLKS, M=M, num_warps=8 if M >= 256 else 4,
        )
        return dKeys, dVals, dGates, None, None, None, None, None, None, None, None, dThetaNov.squeeze(0)


def triton_cam_write(keys, vals, gates, valid, keep, K_init, V_init, used_init, prio_init, m_cap, theta_hit, theta_novel):
    return _TritonCAMWrite.apply(keys, vals, gates, valid, keep, K_init, V_init, used_init, prio_init, m_cap, theta_hit, theta_novel)
