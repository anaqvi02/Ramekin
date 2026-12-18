"""Persistent Triton SpatialCortex Scan (Exact Fwd + Bwd, low-SRAM on-demand weights, num_stages=1)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _cortex_fwd_kernel(
    Inp_ptr, Rst_ptr, H0_ptr, F0_ptr,
    Tau_ptr, Geom_ptr, I_ptr, GRoute_ptr, GLat_ptr,
    ColNormW_ptr,
    WQ_ptr, WK_ptr, WVd_ptr, WVn_ptr,
    WNmda_ptr, BNmda_ptr, WGateH_ptr, WGateU_ptr, BGate_ptr,
    WFq_ptr, WFout_ptr, WFk_ptr, WFv_ptr, WFa_ptr, BFa_ptr, WFb_ptr, BFb_ptr,
    OutsR_ptr, HFin_ptr, FFin_ptr,
    HPrevHist_ptr, FPrevHist_ptr, HTickHist_ptr,
    Scratch_ptr,
    B, NB: tl.constexpr, IS_BF16: tl.constexpr, PREC: tl.constexpr,
):
    b = tl.program_id(0)
    if b >= B:
        return

    c64 = tl.arange(0, 64)
    c16 = tl.arange(0, 16)
    c4 = tl.arange(0, 4)

    g_route = tl.load(GRoute_ptr).to(tl.float32)
    g_lat = tl.load(GLat_ptr).to(tl.float32)
    cn_w = tl.load(ColNormW_ptr + c64).to(tl.float32)

    h_prev = tl.load(H0_ptr + b * 4096 + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
    f_work = FFin_ptr + b * (64 * 256)
    f_init = F0_ptr + b * (64 * 256)
    for t0 in range(0, 64, 16):
        offs_c = t0 + c16
        f_tile = tl.load(f_init + offs_c[:, None, None] * 256 + c16[None, :, None] * 16 + c16[None, None, :]).to(tl.float32)
        tl.store(f_work + offs_c[:, None, None] * 256 + c16[None, :, None] * 16 + c16[None, None, :], f_tile)
    tl.debug_barrier()

    sc0 = Scratch_ptr + (b * 6 + 0) * 4096
    sc1 = Scratch_ptr + (b * 6 + 1) * 4096
    sc2 = Scratch_ptr + (b * 6 + 2) * 4096
    sc3 = Scratch_ptr + (b * 6 + 3) * 4096
    sc4 = Scratch_ptr + (b * 6 + 4) * 4096
    sc5 = Scratch_ptr + (b * 6 + 5) * 4096

    dt_dot = tl.bfloat16 if IS_BF16 else tl.float32

    for blk in range(NB):
        rst = tl.load(Rst_ptr + b * NB + blk) != 0
        if rst:
            h_prev = tl.zeros((64, 64), dtype=tl.float32)
            z16 = tl.zeros((16, 16, 16), dtype=tl.float32)
            for t0 in range(0, 64, 16):
                offs_c = t0 + c16
                tl.store(f_work + offs_c[:, None, None] * 256 + c16[None, :, None] * 16 + c16[None, None, :], z16)
            tl.debug_barrier()

        tl.store(HPrevHist_ptr + (b * NB + blk) * 4096 + c64[:, None] * 64 + c64[None, :], h_prev)
        fp_hist = FPrevHist_ptr + (b * NB + blk) * (64 * 256)
        for t0 in range(0, 64, 4):
            offs_c = t0 + c4
            ft = tl.load(f_work + offs_c[:, None, None] * 256 + c16[None, :, None] * 16 + c16[None, None, :])
            tl.store(fp_hist + offs_c[:, None, None] * 256 + c16[None, :, None] * 16 + c16[None, None, :], ft)

        inp_mask = c64[:, None] < 16
        inp_row = tl.load(Inp_ptr + (b * NB + blk) * 1024 + tl.minimum(c64[:, None], 15) * 64 + c64[None, :], mask=inp_mask, other=0.0).to(tl.float32)
        h_cur = h_prev + inp_row

        rms_p = tl.sqrt(tl.sum(h_prev * h_prev, axis=1) / 64.0 + 1e-5)
        hn_prev = ((h_prev / rms_p[:, None]) * cn_w[None, :]).to(dt_dot)

        for h in range(4):
            wk_h_t = tl.trans(tl.load(WK_ptr + (h * 16 + c16)[:, None] * 64 + c64[None, :])).to(dt_dot)
            wvd_h_t = tl.trans(tl.load(WVd_ptr + (h * 16 + c16)[:, None] * 64 + c64[None, :])).to(dt_dot)
            wvn_h_t = tl.trans(tl.load(WVn_ptr + (h * 16 + c16)[:, None] * 64 + c64[None, :])).to(dt_dot)
            tl.store(sc2 + c64[:, None] * 64 + (h * 16 + c16)[None, :], tl.dot(hn_prev, wk_h_t, input_precision=PREC).to(dt_dot))
            tl.store(sc3 + c64[:, None] * 64 + (h * 16 + c16)[None, :], tl.dot(hn_prev, wvd_h_t, input_precision=PREC).to(dt_dot))
            tl.store(sc4 + c64[:, None] * 64 + (h * 16 + c16)[None, :], tl.dot(hn_prev, wvn_h_t, input_precision=PREC).to(dt_dot))

        w_fq_t = tl.trans(tl.load(WFq_ptr + c16[:, None] * 64 + c64[None, :])).to(dt_dot)
        qf_raw = tl.dot(hn_prev, w_fq_t, input_precision=PREC).to(tl.float32)
        qf = qf_raw / tl.sqrt(tl.sum(qf_raw * qf_raw, axis=1) + 1e-8)[:, None]
        tl.store(sc0 + c64[:, None] * 16 + c16[None, :], qf)
        # Barrier prevents intra-CTA RAW race between (64, 16) stores and (16, 16) / head loads.
        tl.debug_barrier()

        for t0 in range(0, 64, 16):
            offs_c = t0 + c16
            ft = tl.load(f_work + offs_c[:, None, None] * 256 + c16[None, :, None] * 16 + c16[None, None, :]).to(tl.float32)
            qf_t = tl.load(sc0 + offs_c[:, None] * 16 + c16[None, :]).to(tl.float32)
            fr_t = tl.sum(ft * qf_t[:, None, :], axis=2)
            tl.store(sc1 + offs_c[:, None] * 16 + c16[None, :], fr_t)
        tl.debug_barrier()

        f_read = tl.load(sc1 + c64[:, None] * 16 + c16[None, :]).to(dt_dot)
        w_fout_t = tl.trans(tl.load(WFout_ptr + c64[:, None] * 16 + c16[None, :])).to(dt_dot)
        f_msg = tl.dot(f_read, w_fout_t, input_precision=PREC).to(dt_dot)
        tl.store(sc5 + c64[:, None] * 64 + c64[None, :], f_msg)
        tl.debug_barrier()

        for tick in range(2):
            if tick == 1:
                tl.store(HTickHist_ptr + ((b * NB + blk) * 2 + 0) * 4096 + c64[:, None] * 64 + c64[None, :], h_cur)
            rms_c = tl.sqrt(tl.sum(h_cur * h_cur, axis=1) / 64.0 + 1e-5)
            hn_cur = ((h_cur / rms_c[:, None]) * cn_w[None, :]).to(dt_dot)

            tau = tl.load(Tau_ptr + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
            one_m_tau = 1.0 - tau
            A_bar = tl.zeros((64, 64), dtype=tl.float32)

            for h in range(4):
                wq_h_t = tl.trans(tl.load(WQ_ptr + (h * 16 + c16)[:, None] * 64 + c64[None, :])).to(dt_dot)
                wk_h_t = tl.trans(tl.load(WK_ptr + (h * 16 + c16)[:, None] * 64 + c64[None, :])).to(dt_dot)
                wvd_h_t = tl.trans(tl.load(WVd_ptr + (h * 16 + c16)[:, None] * 64 + c64[None, :])).to(dt_dot)
                wvn_h_t = tl.trans(tl.load(WVn_ptr + (h * 16 + c16)[:, None] * 64 + c64[None, :])).to(dt_dot)

                q_h = tl.dot(hn_cur, wq_h_t, input_precision=PREC).to(dt_dot)
                k_cur_h = tl.dot(hn_cur, wk_h_t, input_precision=PREC).to(dt_dot)
                k_prev_h = tl.load(sc2 + c64[:, None] * 64 + (h * 16 + c16)[None, :]).to(dt_dot)

                geom_h = tl.load(Geom_ptr + h * 4096 + c64[:, None] * 64 + c64[None, :]).to(dt_dot).to(tl.float32)
                s_cur = tl.dot(q_h, tl.trans(k_cur_h), input_precision=PREC).to(tl.float32)
                s_prv = tl.dot(q_h, tl.trans(k_prev_h), input_precision=PREC).to(tl.float32)
                logits = (one_m_tau.to(dt_dot).to(tl.float32) * s_cur + tau.to(dt_dot).to(tl.float32) * s_prv) * 0.25 + geom_h
                l_max = tl.max(logits, axis=1)[:, None]
                e_l = tl.exp(logits - l_max)
                A_h = e_l / tl.sum(e_l, axis=1)[:, None]
                A_bar += 0.25 * A_h

                A_fast = (A_h * one_m_tau).to(dt_dot)
                A_slow = (A_h * tau).to(dt_dot)
                vd_cur_h = tl.dot(hn_cur, wvd_h_t, input_precision=PREC).to(dt_dot)
                vd_prev_h = tl.load(sc3 + c64[:, None] * 64 + (h * 16 + c16)[None, :]).to(dt_dot)
                md_h = tl.dot(A_fast, vd_cur_h, input_precision=PREC) + tl.dot(A_slow, vd_prev_h, input_precision=PREC)
                tl.store(sc0 + c64[:, None] * 64 + (h * 16 + c16)[None, :], md_h.to(dt_dot))

                vn_cur_h = tl.dot(hn_cur, wvn_h_t, input_precision=PREC).to(dt_dot)
                vn_prev_h = tl.load(sc4 + c64[:, None] * 64 + (h * 16 + c16)[None, :]).to(dt_dot)
                mn_h = tl.dot(A_fast, vn_cur_h, input_precision=PREC) + tl.dot(A_slow, vn_prev_h, input_precision=PREC)
                tl.store(sc1 + c64[:, None] * 64 + (h * 16 + c16)[None, :], mn_h.to(dt_dot))
            tl.debug_barrier()

            f_msg_l = tl.load(sc5 + c64[:, None] * 64 + c64[None, :]).to(dt_dot)
            m_drive = tl.load(sc0 + c64[:, None] * 64 + c64[None, :]).to(tl.float32) + tl.dot(A_bar.to(dt_dot), f_msg_l, input_precision=PREC).to(tl.float32)
            m_nmda = tl.load(sc1 + c64[:, None] * 64 + c64[None, :]).to(dt_dot)
            tl.debug_barrier()

            w_nmda_t = tl.trans(tl.load(WNmda_ptr + c64[:, None] * 64 + c64[None, :])).to(dt_dot)
            b_nmda = tl.load(BNmda_ptr + c64).to(tl.float32)
            u = m_drive * tl.sigmoid(tl.dot(m_nmda, w_nmda_t, input_precision=PREC).to(tl.float32) + b_nmda[None, :])

            m_norm = tl.sqrt(tl.sum(m_drive * m_drive, axis=1) + 1e-6)
            u_norm = tl.sqrt(tl.sum(u * u, axis=1) + 1e-6)
            route_shunt = tl.sum(A_bar * m_norm[None, :], axis=1)
            I_ij = tl.load(I_ptr + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
            lat_shunt = tl.sum(I_ij * u_norm[None, :], axis=1)
            denom = tl.sqrt(1e-6 + tl.sum(u * u, axis=1) / 64.0) * (1.0 + g_route * route_shunt + g_lat * lat_shunt)
            u_hat = u / denom[:, None]

            w_gh_t = tl.trans(tl.load(WGateH_ptr + c64[:, None] * 64 + c64[None, :])).to(dt_dot)
            w_gu_t = tl.trans(tl.load(WGateU_ptr + c64[:, None] * 64 + c64[None, :])).to(dt_dot)
            b_gate = tl.load(BGate_ptr + c64).to(tl.float32)
            g = tl.sigmoid(tl.dot(h_cur.to(dt_dot), w_gh_t, input_precision=PREC).to(tl.float32) + tl.dot(u_hat.to(dt_dot), w_gu_t, input_precision=PREC).to(tl.float32) + b_gate[None, :])
            h_cur = (1.0 - g) * h_cur + g * u_hat

        # Save post-tick-1 h_cur for backward F_cur update without extra memory.
        tl.store(HTickHist_ptr + ((b * NB + blk) * 2 + 1) * 4096 + c64[:, None] * 64 + c64[None, :], h_cur)

        h_bf = h_cur.to(dt_dot)
        w_fk_t = tl.trans(tl.load(WFk_ptr + c16[:, None] * 64 + c64[None, :])).to(dt_dot)
        w_fv_t = tl.trans(tl.load(WFv_ptr + c16[:, None] * 64 + c64[None, :])).to(dt_dot)
        kf_raw = tl.dot(h_bf, w_fk_t, input_precision=PREC).to(tl.float32)
        kf = kf_raw / tl.sqrt(tl.sum(kf_raw * kf_raw, axis=1) + 1e-8)[:, None]
        vf = tl.dot(h_bf, w_fv_t, input_precision=PREC).to(tl.float32)
        w_fa = tl.load(WFa_ptr + c64).to(tl.float32)
        b_fa = tl.load(BFa_ptr).to(tl.float32)
        w_fb = tl.load(WFb_ptr + c64).to(tl.float32)
        b_fb = tl.load(BFb_ptr).to(tl.float32)
        af = tl.sigmoid(tl.sum(h_bf.to(tl.float32) * w_fa[None, :], axis=1) + b_fa)
        bf = tl.sigmoid(tl.sum(h_bf.to(tl.float32) * w_fb[None, :], axis=1) + b_fb)

        tl.store(sc0 + c64[:, None] * 16 + c16[None, :], kf)
        tl.store(sc1 + c64[:, None] * 16 + c16[None, :], vf)
        tl.store(sc2 + c64, af)
        tl.store(sc3 + c64, bf)
        tl.debug_barrier()

        for t0 in range(0, 64, 16):
            offs_c = t0 + c16
            ft = tl.load(f_work + offs_c[:, None, None] * 256 + c16[None, :, None] * 16 + c16[None, None, :]).to(tl.float32)
            kf_t = tl.load(sc0 + offs_c[:, None] * 16 + c16[None, :]).to(tl.float32)
            vf_t = tl.load(sc1 + offs_c[:, None] * 16 + c16[None, :]).to(tl.float32)
            af_t = tl.load(sc2 + offs_c).to(tl.float32)
            bf_t = tl.load(sc3 + offs_c).to(tl.float32)
            f_dec = af_t[:, None, None] * ft
            f_kf = tl.sum(f_dec * kf_t[:, None, :], axis=2)
            f_cur = f_dec + bf_t[:, None, None] * (vf_t - f_kf)[:, :, None] * kf_t[:, None, :]
            tl.store(f_work + offs_c[:, None, None] * 256 + c16[None, :, None] * 16 + c16[None, None, :], f_cur)
        tl.debug_barrier()

        h_prev = h_cur
        out_mask = c64[:, None] >= 48
        tl.store(OutsR_ptr + (b * NB + blk) * 1024 + (c64[:, None] - 48) * 64 + c64[None, :], h_cur, mask=out_mask)

    tl.store(HFin_ptr + b * 4096 + c64[:, None] * 64 + c64[None, :], h_prev)


@triton.jit
def _cortex_bwd_fupd_kernel(
    HTickHist_ptr, FPrevHist_ptr,
    WFk_ptr, WFv_ptr, WFa_ptr, BFa_ptr, WFb_ptr, BFb_ptr,
    DOutsR_ptr, DH_ptr, DFWork_ptr,
    DWFk_ptr, DWFv_ptr, DWFa_ptr, DBFa_ptr, DWFb_ptr, DBFb_ptr,
    Scratch_ptr,
    B, blk, NB: tl.constexpr, IS_BF16: tl.constexpr, PREC: tl.constexpr,
):
    b = tl.program_id(0)
    if b >= B:
        return

    c64 = tl.arange(0, 64)
    c16 = tl.arange(0, 16)
    c4 = tl.arange(0, 4)
    dt_dot = tl.bfloat16 if IS_BF16 else tl.float32

    dh_ptr_b = DH_ptr + b * 4096
    dF_work = DFWork_ptr + b * (64 * 256)
    dwfk_b = DWFk_ptr + b * 1024
    dwfv_b = DWFv_ptr + b * 1024

    sc_base = Scratch_ptr + b * (19 * 4096)
    sc0 = sc_base + 0 * 4096
    sc1 = sc_base + 1 * 4096
    sc2 = sc_base + 2 * 4096
    sc3 = sc_base + 3 * 4096
    sc6 = sc_base + 6 * 4096
    sc7 = sc_base + 7 * 4096
    sc8 = sc_base + 8 * 4096
    sc9 = sc_base + 9 * 4096

    # --- B0: Add d_outs_R[b, blk] into dh ---
    dh = tl.load(dh_ptr_b + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
    d_out_mask = c64[:, None] >= 48
    d_out_row = tl.load(
        DOutsR_ptr + (b * NB + blk) * 1024 + tl.maximum(c64[:, None] - 48, 0) * 64 + c64[None, :],
        mask=d_out_mask, other=0.0,
    ).to(tl.float32)
    dh = dh + d_out_row

    # --- B1: Backward through F_cur update ---
    h_post = tl.load(HTickHist_ptr + ((b * NB + blk) * 2 + 1) * 4096 + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
    h_bf = h_post.to(dt_dot)

    w_fk = tl.load(WFk_ptr + c16[:, None] * 64 + c64[None, :]).to(dt_dot)
    w_fv = tl.load(WFv_ptr + c16[:, None] * 64 + c64[None, :]).to(dt_dot)
    kf_raw = tl.dot(h_bf, tl.trans(w_fk), input_precision=PREC).to(tl.float32)
    kf_norm = tl.sqrt(tl.sum(kf_raw * kf_raw, axis=1) + 1e-8)
    kf = kf_raw / kf_norm[:, None]
    vf = tl.dot(h_bf, tl.trans(w_fv), input_precision=PREC).to(tl.float32)
    w_fa = tl.load(WFa_ptr + c64).to(tl.float32)
    b_fa = tl.load(BFa_ptr).to(tl.float32)
    w_fb = tl.load(WFb_ptr + c64).to(tl.float32)
    b_fb = tl.load(BFb_ptr).to(tl.float32)
    af = tl.sigmoid(tl.sum(h_bf.to(tl.float32) * w_fa[None, :], axis=1) + b_fa)
    bf = tl.sigmoid(tl.sum(h_bf.to(tl.float32) * w_fb[None, :], axis=1) + b_fb)

    tl.store(sc0 + c64[:, None] * 16 + c16[None, :], kf)
    tl.store(sc1 + c64[:, None] * 16 + c16[None, :], vf)
    tl.store(sc2 + c64, af)
    tl.store(sc3 + c64, bf)
    tl.debug_barrier()

    fp_hist = FPrevHist_ptr + (b * NB + blk) * (64 * 256)
    for t0 in range(0, 64, 4):
        offs_c = t0 + c4
        fp_t = tl.load(fp_hist + offs_c[:, None, None] * 256 + c16[None, :, None] * 16 + c16[None, None, :]).to(tl.float32)
        dF_t = tl.load(dF_work + offs_c[:, None, None] * 256 + c16[None, :, None] * 16 + c16[None, None, :]).to(tl.float32)
        kf_t = tl.load(sc0 + offs_c[:, None] * 16 + c16[None, :]).to(tl.float32)
        vf_t = tl.load(sc1 + offs_c[:, None] * 16 + c16[None, :]).to(tl.float32)
        af_t = tl.load(sc2 + offs_c).to(tl.float32)
        bf_t = tl.load(sc3 + offs_c).to(tl.float32)

        f_dec = af_t[:, None, None] * fp_t
        f_kf = tl.sum(f_dec * kf_t[:, None, :], axis=2)
        err = vf_t - f_kf

        dF_kf = tl.sum(dF_t * kf_t[:, None, :], axis=2)
        d_bf_t = tl.sum(dF_kf * err, axis=1)
        d_err = bf_t[:, None] * dF_kf  # = d_vf_t
        d_kf_t = tl.sum(bf_t[:, None, None] * dF_t * err[:, :, None] - d_err[:, :, None] * f_dec, axis=1)
        dF_dec = dF_t - d_err[:, :, None] * kf_t[:, None, :]
        d_af_t = tl.sum(tl.sum(dF_dec * fp_t, axis=2), axis=1)
        dF_prev_t = af_t[:, None, None] * dF_dec

        tl.store(dF_work + offs_c[:, None, None] * 256 + c16[None, :, None] * 16 + c16[None, None, :], dF_prev_t)
        tl.store(sc6 + offs_c[:, None] * 16 + c16[None, :], d_kf_t)
        tl.store(sc7 + offs_c[:, None] * 16 + c16[None, :], d_err)
        tl.store(sc8 + offs_c, d_af_t)
        tl.store(sc9 + offs_c, d_bf_t)
    tl.debug_barrier()

    d_kf = tl.load(sc6 + c64[:, None] * 16 + c16[None, :]).to(tl.float32)
    d_vf = tl.load(sc7 + c64[:, None] * 16 + c16[None, :]).to(tl.float32)
    d_af = tl.load(sc8 + c64).to(tl.float32)
    d_bf = tl.load(sc9 + c64).to(tl.float32)

    d_kf_raw = (d_kf - kf * tl.sum(d_kf * kf, axis=1)[:, None]) / kf_norm[:, None]

    # Accumulate dW_fk, dW_fv, dW_fa, dB_fa, dW_fb, dB_fb and dh
    old_dwfk = tl.load(dwfk_b + c16[:, None] * 64 + c64[None, :])
    tl.store(dwfk_b + c16[:, None] * 64 + c64[None, :], old_dwfk + tl.dot(tl.trans(d_kf_raw.to(dt_dot)), h_bf, input_precision=PREC).to(tl.float32))
    old_dwfv = tl.load(dwfv_b + c16[:, None] * 64 + c64[None, :])
    tl.store(dwfv_b + c16[:, None] * 64 + c64[None, :], old_dwfv + tl.dot(tl.trans(d_vf.to(dt_dot)), h_bf, input_precision=PREC).to(tl.float32))

    dh = dh + tl.dot(d_kf_raw.to(dt_dot), w_fk, input_precision=PREC).to(tl.float32)
    dh = dh + tl.dot(d_vf.to(dt_dot), w_fv, input_precision=PREC).to(tl.float32)

    d_af_pre = d_af * af * (1.0 - af)
    d_bf_pre = d_bf * bf * (1.0 - bf)
    tl.store(DBFa_ptr + b, tl.load(DBFa_ptr + b) + tl.sum(d_af_pre, axis=0))
    tl.store(DBFb_ptr + b, tl.load(DBFb_ptr + b) + tl.sum(d_bf_pre, axis=0))
    tl.store(DWFa_ptr + b * 64 + c64, tl.load(DWFa_ptr + b * 64 + c64) + tl.sum(d_af_pre[:, None] * h_bf.to(tl.float32), axis=0))
    tl.store(DWFb_ptr + b * 64 + c64, tl.load(DWFb_ptr + b * 64 + c64) + tl.sum(d_bf_pre[:, None] * h_bf.to(tl.float32), axis=0))
    dh = dh + d_af_pre[:, None] * w_fa[None, :] + d_bf_pre[:, None] * w_fb[None, :]

    tl.store(dh_ptr_b + c64[:, None] * 64 + c64[None, :], dh)


@triton.jit
def _cortex_bwd_prevprep_kernel(
    HPrevHist_ptr, FPrevHist_ptr,
    ColNormW_ptr, WK_ptr, WVd_ptr, WVn_ptr, WFq_ptr, WFout_ptr,
    Scratch_ptr,
    B, blk, NB: tl.constexpr, IS_BF16: tl.constexpr, PREC: tl.constexpr,
):
    b = tl.program_id(0)
    if b >= B:
        return

    c64 = tl.arange(0, 64)
    c16 = tl.arange(0, 16)
    c4 = tl.arange(0, 4)
    dt_dot = tl.bfloat16 if IS_BF16 else tl.float32

    sc_base = Scratch_ptr + b * (19 * 4096)
    sc2 = sc_base + 2 * 4096   # k_prev
    sc3 = sc_base + 3 * 4096   # vd_prev
    sc4 = sc_base + 4 * 4096   # vn_prev
    sc5 = sc_base + 5 * 4096   # f_msg
    scQF = sc_base + 14 * 4096 # qf [0:1024], f_read [1024:2048], qf_norm [2048:2112]

    cn_w = tl.load(ColNormW_ptr + c64).to(tl.float32)
    h_prev = tl.load(HPrevHist_ptr + (b * NB + blk) * 4096 + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
    rms_p = tl.sqrt(tl.sum(h_prev * h_prev, axis=1) / 64.0 + 1e-5)
    hn_prev = ((h_prev / rms_p[:, None]) * cn_w[None, :]).to(dt_dot)

    for h in range(4):
        wk_h_t = tl.trans(tl.load(WK_ptr + (h * 16 + c16)[:, None] * 64 + c64[None, :])).to(dt_dot)
        wvd_h_t = tl.trans(tl.load(WVd_ptr + (h * 16 + c16)[:, None] * 64 + c64[None, :])).to(dt_dot)
        wvn_h_t = tl.trans(tl.load(WVn_ptr + (h * 16 + c16)[:, None] * 64 + c64[None, :])).to(dt_dot)
        tl.store(sc2 + c64[:, None] * 64 + (h * 16 + c16)[None, :], tl.dot(hn_prev, wk_h_t, input_precision=PREC).to(dt_dot))
        tl.store(sc3 + c64[:, None] * 64 + (h * 16 + c16)[None, :], tl.dot(hn_prev, wvd_h_t, input_precision=PREC).to(dt_dot))
        tl.store(sc4 + c64[:, None] * 64 + (h * 16 + c16)[None, :], tl.dot(hn_prev, wvn_h_t, input_precision=PREC).to(dt_dot))

    w_fq = tl.load(WFq_ptr + c16[:, None] * 64 + c64[None, :]).to(dt_dot)
    qf_raw = tl.dot(hn_prev, tl.trans(w_fq), input_precision=PREC).to(tl.float32)
    qf_norm = tl.sqrt(tl.sum(qf_raw * qf_raw, axis=1) + 1e-8)
    qf = qf_raw / qf_norm[:, None]
    tl.store(scQF + c64[:, None] * 16 + c16[None, :], qf)
    tl.store(scQF + 2048 + c64, qf_norm)
    tl.debug_barrier()

    fp_hist = FPrevHist_ptr + (b * NB + blk) * (64 * 256)
    for t0 in range(0, 64, 4):
        offs_c = t0 + c4
        fp_t = tl.load(fp_hist + offs_c[:, None, None] * 256 + c16[None, :, None] * 16 + c16[None, None, :]).to(tl.float32)
        qf_t = tl.load(scQF + offs_c[:, None] * 16 + c16[None, :]).to(tl.float32)
        fr_t = tl.sum(fp_t * qf_t[:, None, :], axis=2)
        tl.store(scQF + 1024 + offs_c[:, None] * 16 + c16[None, :], fr_t)
    tl.debug_barrier()

    f_read = tl.load(scQF + 1024 + c64[:, None] * 16 + c16[None, :]).to(dt_dot)
    w_fout = tl.load(WFout_ptr + c64[:, None] * 16 + c16[None, :]).to(dt_dot)
    f_msg = tl.dot(f_read, tl.trans(w_fout), input_precision=PREC).to(dt_dot)
    tl.store(sc5 + c64[:, None] * 64 + c64[None, :], f_msg)


@triton.jit
def _cortex_bwd_tick_fwd_kernel(
    Inp_ptr, HPrevHist_ptr, HTickHist_ptr,
    Tau_ptr, Geom_ptr, ColNormW_ptr,
    WQ_ptr, WK_ptr, WVd_ptr, WVn_ptr,
    Scratch_ptr,
    B, blk, NB: tl.constexpr, ti: tl.constexpr, IS_BF16: tl.constexpr, PREC: tl.constexpr,
):
    b = tl.program_id(0)
    if b >= B:
        return

    c64 = tl.arange(0, 64)
    c16 = tl.arange(0, 16)
    dt_dot = tl.bfloat16 if IS_BF16 else tl.float32

    cn_w = tl.load(ColNormW_ptr + c64).to(tl.float32)

    sc_base = Scratch_ptr + b * (19 * 4096)
    sc0 = sc_base + 0 * 4096   # md -> m_drive
    sc1 = sc_base + 1 * 4096   # mn -> m_nmda
    sc2 = sc_base + 2 * 4096   # k_prev
    sc3 = sc_base + 3 * 4096   # vd_prev
    sc4 = sc_base + 4 * 4096   # vn_prev
    sc5 = sc_base + 5 * 4096   # f_msg
    scA = sc_base + 10 * 4096  # A_h for h=0..3 (4 slots: 10..13)
    scHI = sc_base + 16 * 4096 # h_in
    scAB = sc_base + 18 * 4096 # A_bar

    if ti == 0:
        h_in = tl.load(HTickHist_ptr + ((b * NB + blk) * 2 + 0) * 4096 + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
    else:
        inp_mask = c64[:, None] < 16
        inp_row = tl.load(Inp_ptr + (b * NB + blk) * 1024 + tl.minimum(c64[:, None], 15) * 64 + c64[None, :], mask=inp_mask, other=0.0).to(tl.float32)
        hp_tmp = tl.load(HPrevHist_ptr + (b * NB + blk) * 4096 + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
        h_in = hp_tmp + inp_row
    tl.store(scHI + c64[:, None] * 64 + c64[None, :], h_in)

    rms_c = tl.sqrt(tl.sum(h_in * h_in, axis=1) / 64.0 + 1e-5)
    hn_cur = ((h_in / rms_c[:, None]) * cn_w[None, :]).to(dt_dot)

    A_bar = tl.zeros((64, 64), dtype=tl.float32)

    for h in range(4):
        tau = tl.load(Tau_ptr + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
        one_m_tau = 1.0 - tau
        wq_h_t = tl.trans(tl.load(WQ_ptr + (h * 16 + c16)[:, None] * 64 + c64[None, :])).to(dt_dot)
        wk_h_t = tl.trans(tl.load(WK_ptr + (h * 16 + c16)[:, None] * 64 + c64[None, :])).to(dt_dot)
        wvd_h_t = tl.trans(tl.load(WVd_ptr + (h * 16 + c16)[:, None] * 64 + c64[None, :])).to(dt_dot)
        wvn_h_t = tl.trans(tl.load(WVn_ptr + (h * 16 + c16)[:, None] * 64 + c64[None, :])).to(dt_dot)

        q_h = tl.dot(hn_cur, wq_h_t, input_precision=PREC).to(dt_dot)
        k_cur_h = tl.dot(hn_cur, wk_h_t, input_precision=PREC).to(dt_dot)
        k_prev_h = tl.load(sc2 + c64[:, None] * 64 + (h * 16 + c16)[None, :]).to(dt_dot)

        geom_h = tl.load(Geom_ptr + h * 4096 + c64[:, None] * 64 + c64[None, :]).to(dt_dot).to(tl.float32)
        s_cur = tl.dot(q_h, tl.trans(k_cur_h), input_precision=PREC).to(tl.float32)
        s_prv = tl.dot(q_h, tl.trans(k_prev_h), input_precision=PREC).to(tl.float32)
        logits = (one_m_tau.to(dt_dot).to(tl.float32) * s_cur + tau.to(dt_dot).to(tl.float32) * s_prv) * 0.25 + geom_h
        l_max = tl.max(logits, axis=1)[:, None]
        e_l = tl.exp(logits - l_max)
        A_h = e_l / tl.sum(e_l, axis=1)[:, None]
        tl.store(scA + h * 4096 + c64[:, None] * 64 + c64[None, :], A_h)
        A_bar += 0.25 * A_h

        A_fast = (A_h * one_m_tau).to(dt_dot)
        A_slow = (A_h * tau).to(dt_dot)
        vd_cur_h = tl.dot(hn_cur, wvd_h_t, input_precision=PREC).to(dt_dot)
        vd_prev_h = tl.load(sc3 + c64[:, None] * 64 + (h * 16 + c16)[None, :]).to(dt_dot)
        md_h = tl.dot(A_fast, vd_cur_h, input_precision=PREC) + tl.dot(A_slow, vd_prev_h, input_precision=PREC)
        tl.store(sc0 + c64[:, None] * 64 + (h * 16 + c16)[None, :], md_h.to(dt_dot))

        vn_cur_h = tl.dot(hn_cur, wvn_h_t, input_precision=PREC).to(dt_dot)
        vn_prev_h = tl.load(sc4 + c64[:, None] * 64 + (h * 16 + c16)[None, :]).to(dt_dot)
        mn_h = tl.dot(A_fast, vn_cur_h, input_precision=PREC) + tl.dot(A_slow, vn_prev_h, input_precision=PREC)
        tl.store(sc1 + c64[:, None] * 64 + (h * 16 + c16)[None, :], mn_h.to(dt_dot))
    tl.debug_barrier()

    f_msg_l = tl.load(sc5 + c64[:, None] * 64 + c64[None, :]).to(dt_dot)
    m_drive = tl.load(sc0 + c64[:, None] * 64 + c64[None, :]).to(tl.float32) + tl.dot(A_bar.to(dt_dot), f_msg_l, input_precision=PREC).to(tl.float32)
    tl.store(sc0 + c64[:, None] * 64 + c64[None, :], m_drive)
    tl.store(scAB + c64[:, None] * 64 + c64[None, :], A_bar)


@triton.jit
def _cortex_bwd_tick_gate_kernel(
    I_ptr, GRoute_ptr, GLat_ptr,
    WNmda_ptr, BNmda_ptr, WGateH_ptr, WGateU_ptr, BGate_ptr,
    DH_ptr,
    DI_ptr, DGRoute_ptr, DGLat_ptr,
    DWNmda_ptr, DBNmda_ptr, DWGateH_ptr, DWGateU_ptr, DBGate_ptr,
    Scratch_ptr,
    B, ti: tl.constexpr, IS_BF16: tl.constexpr, PREC: tl.constexpr,
):
    b = tl.program_id(0)
    if b >= B:
        return

    c64 = tl.arange(0, 64)
    dt_dot = tl.bfloat16 if IS_BF16 else tl.float32

    g_route = tl.load(GRoute_ptr).to(tl.float32)
    g_lat = tl.load(GLat_ptr).to(tl.float32)

    dh_ptr_b = DH_ptr + b * 4096
    di_b = DI_ptr + b * 4096
    dwnmda_b = DWNmda_ptr + b * 4096
    dwgh_b = DWGateH_ptr + b * 4096
    dwgu_b = DWGateU_ptr + b * 4096

    sc_base = Scratch_ptr + b * (19 * 4096)
    sc0 = sc_base + 0 * 4096   # in: m_drive -> out: d_m_drive
    sc1 = sc_base + 1 * 4096   # in: m_nmda  -> out: d_m_nmda
    sc5 = sc_base + 5 * 4096   # f_msg
    sc9 = sc_base + 9 * 4096   # df_msg
    scDH = sc_base + 15 * 4096 # dh_in
    scHI = sc_base + 16 * 4096 # h_in
    scDA = sc_base + 17 * 4096 # d_A_bar
    scAB = sc_base + 18 * 4096 # A_bar

    m_drive = tl.load(sc0 + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
    m_nmda = tl.load(sc1 + c64[:, None] * 64 + c64[None, :]).to(dt_dot)
    A_bar = tl.load(scAB + c64[:, None] * 64 + c64[None, :]).to(tl.float32)

    w_nmda_t = tl.load(WNmda_ptr + c64[None, :] * 64 + c64[:, None]).to(dt_dot)
    b_nmda = tl.load(BNmda_ptr + c64).to(tl.float32)
    nmda_sig = tl.sigmoid(tl.dot(m_nmda, w_nmda_t, input_precision=PREC).to(tl.float32) + b_nmda[None, :])
    u = m_drive * nmda_sig

    m_norm = tl.sqrt(tl.sum(m_drive * m_drive, axis=1) + 1e-6)
    u_norm = tl.sqrt(tl.sum(u * u, axis=1) + 1e-6)
    route_shunt = tl.sum(A_bar * m_norm[None, :], axis=1)
    I_ij_fwd = tl.load(I_ptr + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
    lat_shunt = tl.sum(I_ij_fwd * u_norm[None, :], axis=1)
    u_rms = tl.sqrt(1e-6 + tl.sum(u * u, axis=1) / 64.0)
    shunt = 1.0 + g_route * route_shunt + g_lat * lat_shunt
    denom = u_rms * shunt
    u_hat = u / denom[:, None]

    h_in_l = tl.load(scHI + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
    b_gate = tl.load(BGate_ptr + c64).to(tl.float32)
    w_gh_t = tl.load(WGateH_ptr + c64[None, :] * 64 + c64[:, None]).to(dt_dot)
    g_pre = tl.dot(h_in_l.to(dt_dot), w_gh_t, input_precision=PREC).to(tl.float32) + b_gate[None, :]
    w_gu_t = tl.load(WGateU_ptr + c64[None, :] * 64 + c64[:, None]).to(dt_dot)
    g_pre = g_pre + tl.dot(u_hat.to(dt_dot), w_gu_t, input_precision=PREC).to(tl.float32)
    g = tl.sigmoid(g_pre)

    # 1) Gate backward
    dh = tl.load(dh_ptr_b + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
    dh_in = dh * (1.0 - g)
    d_u_hat = dh * g
    d_g_pre = (dh * (u_hat - h_in_l)) * g * (1.0 - g)
    tl.store(DBGate_ptr + b * 64 + c64, tl.load(DBGate_ptr + b * 64 + c64) + tl.sum(d_g_pre, axis=0))

    d_g_pre_dt = d_g_pre.to(dt_dot)
    d_g_pre_t = tl.trans(d_g_pre_dt)
    old_dwgh = tl.load(dwgh_b + c64[:, None] * 64 + c64[None, :])
    tl.store(dwgh_b + c64[:, None] * 64 + c64[None, :], old_dwgh + tl.dot(d_g_pre_t, h_in_l.to(dt_dot), input_precision=PREC).to(tl.float32))
    old_dwgu = tl.load(dwgu_b + c64[:, None] * 64 + c64[None, :])
    tl.store(dwgu_b + c64[:, None] * 64 + c64[None, :], old_dwgu + tl.dot(d_g_pre_t, u_hat.to(dt_dot), input_precision=PREC).to(tl.float32))

    w_gh = tl.load(WGateH_ptr + c64[:, None] * 64 + c64[None, :]).to(dt_dot)
    dh_in = dh_in + tl.dot(d_g_pre_dt, w_gh, input_precision=PREC).to(tl.float32)
    tl.store(scDH + c64[:, None] * 64 + c64[None, :], dh_in)
    w_gu = tl.load(WGateU_ptr + c64[:, None] * 64 + c64[None, :]).to(dt_dot)
    d_u_hat = d_u_hat + tl.dot(d_g_pre_dt, w_gu, input_precision=PREC).to(tl.float32)

    # 2) Normalization + Shunting backward
    d_u = d_u_hat / denom[:, None]
    d_denom = -tl.sum(d_u_hat * u_hat, axis=1) / denom
    d_u_rms = d_denom * shunt
    d_shunt = d_denom * u_rms

    d_u = d_u + (d_u_rms / (64.0 * u_rms))[:, None] * u
    tl.store(DGRoute_ptr + b, tl.load(DGRoute_ptr + b) + tl.sum(d_shunt * route_shunt, axis=0))
    tl.store(DGLat_ptr + b, tl.load(DGLat_ptr + b) + tl.sum(d_shunt * lat_shunt, axis=0))

    d_route_shunt = d_shunt * g_route
    d_lat_shunt = d_shunt * g_lat

    old_di = tl.load(di_b + c64[:, None] * 64 + c64[None, :])
    tl.store(di_b + c64[:, None] * 64 + c64[None, :], old_di + d_lat_shunt[:, None] * u_norm[None, :])
    I_ij_bwd = tl.load(I_ptr + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
    d_u_norm = tl.sum(d_lat_shunt[:, None] * I_ij_bwd, axis=0)
    d_u = d_u + (d_u_norm / u_norm)[:, None] * u

    d_A_bar = d_route_shunt[:, None] * m_norm[None, :]
    d_m_norm = tl.sum(d_route_shunt[:, None] * A_bar, axis=0)

    # 3) NMDA backward
    d_m_drive = d_u * nmda_sig + (d_m_norm / m_norm)[:, None] * m_drive
    d_nmda_pre = (d_u * m_drive) * nmda_sig * (1.0 - nmda_sig)
    tl.store(DBNmda_ptr + b * 64 + c64, tl.load(DBNmda_ptr + b * 64 + c64) + tl.sum(d_nmda_pre, axis=0))

    d_nmda_pre_dt = d_nmda_pre.to(dt_dot)
    old_dwnmda = tl.load(dwnmda_b + c64[:, None] * 64 + c64[None, :])
    tl.store(dwnmda_b + c64[:, None] * 64 + c64[None, :], old_dwnmda + tl.dot(tl.trans(d_nmda_pre_dt), m_nmda, input_precision=PREC).to(tl.float32))
    w_nmda_bwd = tl.load(WNmda_ptr + c64[:, None] * 64 + c64[None, :]).to(dt_dot)
    d_m_nmda = tl.dot(d_nmda_pre_dt, w_nmda_bwd, input_precision=PREC).to(tl.float32)

    # 4) Fast-weight message addition backward
    d_m_drive_dt = d_m_drive.to(dt_dot)
    f_msg_t = tl.load(sc5 + c64[None, :] * 64 + c64[:, None]).to(dt_dot)
    d_A_bar = d_A_bar + tl.dot(d_m_drive_dt, f_msg_t, input_precision=PREC).to(tl.float32)
    A_bar_t = tl.load(scAB + c64[None, :] * 64 + c64[:, None]).to(dt_dot)
    df_msg_tick = tl.dot(A_bar_t, d_m_drive_dt, input_precision=PREC).to(tl.float32)
    if ti == 0:
        tl.store(sc9 + c64[:, None] * 64 + c64[None, :], df_msg_tick)
    else:
        old_dfm = tl.load(sc9 + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
        tl.store(sc9 + c64[:, None] * 64 + c64[None, :], old_dfm + df_msg_tick)

    tl.store(sc0 + c64[:, None] * 64 + c64[None, :], d_m_drive)
    tl.store(sc1 + c64[:, None] * 64 + c64[None, :], d_m_nmda)
    tl.store(scDA + c64[:, None] * 64 + c64[None, :], d_A_bar)


@triton.jit
def _cortex_bwd_tick_attn_kernel(
    Tau_ptr, ColNormW_ptr,
    WQ_ptr, WK_ptr, WVd_ptr, WVn_ptr,
    DH_ptr,
    DTau_ptr, DGeom_ptr, DColNormW_ptr,
    DWQ_ptr, DWK_ptr, DWVd_ptr, DWVn_ptr,
    Scratch_ptr,
    B, ti: tl.constexpr, IS_BF16: tl.constexpr, PREC: tl.constexpr,
):
    b = tl.program_id(0)
    if b >= B:
        return

    c64 = tl.arange(0, 64)
    c16 = tl.arange(0, 16)
    dt_dot = tl.bfloat16 if IS_BF16 else tl.float32

    cn_w = tl.load(ColNormW_ptr + c64).to(tl.float32)

    dh_ptr_b = DH_ptr + b * 4096
    dtau_b = DTau_ptr + b * 4096
    dgeom_b = DGeom_ptr + b * (4 * 4096)
    dwq_b = DWQ_ptr + b * 4096
    dwk_b = DWK_ptr + b * 4096
    dwvd_b = DWVd_ptr + b * 4096
    dwvn_b = DWVn_ptr + b * 4096

    sc_base = Scratch_ptr + b * (19 * 4096)
    sc0 = sc_base + 0 * 4096   # d_m_drive
    sc1 = sc_base + 1 * 4096   # d_m_nmda
    sc2 = sc_base + 2 * 4096   # k_prev
    sc3 = sc_base + 3 * 4096   # vd_prev
    sc4 = sc_base + 4 * 4096   # vn_prev
    sc6 = sc_base + 6 * 4096   # dk_prev
    sc7 = sc_base + 7 * 4096   # dvd_prev
    sc8 = sc_base + 8 * 4096   # dvn_prev
    scA = sc_base + 10 * 4096  # A_h for h=0..3 (4 slots: 10..13)
    scDH = sc_base + 15 * 4096 # dh_in
    scHI = sc_base + 16 * 4096 # h_in
    scDA = sc_base + 17 * 4096 # d_A_bar

    h_in_l = tl.load(scHI + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
    rms_c = tl.sqrt(tl.sum(h_in_l * h_in_l, axis=1) / 64.0 + 1e-5)
    hn_cur = ((h_in_l / rms_c[:, None]) * cn_w[None, :]).to(dt_dot)

    # 5) 4-head attention backward
    d_hn_cur = tl.zeros((64, 64), dtype=tl.float32)

    for h in range(4):
        tau = tl.load(Tau_ptr + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
        one_m_tau = 1.0 - tau
        offs_h_t = (h * 16 + c16)[None, :] * 64 + c64[:, None]

        q_h = tl.dot(hn_cur, tl.load(WQ_ptr + offs_h_t).to(dt_dot), input_precision=PREC).to(dt_dot)
        k_cur_h = tl.dot(hn_cur, tl.load(WK_ptr + offs_h_t).to(dt_dot), input_precision=PREC).to(dt_dot)
        vd_cur_h = tl.dot(hn_cur, tl.load(WVd_ptr + offs_h_t).to(dt_dot), input_precision=PREC).to(dt_dot)
        vn_cur_h = tl.dot(hn_cur, tl.load(WVn_ptr + offs_h_t).to(dt_dot), input_precision=PREC).to(dt_dot)

        k_prev_h = tl.load(sc2 + c64[:, None] * 64 + (h * 16 + c16)[None, :]).to(dt_dot)
        vd_prev_h = tl.load(sc3 + c64[:, None] * 64 + (h * 16 + c16)[None, :]).to(dt_dot)
        vn_prev_h = tl.load(sc4 + c64[:, None] * 64 + (h * 16 + c16)[None, :]).to(dt_dot)

        A_h = tl.load(scA + h * 4096 + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
        A_fast = (A_h * one_m_tau).to(dt_dot)
        A_slow = (A_h * tau).to(dt_dot)

        d_md_h = tl.load(sc0 + c64[:, None] * 64 + (h * 16 + c16)[None, :]).to(dt_dot)
        d_mn_h = tl.load(sc1 + c64[:, None] * 64 + (h * 16 + c16)[None, :]).to(dt_dot)

        d_A_fast = tl.dot(d_md_h, tl.trans(vd_cur_h), input_precision=PREC).to(tl.float32)
        d_A_fast = d_A_fast + tl.dot(d_mn_h, tl.trans(vn_cur_h), input_precision=PREC).to(tl.float32)
        d_A_slow = tl.dot(d_md_h, tl.trans(vd_prev_h), input_precision=PREC).to(tl.float32)
        d_A_slow = d_A_slow + tl.dot(d_mn_h, tl.trans(vn_prev_h), input_precision=PREC).to(tl.float32)

        d_vd_cur_h = tl.dot(tl.trans(A_fast), d_md_h, input_precision=PREC).to(tl.float32)
        d_vd_prev_h = tl.dot(tl.trans(A_slow), d_md_h, input_precision=PREC).to(tl.float32)
        d_vn_cur_h = tl.dot(tl.trans(A_fast), d_mn_h, input_precision=PREC).to(tl.float32)
        d_vn_prev_h = tl.dot(tl.trans(A_slow), d_mn_h, input_precision=PREC).to(tl.float32)

        d_A_bar_l = tl.load(scDA + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
        d_A_h = 0.25 * d_A_bar_l + d_A_fast * one_m_tau + d_A_slow * tau
        dtau_h = A_h * (d_A_slow - d_A_fast)

        d_logits_h = A_h * (d_A_h - tl.sum(A_h * d_A_h, axis=1)[:, None])
        old_dgeom = tl.load(dgeom_b + h * 4096 + c64[:, None] * 64 + c64[None, :])
        tl.store(dgeom_b + h * 4096 + c64[:, None] * 64 + c64[None, :], old_dgeom + d_logits_h)

        s_cur = tl.dot(q_h, tl.trans(k_cur_h), input_precision=PREC).to(tl.float32)
        s_prv = tl.dot(q_h, tl.trans(k_prev_h), input_precision=PREC).to(tl.float32)
        d_s_scaled = d_logits_h * 0.25
        old_dtau = tl.load(dtau_b + c64[:, None] * 64 + c64[None, :])
        tl.store(dtau_b + c64[:, None] * 64 + c64[None, :], old_dtau + dtau_h + d_s_scaled * (s_prv - s_cur))

        d_s_cur = (d_s_scaled * one_m_tau).to(dt_dot)
        d_s_prv = (d_s_scaled * tau).to(dt_dot)
        d_q_h = tl.dot(d_s_cur, k_cur_h, input_precision=PREC).to(tl.float32)
        d_q_h = d_q_h + tl.dot(d_s_prv, k_prev_h, input_precision=PREC).to(tl.float32)
        d_k_cur_h = tl.dot(tl.trans(d_s_cur), q_h, input_precision=PREC).to(tl.float32)
        d_k_prev_h = tl.dot(tl.trans(d_s_prv), q_h, input_precision=PREC).to(tl.float32)

        if ti == 0:
            tl.store(sc6 + c64[:, None] * 64 + (h * 16 + c16)[None, :], d_k_prev_h)
            tl.store(sc7 + c64[:, None] * 64 + (h * 16 + c16)[None, :], d_vd_prev_h)
            tl.store(sc8 + c64[:, None] * 64 + (h * 16 + c16)[None, :], d_vn_prev_h)
        else:
            tl.store(sc6 + c64[:, None] * 64 + (h * 16 + c16)[None, :], tl.load(sc6 + c64[:, None] * 64 + (h * 16 + c16)[None, :]) + d_k_prev_h)
            tl.store(sc7 + c64[:, None] * 64 + (h * 16 + c16)[None, :], tl.load(sc7 + c64[:, None] * 64 + (h * 16 + c16)[None, :]) + d_vd_prev_h)
            tl.store(sc8 + c64[:, None] * 64 + (h * 16 + c16)[None, :], tl.load(sc8 + c64[:, None] * 64 + (h * 16 + c16)[None, :]) + d_vn_prev_h)

        offs_h = (h * 16 + c16)[:, None] * 64 + c64[None, :]
        d_q_dt = d_q_h.to(dt_dot)
        d_k_dt = d_k_cur_h.to(dt_dot)
        d_vd_dt = d_vd_cur_h.to(dt_dot)
        d_vn_dt = d_vn_cur_h.to(dt_dot)

        tl.store(dwq_b + offs_h, tl.load(dwq_b + offs_h) + tl.dot(tl.trans(d_q_dt), hn_cur, input_precision=PREC).to(tl.float32))
        tl.store(dwk_b + offs_h, tl.load(dwk_b + offs_h) + tl.dot(tl.trans(d_k_dt), hn_cur, input_precision=PREC).to(tl.float32))
        tl.store(dwvd_b + offs_h, tl.load(dwvd_b + offs_h) + tl.dot(tl.trans(d_vd_dt), hn_cur, input_precision=PREC).to(tl.float32))
        tl.store(dwvn_b + offs_h, tl.load(dwvn_b + offs_h) + tl.dot(tl.trans(d_vn_dt), hn_cur, input_precision=PREC).to(tl.float32))

        d_hn_cur += tl.dot(d_q_dt, tl.load(WQ_ptr + offs_h).to(dt_dot), input_precision=PREC).to(tl.float32)
        d_hn_cur += tl.dot(d_k_dt, tl.load(WK_ptr + offs_h).to(dt_dot), input_precision=PREC).to(tl.float32)
        d_hn_cur += tl.dot(d_vd_dt, tl.load(WVd_ptr + offs_h).to(dt_dot), input_precision=PREC).to(tl.float32)
        d_hn_cur += tl.dot(d_vn_dt, tl.load(WVn_ptr + offs_h).to(dt_dot), input_precision=PREC).to(tl.float32)

    # 6) RMSNorm backward for hn_cur
    x_hat_c = h_in_l / rms_c[:, None]
    tl.store(DColNormW_ptr + b * 64 + c64, tl.load(DColNormW_ptr + b * 64 + c64) + tl.sum(d_hn_cur * x_hat_c, axis=0))
    dx_norm_c = d_hn_cur * cn_w[None, :]
    dh_norm_c = (dx_norm_c - x_hat_c * (tl.sum(dx_norm_c * x_hat_c, axis=1) / 64.0)[:, None]) / rms_c[:, None]
    dh_next = tl.load(scDH + c64[:, None] * 64 + c64[None, :]).to(tl.float32) + dh_norm_c
    tl.store(dh_ptr_b + c64[:, None] * 64 + c64[None, :], dh_next)


@triton.jit
def _cortex_bwd_postblk_kernel(
    Rst_ptr, HPrevHist_ptr, FPrevHist_ptr,
    ColNormW_ptr, WK_ptr, WVd_ptr, WVn_ptr, WFq_ptr, WFout_ptr,
    DInp_ptr, DH_ptr, DFWork_ptr,
    DColNormW_ptr, DWK_ptr, DWVd_ptr, DWVn_ptr, DWFq_ptr, DWFout_ptr,
    Scratch_ptr,
    B, blk, NB: tl.constexpr, IS_BF16: tl.constexpr, PREC: tl.constexpr,
):
    b = tl.program_id(0)
    if b >= B:
        return

    c64 = tl.arange(0, 64)
    c16 = tl.arange(0, 16)
    c4 = tl.arange(0, 4)
    dt_dot = tl.bfloat16 if IS_BF16 else tl.float32

    dh_ptr_b = DH_ptr + b * 4096
    dF_work = DFWork_ptr + b * (64 * 256)
    dwk_b = DWK_ptr + b * 4096
    dwvd_b = DWVd_ptr + b * 4096
    dwvn_b = DWVn_ptr + b * 4096
    dwfq_b = DWFq_ptr + b * 1024
    dwfout_b = DWFout_ptr + b * 1024

    sc_base = Scratch_ptr + b * (19 * 4096)
    sc0 = sc_base + 0 * 4096
    sc1 = sc_base + 1 * 4096
    sc6 = sc_base + 6 * 4096   # dk_prev
    sc7 = sc_base + 7 * 4096   # dvd_prev
    sc8 = sc_base + 8 * 4096   # dvn_prev
    sc9 = sc_base + 9 * 4096   # df_msg
    scQF = sc_base + 14 * 4096 # qf [0:1024], f_read [1024:2048], qf_norm [2048:2112]

    # --- B3: Input grad, f_msg / F_prev grad, and prev-side projection grads ---
    dh = tl.load(dh_ptr_b + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
    inp_mask = c64[:, None] < 16
    tl.store(DInp_ptr + (b * NB + blk) * 1024 + tl.minimum(c64[:, None], 15) * 64 + c64[None, :], dh, mask=inp_mask)
    dh_prev = dh

    df_msg = tl.load(sc9 + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
    f_read = tl.load(scQF + 1024 + c64[:, None] * 16 + c16[None, :]).to(dt_dot)
    w_fout = tl.load(WFout_ptr + c64[:, None] * 16 + c16[None, :]).to(dt_dot)
    old_dwfout = tl.load(dwfout_b + c64[:, None] * 16 + c16[None, :])
    tl.store(dwfout_b + c64[:, None] * 16 + c16[None, :], old_dwfout + tl.dot(tl.trans(df_msg.to(dt_dot)), f_read, input_precision=PREC).to(tl.float32))
    d_f_read = tl.dot(df_msg.to(dt_dot), w_fout, input_precision=PREC).to(tl.float32)
    tl.store(sc0 + c64[:, None] * 16 + c16[None, :], d_f_read)
    tl.debug_barrier()

    fp_hist = FPrevHist_ptr + (b * NB + blk) * (64 * 256)
    for t0 in range(0, 64, 4):
        offs_c = t0 + c4
        fp_t = tl.load(fp_hist + offs_c[:, None, None] * 256 + c16[None, :, None] * 16 + c16[None, None, :]).to(tl.float32)
        dF_t = tl.load(dF_work + offs_c[:, None, None] * 256 + c16[None, :, None] * 16 + c16[None, None, :]).to(tl.float32)
        d_fr_t = tl.load(sc0 + offs_c[:, None] * 16 + c16[None, :]).to(tl.float32)
        qf_t = tl.load(scQF + offs_c[:, None] * 16 + c16[None, :]).to(tl.float32)
        dF_t = dF_t + d_fr_t[:, :, None] * qf_t[:, None, :]
        tl.store(dF_work + offs_c[:, None, None] * 256 + c16[None, :, None] * 16 + c16[None, None, :], dF_t)
        d_qf_t = tl.sum(fp_t * d_fr_t[:, :, None], axis=1)
        tl.store(sc1 + offs_c[:, None] * 16 + c16[None, :], d_qf_t)
    tl.debug_barrier()

    d_qf = tl.load(sc1 + c64[:, None] * 16 + c16[None, :]).to(tl.float32)
    qf = tl.load(scQF + c64[:, None] * 16 + c16[None, :]).to(tl.float32)
    qf_norm = tl.load(scQF + 2048 + c64).to(tl.float32)
    d_qf_raw = (d_qf - qf * tl.sum(d_qf * qf, axis=1)[:, None]) / qf_norm[:, None]

    cn_w = tl.load(ColNormW_ptr + c64).to(tl.float32)
    h_prev = tl.load(HPrevHist_ptr + (b * NB + blk) * 4096 + c64[:, None] * 64 + c64[None, :]).to(tl.float32)
    rms_p = tl.sqrt(tl.sum(h_prev * h_prev, axis=1) / 64.0 + 1e-5)
    hn_prev = ((h_prev / rms_p[:, None]) * cn_w[None, :]).to(dt_dot)

    w_fq = tl.load(WFq_ptr + c16[:, None] * 64 + c64[None, :]).to(dt_dot)
    old_dwfq = tl.load(dwfq_b + c16[:, None] * 64 + c64[None, :])
    tl.store(dwfq_b + c16[:, None] * 64 + c64[None, :], old_dwfq + tl.dot(tl.trans(d_qf_raw.to(dt_dot)), hn_prev, input_precision=PREC).to(tl.float32))
    d_hn_prev = tl.dot(d_qf_raw.to(dt_dot), w_fq, input_precision=PREC).to(tl.float32)

    for h in range(4):
        wk_h = tl.load(WK_ptr + (h * 16 + c16)[:, None] * 64 + c64[None, :]).to(dt_dot)
        wvd_h = tl.load(WVd_ptr + (h * 16 + c16)[:, None] * 64 + c64[None, :]).to(dt_dot)
        wvn_h = tl.load(WVn_ptr + (h * 16 + c16)[:, None] * 64 + c64[None, :]).to(dt_dot)
        dk_p = tl.load(sc6 + c64[:, None] * 64 + (h * 16 + c16)[None, :]).to(dt_dot)
        dvd_p = tl.load(sc7 + c64[:, None] * 64 + (h * 16 + c16)[None, :]).to(dt_dot)
        dvn_p = tl.load(sc8 + c64[:, None] * 64 + (h * 16 + c16)[None, :]).to(dt_dot)

        offs_h = (h * 16 + c16)[:, None] * 64 + c64[None, :]
        tl.store(dwk_b + offs_h, tl.load(dwk_b + offs_h) + tl.dot(tl.trans(dk_p), hn_prev, input_precision=PREC).to(tl.float32))
        tl.store(dwvd_b + offs_h, tl.load(dwvd_b + offs_h) + tl.dot(tl.trans(dvd_p), hn_prev, input_precision=PREC).to(tl.float32))
        tl.store(dwvn_b + offs_h, tl.load(dwvn_b + offs_h) + tl.dot(tl.trans(dvn_p), hn_prev, input_precision=PREC).to(tl.float32))

        d_hn_prev += tl.dot(dk_p, wk_h, input_precision=PREC).to(tl.float32)
        d_hn_prev += tl.dot(dvd_p, wvd_h, input_precision=PREC).to(tl.float32)
        d_hn_prev += tl.dot(dvn_p, wvn_h, input_precision=PREC).to(tl.float32)

    x_hat_p = h_prev / rms_p[:, None]
    tl.store(DColNormW_ptr + b * 64 + c64, tl.load(DColNormW_ptr + b * 64 + c64) + tl.sum(d_hn_prev * x_hat_p, axis=0))
    dx_norm_p = d_hn_prev * cn_w[None, :]
    dh_prev = dh_prev + (dx_norm_p - x_hat_p * (tl.sum(dx_norm_p * x_hat_p, axis=1) / 64.0)[:, None]) / rms_p[:, None]

    # Reset blocks zeroed h_prev/F_prev in fwd, so block gradient flow across rst.
    rst = tl.load(Rst_ptr + b * NB + blk) != 0
    if rst:
        tl.store(dh_ptr_b + c64[:, None] * 64 + c64[None, :], tl.zeros((64, 64), dtype=tl.float32))
        z4 = tl.zeros((4, 16, 16), dtype=tl.float32)
        for t0 in range(0, 64, 4):
            offs_c = t0 + c4
            tl.store(dF_work + offs_c[:, None, None] * 256 + c16[None, :, None] * 16 + c16[None, None, :], z4)
    else:
        tl.store(dh_ptr_b + c64[:, None] * 64 + c64[None, :], dh_prev)


class _TritonCortexScan(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        inp_blk, rst_blk, h0, F0,
        tau_ij, geom_bias, I_ij, g_route, g_lat,
        col_norm_w,
        w_q, w_k, w_vd, w_vn,
        w_nmda, b_nmda, w_gate, b_gate,
        w_fq, w_fout, w_fk, w_fv, w_fa, b_fa, w_fb, b_fb,
        is_bf16,
    ):
        B, NB, _, _ = inp_blk.shape
        dev = inp_blk.device
        geom_4d = geom_bias.dim() == 4
        geom_c = (geom_bias.squeeze(0) if geom_4d else geom_bias).contiguous()
        inp_c = inp_blk.contiguous()
        rst_i8 = rst_blk.to(torch.int8).contiguous()
        h0_c = h0.contiguous()
        F0_c = F0.contiguous()
        tau_c = tau_ij.contiguous()
        I_c = I_ij.contiguous()
        g_route_c = g_route.contiguous()
        g_lat_c = g_lat.contiguous()

        cn_w_c = col_norm_w.contiguous()
        wq_c = w_q.contiguous()
        wk_c = w_k.contiguous()
        wvd_c = w_vd.contiguous()
        wvn_c = w_vn.contiguous()
        wnmda_c = w_nmda.contiguous()
        bnmda_c = b_nmda.contiguous()
        wgh_c = w_gate[:, :64].contiguous()
        wgu_c = w_gate[:, 64:].contiguous()
        bgate_c = b_gate.contiguous()
        wfq_c = w_fq.contiguous()
        wfout_c = w_fout.contiguous()
        wfk_c = w_fk.contiguous()
        wfv_c = w_fv.contiguous()
        wfa_c = w_fa.squeeze(0).contiguous()
        bfa_c = b_fa.squeeze(0).contiguous()
        wfb_c = w_fb.squeeze(0).contiguous()
        bfb_c = b_fb.squeeze(0).contiguous()

        outs_R = torch.empty((B, NB, 1024), device=dev, dtype=torch.float32)
        h_fin = torch.empty((B, 64, 64), device=dev, dtype=torch.float32)
        F_fin = torch.empty((B, 64, 16, 16), device=dev, dtype=torch.float32)
        h_hist = torch.empty((B, NB, 64, 64), device=dev, dtype=torch.float32)
        F_hist = torch.empty((B, NB, 64, 16, 16), device=dev, dtype=torch.float32)
        ht_hist = torch.empty((B, NB, 2, 64, 64), device=dev, dtype=torch.float32)
        scratch = torch.empty((B, 6, 64, 64), device=dev, dtype=torch.float32)

        prec = "tf32" if is_bf16 else "ieee"
        _cortex_fwd_kernel[(B,)](
            inp_c, rst_i8, h0_c, F0_c,
            tau_c, geom_c, I_c, g_route_c, g_lat_c,
            cn_w_c,
            wq_c, wk_c, wvd_c, wvn_c,
            wnmda_c, bnmda_c, wgh_c, wgu_c, bgate_c,
            wfq_c, wfout_c, wfk_c, wfv_c, wfa_c, bfa_c, wfb_c, bfb_c,
            outs_R, h_fin, F_fin, h_hist, F_hist, ht_hist, scratch,
            B, NB=NB, IS_BF16=is_bf16, PREC=prec, num_warps=4, num_stages=1,
        )

        ctx.save_for_backward(
            inp_c, rst_i8, h_hist, F_hist, ht_hist,
            tau_c, geom_c, I_c, g_route_c, g_lat_c,
            cn_w_c,
            wq_c, wk_c, wvd_c, wvn_c,
            wnmda_c, bnmda_c, wgh_c, wgu_c, bgate_c,
            wfq_c, wfout_c, wfk_c, wfv_c, wfa_c, bfa_c, wfb_c, bfb_c,
        )
        ctx.meta = (
            B, NB, is_bf16, geom_4d,
            inp_blk.dtype, h0.dtype, F0.dtype,
            tau_ij.dtype, geom_bias.dtype, I_ij.dtype, g_route.dtype, g_lat.dtype,
            col_norm_w.dtype, w_q.dtype, w_gate.dtype, w_fa.shape, b_fa.shape,
        )
        return outs_R, h_fin, F_fin

    @staticmethod
    def backward(ctx, d_outs_R, d_h_fin, d_F_fin):
        (
            inp_c, rst_i8, h_hist, F_hist, ht_hist,
            tau_c, geom_c, I_c, g_route_c, g_lat_c,
            cn_w_c,
            wq_c, wk_c, wvd_c, wvn_c,
            wnmda_c, bnmda_c, wgh_c, wgu_c, bgate_c,
            wfq_c, wfout_c, wfk_c, wfv_c, wfa_c, bfa_c, wfb_c, bfb_c,
        ) = ctx.saved_tensors
        (
            B, NB, is_bf16, geom_4d,
            dt_inp, dt_h0, dt_F0,
            dt_tau, dt_geom, dt_I, dt_gr, dt_gl,
            dt_cn, dt_w, dt_wg, shp_wfa, shp_bfa,
        ) = ctx.meta
        dev = inp_c.device

        d_outs_c = torch.zeros((B, NB, 1024), device=dev, dtype=torch.float32) if d_outs_R is None else d_outs_R.float().contiguous()
        d_h_fin_c = torch.zeros((B, 64, 64), device=dev, dtype=torch.float32) if d_h_fin is None else d_h_fin.float().contiguous()
        d_F_fin_c = torch.zeros((B, 64, 16, 16), device=dev, dtype=torch.float32) if d_F_fin is None else d_F_fin.float().contiguous()

        d_inp = torch.empty((B, NB, 16, 64), device=dev, dtype=torch.float32)
        d_h0 = d_h_fin_c.clone()
        d_F0 = d_F_fin_c.clone()

        # Per-batch weight grad buffers to avoid global atomics (zero-initialized).
        d_tau_b = torch.zeros((B, 64, 64), device=dev, dtype=torch.float32)
        d_geom_b = torch.zeros((B, 4, 64, 64), device=dev, dtype=torch.float32)
        d_I_b = torch.zeros((B, 64, 64), device=dev, dtype=torch.float32)
        d_gr_b = torch.zeros((B,), device=dev, dtype=torch.float32)
        d_gl_b = torch.zeros((B,), device=dev, dtype=torch.float32)
        d_cn_b = torch.zeros((B, 64), device=dev, dtype=torch.float32)

        d_wq_b = torch.zeros((B, 64, 64), device=dev, dtype=torch.float32)
        d_wk_b = torch.zeros((B, 64, 64), device=dev, dtype=torch.float32)
        d_wvd_b = torch.zeros((B, 64, 64), device=dev, dtype=torch.float32)
        d_wvn_b = torch.zeros((B, 64, 64), device=dev, dtype=torch.float32)
        d_wnmda_b = torch.zeros((B, 64, 64), device=dev, dtype=torch.float32)
        d_bnmda_b = torch.zeros((B, 64), device=dev, dtype=torch.float32)
        d_wgh_b = torch.zeros((B, 64, 64), device=dev, dtype=torch.float32)
        d_wgu_b = torch.zeros((B, 64, 64), device=dev, dtype=torch.float32)
        d_bgate_b = torch.zeros((B, 64), device=dev, dtype=torch.float32)
        d_wfq_b = torch.zeros((B, 16, 64), device=dev, dtype=torch.float32)
        d_wfout_b = torch.zeros((B, 64, 16), device=dev, dtype=torch.float32)
        d_wfk_b = torch.zeros((B, 16, 64), device=dev, dtype=torch.float32)
        d_wfv_b = torch.zeros((B, 16, 64), device=dev, dtype=torch.float32)
        d_wfa_b = torch.zeros((B, 64), device=dev, dtype=torch.float32)
        d_bfa_b = torch.zeros((B,), device=dev, dtype=torch.float32)
        d_wfb_b = torch.zeros((B, 64), device=dev, dtype=torch.float32)
        d_bfb_b = torch.zeros((B,), device=dev, dtype=torch.float32)

        scratch = torch.empty((B, 19, 64, 64), device=dev, dtype=torch.float32)
        prec = "tf32" if is_bf16 else "ieee"

        grid = (B,)
        for blk in range(NB - 1, -1, -1):
            _cortex_bwd_fupd_kernel[grid](
                ht_hist, F_hist,
                wfk_c, wfv_c, wfa_c, bfa_c, wfb_c, bfb_c,
                d_outs_c, d_h0, d_F0,
                d_wfk_b, d_wfv_b, d_wfa_b, d_bfa_b, d_wfb_b, d_bfb_b,
                scratch,
                B, blk, NB=NB, IS_BF16=is_bf16, PREC=prec, num_warps=4, num_stages=1,
            )
            _cortex_bwd_prevprep_kernel[grid](
                h_hist, F_hist,
                cn_w_c, wk_c, wvd_c, wvn_c, wfq_c, wfout_c,
                scratch,
                B, blk, NB=NB, IS_BF16=is_bf16, PREC=prec, num_warps=4, num_stages=1,
            )
            for ti in (0, 1):
                _cortex_bwd_tick_fwd_kernel[grid](
                    inp_c, h_hist, ht_hist,
                    tau_c, geom_c, cn_w_c,
                    wq_c, wk_c, wvd_c, wvn_c,
                    scratch,
                    B, blk, NB=NB, ti=ti, IS_BF16=is_bf16, PREC=prec, num_warps=4, num_stages=1,
                )
                _cortex_bwd_tick_gate_kernel[grid](
                    I_c, g_route_c, g_lat_c,
                    wnmda_c, bnmda_c, wgh_c, wgu_c, bgate_c,
                    d_h0,
                    d_I_b, d_gr_b, d_gl_b,
                    d_wnmda_b, d_bnmda_b, d_wgh_b, d_wgu_b, d_bgate_b,
                    scratch,
                    B, ti=ti, IS_BF16=is_bf16, PREC=prec, num_warps=4, num_stages=1,
                )
                _cortex_bwd_tick_attn_kernel[grid](
                    tau_c, cn_w_c,
                    wq_c, wk_c, wvd_c, wvn_c,
                    d_h0,
                    d_tau_b, d_geom_b, d_cn_b,
                    d_wq_b, d_wk_b, d_wvd_b, d_wvn_b,
                    scratch,
                    B, ti=ti, IS_BF16=is_bf16, PREC=prec, num_warps=4, num_stages=1,
                )
            _cortex_bwd_postblk_kernel[grid](
                rst_i8, h_hist, F_hist,
                cn_w_c, wk_c, wvd_c, wvn_c, wfq_c, wfout_c,
                d_inp, d_h0, d_F0,
                d_cn_b, d_wk_b, d_wvd_b, d_wvn_b, d_wfq_b, d_wfout_b,
                scratch,
                B, blk, NB=NB, IS_BF16=is_bf16, PREC=prec, num_warps=4, num_stages=1,
            )

        d_geom = d_geom_b.sum(0)
        if geom_4d:
            d_geom = d_geom.unsqueeze(0)
        d_w_gate = torch.cat([d_wgh_b.sum(0), d_wgu_b.sum(0)], dim=-1)

        return (
            d_inp.to(dt_inp), None, d_h0.to(dt_h0), d_F0.to(dt_F0),
            d_tau_b.sum(0).to(dt_tau), d_geom.to(dt_geom), d_I_b.sum(0).to(dt_I),
            d_gr_b.sum(0).to(dt_gr), d_gl_b.sum(0).to(dt_gl),
            d_cn_b.sum(0).to(dt_cn),
            d_wq_b.sum(0).to(dt_w), d_wk_b.sum(0).to(dt_w), d_wvd_b.sum(0).to(dt_w), d_wvn_b.sum(0).to(dt_w),
            d_wnmda_b.sum(0).to(dt_w), d_bnmda_b.sum(0).to(dt_w), d_w_gate.to(dt_wg), d_bgate_b.sum(0).to(dt_wg),
            d_wfq_b.sum(0).to(dt_w), d_wfout_b.sum(0).to(dt_w),
            d_wfk_b.sum(0).to(dt_w), d_wfv_b.sum(0).to(dt_w),
            d_wfa_b.sum(0).reshape(shp_wfa).to(dt_w), d_bfa_b.sum(0).reshape(shp_bfa).to(dt_w),
            d_wfb_b.sum(0).reshape(shp_wfa).to(dt_w), d_bfb_b.sum(0).reshape(shp_bfa).to(dt_w),
            None,
        )


def triton_cortex_scan(cortex, inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat):
    """Drop-in autograd replacement for ParallelBlockCortex._scan_impl."""
    is_bf16 = (torch.bfloat16 if torch.is_autocast_enabled("cuda") else cortex.k_proj.weight.dtype) == torch.bfloat16
    return _TritonCortexScan.apply(
        inp_blk, rst_blk, h_prev, F_prev,
        tau_ij, geom_bias, I_ij, g_route, g_lat,
        cortex.col_norm.weight,
        cortex.q_proj.weight, cortex.k_proj.weight, cortex.v_drive_proj.weight, cortex.v_nmda_proj.weight,
        cortex.w_nmda.weight, cortex.w_nmda.bias, cortex.gate_proj.weight, cortex.gate_proj.bias,
        cortex.fq_proj.weight, cortex.f_out_proj.weight,
        cortex.fk_proj.weight, cortex.fv_proj.weight,
        cortex.fa_proj.weight, cortex.fa_proj.bias,
        cortex.fb_proj.weight, cortex.fb_proj.bias,
        is_bf16,
    )
