#!/usr/bin/env python3
"""exp_speed/fast_cortex_fwd.py — Single-launch fused Triton forward kernel for ParallelBlockCortex.

Key trick: Every head slice (H=4, DH=16) stays as a flat 2D [64, 16] tile (exact Tensor-Core
tl.dot shape!). Zero reshape/cat/permute inside the kernel. Iterating over heads with `for hh`
keeps only ONE head's [64, 64] attention matrix live at a time -> tiny SMEM (<32KB!).
Entire NB=32 block loop (k_ticks=2) executes in ONE kernel launch per chunk (grid=(B,)).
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
def _cortex_scan_fwd_kernel(
    # Inputs
    INP_ptr, RST_ptr, H_IN_ptr, F_IN_ptr,
    TAU_ptr, GEOM_ptr, I_ptr,
    G_ROUTE_ptr, G_LAT_ptr,
    CN_W_ptr,
    # Weights (transposed [in, out] contiguous slices per head)
    WQ_ptr, WK_ptr, WVD_ptr, WVN_ptr,          # each [H, D, DH]
    WNMDA_ptr, BNMDA_ptr,                      # [H, DH, D], [D]
    WGH_ptr, WGU_ptr, BG_ptr,                  # [D, D], [H, DH, D], [D]
    WFQ_ptr, WFOUT_ptr,                        # [D, DF], [DF, D]
    WFK_ptr, WFV_ptr, WFA_ptr, BFA_ptr, WFB_ptr, BFB_ptr,
    # Outputs
    OUT_ptr, H_OUT_ptr, F_OUT_ptr,
    # Constexpr dims
    NB: tl.constexpr,
    N: tl.constexpr,        # 64
    D: tl.constexpr,        # 64
    DH: tl.constexpr,       # 16
    DF: tl.constexpr,       # 16
    KTICKS: tl.constexpr,   # 2
    EPS: tl.constexpr,
    INV_SQRT_DH: tl.constexpr,
    INV_D: tl.constexpr,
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

    # Initial h [64, 64] stays in registers across ALL NB blocks
    h_prev = tl.load(H_IN_ptr + b * N * D + idx_nd).to(tl.float32)

    # Copy F_IN -> F_OUT workspace [N, DF, DF] per batch item (4MB total across B=64 -> hot in L2)
    f_in_base = F_IN_ptr + b * N * DF * DF
    f_out_base = F_OUT_ptr + b * N * DF * DF
    for ni in range(N):
        tl.store(f_out_base + ni * DF * DF + idx_dff, tl.load(f_in_base + ni * DF * DF + idx_dff))

    # Load small F-side vectors
    w_fa = tl.load(WFA_ptr + offs_d).to(tl.float32)
    w_fb = tl.load(WFB_ptr + offs_d).to(tl.float32)

    for blk in range(NB):
        rst = tl.load(RST_ptr + b * NB + blk)
        rst_b = rst != 0
        h_prev = tl.where(rst_b, 0.0, h_prev)

        # h_cur = h_prev + padded inp_blk[16, 64]
        is_inp = offs_n[:, None] < 16
        inp_val = tl.load(INP_ptr + (b * NB + blk) * 16 * D + idx_nd, mask=is_inp, other=0.0).to(tl.float32)
        h_cur = h_prev + inp_val

        # hn_prev [64, 64] bf16
        rms_p = tl.rsqrt(tl.sum(h_prev * h_prev, axis=1, keep_dims=True) * INV_D + EPS)
        hn_prev = (h_prev * rms_p * cn_w[None, :]).to(tl.bfloat16)

        # qf = safe_l2_norm(hn_prev @ w_fq) [64, 16]
        w_fq = tl.load(WFQ_ptr + idx_ddf).to(tl.bfloat16)
        qf = tl.dot(hn_prev, w_fq).to(tl.float32)
        qf = qf * tl.rsqrt(tl.maximum(tl.sum(qf * qf, axis=1, keep_dims=True), 1e-16))

        # f_msg_raw = einsum("nij,nj->ni", F_prev, qf)  [64, 16]
        f_msg_raw = tl.zeros((N, DF), dtype=tl.float32)
        for j in range(DF):
            qj = tl.load(f_out_base + offs_n[:, None] * (DF * DF) + offs_df[None, :] * DF + j).to(tl.float32)
            qj = tl.where(rst_b, 0.0, qj)
            if rst_b:
                tl.store(f_out_base + offs_n[:, None] * (DF * DF) + offs_df[None, :] * DF + j, qj)
            q_col = tl.sum(tl.where(offs_df[None, :] == j, qf, 0.0), axis=1, keep_dims=True)
            f_msg_raw += qj * q_col
        w_fout = tl.load(WFOUT_ptr + idx_dfd).to(tl.bfloat16)
        f_msg = tl.dot(f_msg_raw.to(tl.bfloat16), w_fout).to(tl.bfloat16)  # [64, 64] bf16

        tau = tl.load(TAU_ptr + idx_nn).to(tl.float32)
        one_m_tau = 1.0 - tau

        for _tick in range(KTICKS):
            rms_c = tl.rsqrt(tl.sum(h_cur * h_cur, axis=1, keep_dims=True) * INV_D + EPS)
            hn_cur = (h_cur * rms_c * cn_w[None, :]).to(tl.bfloat16)

            A_bar = tl.zeros((N, N), dtype=tl.float32)
            nmda_acc = tl.zeros((N, D), dtype=tl.float32)
            m_drive = tl.zeros((N, D), dtype=tl.float32)

            # Loop over 4 heads: keeps ONLY 1 head's [64, 64] attention matrix live!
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
            route_t = tl.dot(A_bar_bf, tl.broadcast_to(m_norm.to(tl.bfloat16), (N, DH)))
            lat_t = tl.dot(I_ij, tl.broadcast_to(u_norm.to(tl.bfloat16), (N, DH)))
            route_col = tl.sum(route_t.to(tl.float32), axis=1, keep_dims=True) * (1.0 / DH)
            lat_col = tl.sum(lat_t.to(tl.float32), axis=1, keep_dims=True) * (1.0 / DH)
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

        # Fast-weight update F_cur = af * F_prev + bf * (vf - F_dec @ kf) @ kf^T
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
            Fnew = af * Fj + err * k_col
            tl.store(f_out_base + offs_n[:, None] * (DF * DF) + offs_df[None, :] * DF + j, Fnew)

        h_prev = h_cur
        is_out = offs_n[:, None] >= 48
        tl.store(OUT_ptr + (b * NB + blk) * 16 * D + (offs_n[:, None] - 48) * D + offs_d[None, :], h_cur, mask=is_out)

    tl.store(H_OUT_ptr + b * N * D + idx_nd, h_prev)


def pack_weights(cort):
    H, D, DH, DF = cort.n_heads, cort.d_c, cort.d_h, cort.d_f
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


def run_triton_fwd(inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat, cn_w, weights, num_warps=4):
    B, NB, _, D = inp_blk.shape
    N = h_prev.shape[1]
    DF = F_prev.shape[-1]
    out = torch.empty(B, NB, 16 * D, device=inp_blk.device, dtype=torch.float32)
    h_out = torch.empty_like(h_prev)
    F_out = torch.empty_like(F_prev)
    wq, wk, wvd, wvn, wnmda, bnmda, wgh, wgu, bg, wfq, wfout, wfk, wfv, wfa, bfa, wfb, bfb = weights
    _cortex_scan_fwd_kernel[(B,)](
        inp_blk.contiguous(), rst_blk.to(torch.int8).contiguous(), h_prev.contiguous(), F_prev.contiguous(),
        tau_ij.contiguous(), geom_bias.contiguous(), I_ij.contiguous(),
        g_route.contiguous(), g_lat.contiguous(), cn_w.contiguous(),
        wq, wk, wvd, wvn, wnmda, bnmda, wgh, wgu, bg, wfq, wfout, wfk, wfv, wfa, bfa, wfb, bfb,
        out, h_out, F_out,
        NB=NB, N=N, D=D, DH=16, DF=DF, KTICKS=2,
        EPS=1e-5, INV_SQRT_DH=1.0 / math.sqrt(16.0), INV_D=1.0 / D,
        num_warps=num_warps, num_stages=1,
    )
    return out, h_out, F_out


def main():
    from nicefish_g2_5 import ParallelBlockCortex
    device = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    torch.manual_seed(42)
    cort = ParallelBlockCortex().to(device)
    B, NB, N, D, DF = 64, 32, 64, 64, 16
    inp_blk = torch.randn(B, NB, 16, D, device=device, dtype=torch.float32)
    rst_blk = (torch.rand(B, NB, device=device) < 0.03)
    h_prev = torch.randn(B, N, D, device=device, dtype=torch.float32) * 0.1
    F_prev = torch.randn(B, N, DF, DF, device=device, dtype=torch.float32) * 0.05

    with torch.no_grad():
        p, d_ij, B_ij, tau_ij, I_ij, _ = cort.precompute_geometry()
        s_pen = F.softplus(cort.s_dist).view(1, cort.n_heads, 1, 1)
        geom_bias = -s_pen * d_ij.view(1, 1, N, N) + B_ij.view(1, 1, N, N)
        g_route = F.softplus(cort.gamma_route)
        g_lat = F.softplus(cort.gamma_lat)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            o0, h0, f0 = cort._scan_impl(inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat)

        weights = pack_weights(cort)
        for nw in (4, 8):
            o1, h1, f1 = run_triton_fwd(inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat, cort.col_norm.weight, weights, num_warps=nw)
            torch.cuda.synchronize()
            co = F.cosine_similarity(o0.float().flatten(), o1.float().flatten(), dim=0).item()
            ch = F.cosine_similarity(h0.float().flatten(), h1.float().flatten(), dim=0).item()
            cf = F.cosine_similarity(f0.float().flatten(), f1.float().flatten(), dim=0).item()
            mo = (o0.float() - o1.float()).abs().max().item()

            for _ in range(3):
                run_triton_fwd(inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat, cort.col_norm.weight, weights, num_warps=nw)
            torch.cuda.synchronize()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(20):
                run_triton_fwd(inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat, cort.col_norm.weight, weights, num_warps=nw)
            e.record()
            torch.cuda.synchronize()
            ms = s.elapsed_time(e) / 20.0
            print(f"  TRITON nw={nw}: fwd={ms:5.2f} ms/chunk | 4-chunk-fwd={ms*4:6.2f} ms/step | out_cos={co:.6f} max_d={mo:.2e} | h_cos={ch:.6f} | F_cos={cf:.6f}", flush=True)

        c_v0 = torch.compile(cort._scan_impl, fullgraph=True)
        for _ in range(2):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                c_v0(inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(10):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                c_v0(inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat)
        e.record()
        torch.cuda.synchronize()
        ms0 = s.elapsed_time(e) / 10.0
        print(f"  ORIG compiled: fwd={ms0:5.2f} ms/chunk | 4-chunk-fwd={ms0*4:6.2f} ms/step", flush=True)
    print("FAST_CORTEX_FWD_OK", flush=True)


if __name__ == "__main__":
    main()
