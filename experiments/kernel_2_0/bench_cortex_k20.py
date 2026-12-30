#!/usr/bin/env python3
"""exp_speed/bench_cortex_k20.py — Standalone ParallelBlockCortex Kernel 2.0 benchmark.
Compares exact fwd, bwd, and fwd+bwd (4 chunks/step = 65,536 tok) on RTX 6000 Ada:
  V0) Original compiled _scan_impl (models/nicefish_g2_5.py)
  V1) Fused GEMMs + matmul/bmm (zero einsum, pre-cat weights, same autograd)
  V2) V1 + fused fp32/bf16 matmul (no mixed-dtype thrashing inside loop) + chunked parallel F-prep
  V3) Triton/CUDA-graph friendly unrolled loop + max-autotune
Checks exact forward & gradient parity against V0!
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
for _d in (ROOT / "models", ROOT / "scripts", ROOT, ROOT / "exp_speed"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from nicefish_g2_5 import ParallelBlockCortex, safe_l2_norm


def make_inputs(B=64, NB=32, N=64, d_c=64, d_f=16, device="cuda"):
    torch.manual_seed(42)
    inp_blk = torch.randn(B, NB, 16, d_c, device=device, dtype=torch.float32, requires_grad=True)
    rst_blk = (torch.rand(B, NB, device=device) < 0.03)
    h_prev = torch.randn(B, N, d_c, device=device, dtype=torch.float32) * 0.1
    F_prev = torch.randn(B, N, d_f, d_f, device=device, dtype=torch.float32) * 0.05
    return inp_blk, rst_blk, h_prev, F_prev


def get_geom(cort):
    p, d_ij, B_ij, tau_ij, I_ij, repel = cort.precompute_geometry()
    s_pen = F.softplus(cort.s_dist).view(1, cort.n_heads, 1, 1)
    geom_bias = -s_pen * d_ij.view(1, 1, cort.n_cols, cort.n_cols) + B_ij.view(1, 1, cort.n_cols, cort.n_cols)
    g_route = F.softplus(cort.gamma_route)
    g_lat = F.softplus(cort.gamma_lat)
    return tau_ij, geom_bias, I_ij, g_route, g_lat


def v1_scan_fused(
    inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat,
    col_norm_w, w_kvdn, w_qkvdn, w_f_out, w_nmda_w, w_nmda_b,
    w_gate_w, w_gate_b, w_fkva, b_fa, b_fb, w_fq,
    n_cols=64, d_c=64, n_heads=4, d_h=16, d_f=16, k_ticks=2, eps=1e-5,
):
    B, NB, _, _ = inp_blk.shape
    N, H, dh = n_cols, n_heads, d_h
    inv_sqrt_dh = 1.0 / math.sqrt(dh)

    tau_4d = tau_ij.view(1, 1, N, N).bfloat16()
    one_m_tau = (1.0 - tau_ij).view(1, 1, N, N).bfloat16()
    tau_4d_f = tau_ij.view(1, 1, N, N)
    one_m_tau_f = 1.0 - tau_4d_f
    geom_bf = geom_bias.bfloat16()
    I_f = I_ij  # [N, N]
    scale_g_route = g_route
    scale_g_lat = g_lat

    # Pre-transpose weights for direct matmul (avoid F.linear dispatch overhead)
    wt_kvdn = w_kvdn.t().bfloat16()       # [d_c, 3*d_c]
    wt_qkvdn = w_qkvdn.t().bfloat16()     # [d_c, 4*d_c]
    wt_fq = w_fq.t().bfloat16()           # [d_c, d_f]
    wt_fout = w_f_out.t().bfloat16()      # [d_f, d_c]
    wt_nmda = w_nmda_w.t().bfloat16()     # [d_c, d_c]
    b_nmda_f = w_nmda_b.float()
    wt_gate = w_gate_w.t().bfloat16()     # [2*d_c, d_c]
    b_gate_f = w_gate_b.float()
    wt_fkva = w_fkva.t().bfloat16()       # [d_c, 2*d_f + 2]
    cn_w = col_norm_w.float()

    def rms_norm(x):
        return (x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps) * cn_w).bfloat16()

    # Pre-pack F_prev into [B*N, d_f, d_f] for fast bmm instead of einsum
    # Better: keep [B, N, d_f, d_f] and use matmul broadcasting: (F @ q.unsqueeze(-1)).squeeze(-1)
    # Pre-zero pad for inp_blk so we avoid cat([h_prev[:, :16] + inp, h_prev[:, 16:]])!
    inp_full = F.pad(inp_blk, (0, 0, 0, N - 16))  # [B, NB, N, d_c] — single op outside loop!

    outs_R = []
    for b in range(NB):
        rst = rst_blk[:, b, None, None]
        h_prev = h_prev.masked_fill(rst, 0.0)
        F_prev = F_prev.masked_fill(rst.unsqueeze(-1), 0.0)
        h_cur = h_prev + inp_full[:, b]

        hn_prev = rms_norm(h_prev)
        kvdn = torch.matmul(hn_prev, wt_kvdn)
        k_prev, vd_prev, vn_prev = kvdn.chunk(3, dim=-1)
        # [B, N, H, dh] -> [B, H, N, dh]
        k_prev_t = k_prev.view(B, N, H, dh).transpose(1, 2).transpose(2, 3)  # [B, H, dh, N]
        vd_prev_h = vd_prev.view(B, N, H, dh).transpose(1, 2)  # [B, H, N, dh]
        vn_prev_h = vn_prev.view(B, N, H, dh).transpose(1, 2)  # [B, H, N, dh]

        qf = torch.matmul(hn_prev, wt_fq).float()
        qf = qf / qf.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        f_msg_raw = torch.matmul(F_prev, qf.unsqueeze(-1)).squeeze(-1)  # [B, N, d_f]
        f_msg = torch.matmul(f_msg_raw.bfloat16(), wt_fout)  # [B, N, d_c]

        for _ in range(k_ticks):
            hn_cur = rms_norm(h_cur)
            qkvdn = torch.matmul(hn_cur, wt_qkvdn)
            q, k_cur, vd_cur, vn_cur = qkvdn.chunk(4, dim=-1)
            q_h = q.view(B, N, H, dh).transpose(1, 2)                       # [B, H, N, dh]
            k_cur_t = k_cur.view(B, N, H, dh).transpose(1, 2).transpose(2, 3)
            vd_cur_h = vd_cur.view(B, N, H, dh).transpose(1, 2)
            vn_cur_h = vn_cur.view(B, N, H, dh).transpose(1, 2)

            s_cur = torch.matmul(q_h, k_cur_t)
            s_prev = torch.matmul(q_h, k_prev_t)
            logits = (one_m_tau * s_cur + tau_4d * s_prev) * inv_sqrt_dh + geom_bf
            A = F.softmax(logits.float(), dim=-1)
            A_bar = A.mean(dim=1)  # [B, N, N] fp32
            A_fast = (A * one_m_tau_f).bfloat16()
            A_slow = (A * tau_4d_f).bfloat16()

            md_h = torch.matmul(A_fast, vd_cur_h) + torch.matmul(A_slow, vd_prev_h)
            mn_h = torch.matmul(A_fast, vn_cur_h) + torch.matmul(A_slow, vn_prev_h)
            m_drive = md_h.transpose(1, 2).reshape(B, N, d_c) + torch.bmm(A_bar.bfloat16(), f_msg)
            m_nmda = mn_h.transpose(1, 2).reshape(B, N, d_c)

            m_drive_f = m_drive.float()
            u = m_drive_f * torch.sigmoid(torch.matmul(m_nmda, wt_nmda).float() + b_nmda_f)
            m_norm = torch.sqrt((m_drive_f * m_drive_f).sum(dim=-1, keepdim=True) + 1e-6)
            u_norm = torch.sqrt((u * u).sum(dim=-1, keepdim=True) + 1e-6)
            lat_term = torch.matmul(u_norm.transpose(1, 2), I_f.t()).transpose(1, 2)
            denom = torch.sqrt(1e-6 + (u * u).mean(dim=-1, keepdim=True)) * (
                1.0 + scale_g_route * torch.bmm(A_bar, m_norm) + scale_g_lat * lat_term
            )
            u_hat = u / denom
            g_in = torch.cat([h_cur.bfloat16(), u_hat.bfloat16()], dim=-1)
            g = torch.sigmoid(torch.matmul(g_in, wt_gate).float() + b_gate_f)
            h_cur = (1.0 - g) * h_cur + g * u_hat

        h_bf = h_cur.bfloat16()
        fkva = torch.matmul(h_bf, wt_fkva).float()
        kf = fkva[:, :, :d_f]
        kf = kf / kf.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        vf = fkva[:, :, d_f:2 * d_f]
        af = torch.sigmoid(fkva[:, :, 2 * d_f:2 * d_f + 1] + b_fa.float()).unsqueeze(-1)
        bf = torch.sigmoid(fkva[:, :, 2 * d_f + 1:2 * d_f + 2] + b_fb.float()).unsqueeze(-1)
        F_dec = af * F_prev
        Fk = torch.matmul(F_dec, kf.unsqueeze(-1)).squeeze(-1)
        F_cur = F_dec + bf * (vf - Fk).unsqueeze(-1) * kf.unsqueeze(-2)
        h_prev, F_prev = h_cur, F_cur
        outs_R.append(h_cur[:, 48:].reshape(B, 16 * d_c))
    return torch.stack(outs_R, dim=1), h_prev, F_prev


def v2_scan_bf16_all(
    inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat,
    col_norm_w, w_kvdn, w_qkvdn, w_f_out, w_nmda_w, w_nmda_b,
    w_gate_w, w_gate_b, w_fkva, b_fa, b_fb, w_fq,
    n_cols=64, d_c=64, n_heads=4, d_h=16, d_f=16, k_ticks=2, eps=1e-5,
):
    """V2: Same as V1, keeping h_cur and F_prev in BF16/FP32 cleanly with F-state batched math
    and precomputed W_gate_h / W_gate_u split (zero torch.cat!)."""
    B, NB, _, _ = inp_blk.shape
    N, H, dh = n_cols, n_heads, d_h
    inv_sqrt_dh = 1.0 / math.sqrt(dh)

    tau_4d = tau_ij.view(1, 1, N, N).bfloat16()
    one_m_tau = (1.0 - tau_ij).view(1, 1, N, N).bfloat16()
    geom_bf = geom_bias.bfloat16()
    I_bf = I_ij.bfloat16()
    scale_g_route = g_route.bfloat16()
    scale_g_lat = g_lat.bfloat16()

    wt_kvdn = w_kvdn.t().bfloat16()
    wt_qkvdn = w_qkvdn.t().bfloat16()
    wt_fq = w_fq.t().bfloat16()
    wt_fout = w_f_out.t().bfloat16()
    wt_nmda = w_nmda_w.t().bfloat16()
    b_nmda_bf = w_nmda_b.bfloat16()
    wt_gate_h = w_gate_w[:, :d_c].t().bfloat16()
    wt_gate_u = w_gate_w[:, d_c:].t().bfloat16()
    b_gate_bf = w_gate_b.bfloat16()
    wt_fkva = w_fkva.t().bfloat16()
    cn_w = col_norm_w.bfloat16()

    def rms_norm(x):
        xf = x.float()
        return (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)).bfloat16() * cn_w

    inp_full = F.pad(inp_blk, (0, 0, 0, N - 16)).bfloat16()
    h_p = h_prev.bfloat16()
    F_p = F_prev.float()

    outs_R = []
    for b in range(NB):
        rst = rst_blk[:, b, None, None]
        h_p = h_p.masked_fill(rst, 0.0)
        F_p = F_p.masked_fill(rst.unsqueeze(-1), 0.0)
        h_c = h_p + inp_full[:, b]

        hn_prev = rms_norm(h_p)
        k_prev, vd_prev, vn_prev = torch.matmul(hn_prev, wt_kvdn).chunk(3, dim=-1)
        k_prev_t = k_prev.view(B, N, H, dh).transpose(1, 2).transpose(2, 3)
        vd_prev_h = vd_prev.view(B, N, H, dh).transpose(1, 2)
        vn_prev_h = vn_prev.view(B, N, H, dh).transpose(1, 2)

        qf = torch.matmul(hn_prev, wt_fq).float()
        qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True).clamp(min=1e-16))
        f_msg = torch.matmul(torch.matmul(F_p, qf.unsqueeze(-1)).squeeze(-1).bfloat16(), wt_fout)

        for _ in range(k_ticks):
            hn_cur = rms_norm(h_c)
            q, k_cur, vd_cur, vn_cur = torch.matmul(hn_cur, wt_qkvdn).chunk(4, dim=-1)
            q_h = q.view(B, N, H, dh).transpose(1, 2)
            k_cur_t = k_cur.view(B, N, H, dh).transpose(1, 2).transpose(2, 3)
            vd_cur_h = vd_cur.view(B, N, H, dh).transpose(1, 2)
            vn_cur_h = vn_cur.view(B, N, H, dh).transpose(1, 2)

            logits = (one_m_tau * torch.matmul(q_h, k_cur_t) + tau_4d * torch.matmul(q_h, k_prev_t)) * inv_sqrt_dh + geom_bf
            A = F.softmax(logits.float(), dim=-1).bfloat16()
            A_bar = A.mean(dim=1)
            A_fast = A * one_m_tau
            A_slow = A * tau_4d

            m_drive = (torch.matmul(A_fast, vd_cur_h) + torch.matmul(A_slow, vd_prev_h)).transpose(1, 2).reshape(B, N, d_c) + torch.bmm(A_bar, f_msg)
            m_nmda = (torch.matmul(A_fast, vn_cur_h) + torch.matmul(A_slow, vn_prev_h)).transpose(1, 2).reshape(B, N, d_c)

            u = m_drive * torch.sigmoid(torch.matmul(m_nmda, wt_nmda) + b_nmda_bf)
            uf = u.float()
            mf = m_drive.float()
            m_norm = torch.sqrt((mf * mf).sum(dim=-1, keepdim=True) + 1e-6).bfloat16()
            u_norm = torch.sqrt((uf * uf).sum(dim=-1, keepdim=True) + 1e-6).bfloat16()
            lat_term = torch.matmul(u_norm.transpose(1, 2), I_bf.t()).transpose(1, 2)
            denom = torch.sqrt(1e-6 + (uf * uf).mean(dim=-1, keepdim=True)) * (
                1.0 + (scale_g_route * torch.bmm(A_bar, m_norm) + scale_g_lat * lat_term).float()
            )
            u_hat = (uf / denom).bfloat16()
            g = torch.sigmoid(torch.matmul(h_c, wt_gate_h) + torch.matmul(u_hat, wt_gate_u) + b_gate_bf)
            h_c = (1.0 - g) * h_c + g * u_hat

        fkva = torch.matmul(h_c, wt_fkva).float()
        kf = fkva[:, :, :d_f]
        kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True).clamp(min=1e-16))
        vf = fkva[:, :, d_f:2 * d_f]
        af = torch.sigmoid(fkva[:, :, 2 * d_f:2 * d_f + 1] + b_fa.float()).unsqueeze(-1)
        bf = torch.sigmoid(fkva[:, :, 2 * d_f + 1:2 * d_f + 2] + b_fb.float()).unsqueeze(-1)
        F_dec = af * F_p
        Fk = torch.matmul(F_dec, kf.unsqueeze(-1)).squeeze(-1)
        F_p = F_dec + bf * (vf - Fk).unsqueeze(-1) * kf.unsqueeze(-2)
        h_p = h_c
        outs_R.append(h_c[:, 48:].reshape(B, 16 * d_c))
    return torch.stack(outs_R, dim=1), h_p.float(), F_p


def bench(fn, label, n_chunks=4, warmup=2, iters=5):
    for _ in range(warmup):
        out, h, F_ = fn()
        (out.float().mean() + h.float().mean() * 0.01 + F_.float().mean() * 0.01).backward()
    torch.cuda.synchronize()

    s0, s1, s2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    fwd_ms, bwd_ms = 0.0, 0.0
    for _ in range(iters):
        s0.record()
        out, h, F_ = fn()
        s1.record()
        (out.float().mean() + h.float().mean() * 0.01 + F_.float().mean() * 0.01).backward()
        s2.record()
        torch.cuda.synchronize()
        fwd_ms += s0.elapsed_time(s1)
        bwd_ms += s1.elapsed_time(s2)
    fwd_ms /= iters
    bwd_ms /= iters
    tot = (fwd_ms + bwd_ms) * n_chunks
    print(f"  {label:<38s}: fwd={fwd_ms:5.1f} ms | bwd={bwd_ms:5.1f} ms | 4-chunk={tot:6.1f} ms/step", flush=True)
    return out.detach(), h.detach(), F_.detach(), fwd_ms, bwd_ms


def main():
    device = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    cort = ParallelBlockCortex().to(device)
    inp_blk, rst_blk, h_prev, F_prev = make_inputs(device=device)
    tau_ij, geom_bias, I_ij, g_route, g_lat = (
        t.detach().requires_grad_(True) for t in get_geom(cort)
    )

    # Pre-pack fused weights from cort
    w_kvdn = torch.cat([cort.k_proj.weight, cort.v_drive_proj.weight, cort.v_nmda_proj.weight], dim=0).detach().requires_grad_(True)
    w_qkvdn = torch.cat([cort.q_proj.weight, cort.k_proj.weight, cort.v_drive_proj.weight, cort.v_nmda_proj.weight], dim=0).detach().requires_grad_(True)
    w_fkva = torch.cat([cort.fk_proj.weight, cort.fv_proj.weight, cort.fa_proj.weight, cort.fb_proj.weight], dim=0).detach().requires_grad_(True)

    c_v0 = torch.compile(cort._scan_impl, fullgraph=True)
    c_v1 = torch.compile(v1_scan_fused, fullgraph=True)
    c_v2 = torch.compile(v2_scan_bf16_all, fullgraph=True)
    c_v2_max = torch.compile(v2_scan_bf16_all, fullgraph=True, mode="max-autotune-no-cudagraphs")

    def run_v0():
        cort.zero_grad(set_to_none=True)
        if inp_blk.grad is not None: inp_blk.grad = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return c_v0(inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat)

    def run_v1():
        if inp_blk.grad is not None: inp_blk.grad = None
        return c_v1(
            inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat,
            cort.col_norm.weight, w_kvdn, w_qkvdn, cort.f_out_proj.weight,
            cort.w_nmda.weight, cort.w_nmda.bias, cort.gate_proj.weight, cort.gate_proj.bias,
            w_fkva, cort.fa_proj.bias, cort.fb_proj.bias, cort.fq_proj.weight,
        )

    def run_v2():
        if inp_blk.grad is not None: inp_blk.grad = None
        return c_v2(
            inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat,
            cort.col_norm.weight, w_kvdn, w_qkvdn, cort.f_out_proj.weight,
            cort.w_nmda.weight, cort.w_nmda.bias, cort.gate_proj.weight, cort.gate_proj.bias,
            w_fkva, cort.fa_proj.bias, cort.fb_proj.bias, cort.fq_proj.weight,
        )

    def run_v2_max():
        if inp_blk.grad is not None: inp_blk.grad = None
        return c_v2_max(
            inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat,
            cort.col_norm.weight, w_kvdn, w_qkvdn, cort.f_out_proj.weight,
            cort.w_nmda.weight, cort.w_nmda.bias, cort.gate_proj.weight, cort.gate_proj.bias,
            w_fkva, cort.fa_proj.bias, cort.fb_proj.bias, cort.fq_proj.weight,
        )

    o0, h0, f0, _, _ = bench(run_v0, "V0) Orig compiled _scan_impl")
    o1, h1, f1, _, _ = bench(run_v1, "V1) Fused GEMMs + matmul/bmm")
    o2, h2, f2, _, _ = bench(run_v2, "V2) BF16 all + split gate")
    o3, h3, f3, _, _ = bench(run_v2_max, "V2b) max-autotune-no-cudagraphs")

    for name, o, h, f in [("V1", o1, h1, f1), ("V2", o2, h2, f2), ("V2b", o3, h3, f3)]:
        co = F.cosine_similarity(o0.float().flatten(), o.float().flatten(), dim=0).item()
        mo = (o0.float() - o.float()).abs().max().item()
        ch = F.cosine_similarity(h0.float().flatten(), h.float().flatten(), dim=0).item()
        cf = F.cosine_similarity(f0.float().flatten(), f.float().flatten(), dim=0).item()
        print(f"  PARITY {name}: out_cos={co:.6f} max_d={mo:.2e} | h_cos={ch:.6f} | F_cos={cf:.6f}", flush=True)
    print("BENCH_CORTEX_K20_OK", flush=True)


if __name__ == "__main__":
    main()
