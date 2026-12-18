"""Stage 3: Fast SpatialCortex (fused q/k/vd/vn + fused fk/fv/fa/fb projections, zero math change)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from nicefish_g2_5 import safe_l2_norm


def patch_cortex_fused_projs(cortex):
    """Add fused weight views without changing any parameter names or values (state_dict 100% identical)."""
    orig_scan = cortex._scan_impl

    def fast_scan_impl(inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat):
        B, NB, _, _ = inp_blk.shape
        N, H, dh = cortex.n_cols, cortex.n_heads, cortex.d_h
        proj_dtype = torch.bfloat16 if torch.is_autocast_enabled("cuda") else cortex.k_proj.weight.dtype
        tau_4d = tau_ij.view(1, 1, N, N).to(proj_dtype)
        one_m_tau = 1.0 - tau_4d
        geom_bf = geom_bias.to(proj_dtype)
        I_exp = I_ij.unsqueeze(0).expand(B, -1, -1)

        # Fuse 3 prev projections (k, vd, vn) and 4 cur projections (q, k, vd, vn) into 1 matmul each!
        w_kvn = torch.cat([cortex.k_proj.weight, cortex.v_drive_proj.weight, cortex.v_nmda_proj.weight], dim=0).to(proj_dtype)
        w_qkvn = torch.cat([cortex.q_proj.weight, w_kvn], dim=0).to(proj_dtype)
        # Fuse fk, fv, fa, fb into 1 matmul + bias!
        w_f4 = torch.cat([cortex.fk_proj.weight, cortex.fv_proj.weight, cortex.fa_proj.weight, cortex.fb_proj.weight], dim=0).to(proj_dtype)
        b_f4 = torch.cat([
            torch.zeros(cortex.d_f, device=w_f4.device, dtype=proj_dtype),
            torch.zeros(cortex.d_f, device=w_f4.device, dtype=proj_dtype),
            cortex.fa_proj.bias.to(proj_dtype),
            cortex.fb_proj.bias.to(proj_dtype),
        ], dim=0)
        w_fq = cortex.fq_proj.weight.to(proj_dtype)
        w_fout = cortex.f_out_proj.weight.to(proj_dtype)

        outs_R = []
        for b in range(NB):
            rst = rst_blk[:, b, None, None]
            h_prev = h_prev.masked_fill(rst, 0.0)
            F_prev = F_prev.masked_fill(rst.unsqueeze(-1), 0.0)
            h_cur = torch.cat([h_prev[:, :16] + inp_blk[:, b], h_prev[:, 16:]], dim=1)
            hn_prev = cortex.col_norm(h_prev).to(proj_dtype)
            k_prev, vd_prev, vn_prev = F.linear(hn_prev, w_kvn).view(B, N, 3, H, dh).unbind(2)
            qf = safe_l2_norm(F.linear(hn_prev, w_fq))
            f_msg = F.linear(torch.einsum("bnij,bnj->bni", F_prev, qf.float()).to(proj_dtype), w_fout)
            for _ in range(cortex.k_ticks):
                hn_cur = cortex.col_norm(h_cur).to(proj_dtype)
                q, k_cur, vd_cur, vn_cur = F.linear(hn_cur, w_qkvn).view(B, N, 4, H, dh).unbind(2)
                q = q.permute(0, 2, 1, 3)
                logits = (one_m_tau * torch.einsum("bhid,bjhd->bhij", q, k_cur) + tau_4d * torch.einsum("bhid,bjhd->bhij", q, k_prev)) / math.sqrt(dh) + geom_bf
                A = F.softmax(logits.float(), dim=-1)
                A_bar = A.mean(dim=1)
                A_fast = (A * one_m_tau.float()).to(proj_dtype)
                A_slow = (A * tau_4d.float()).to(proj_dtype)
                m_drive = (torch.einsum("bhij,bjhd->bihd", A_fast, vd_cur) + torch.einsum("bhij,bjhd->bihd", A_slow, vd_prev)).reshape(B, N, cortex.d_c)
                m_nmda = (torch.einsum("bhij,bjhd->bihd", A_fast, vn_cur) + torch.einsum("bhij,bjhd->bihd", A_slow, vn_prev)).reshape(B, N, cortex.d_c)
                m_drive = m_drive + torch.bmm(A_bar.to(proj_dtype), f_msg)
                u = m_drive.float() * torch.sigmoid(cortex.w_nmda(m_nmda).float())
                m_norm = torch.sqrt((m_drive.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6)
                u_norm = torch.sqrt((u ** 2).sum(dim=-1, keepdim=True) + 1e-6)
                denom = torch.sqrt(1e-6 + (u ** 2).mean(dim=-1, keepdim=True)) * (1.0 + g_route * torch.bmm(A_bar, m_norm) + g_lat * torch.bmm(I_exp, u_norm))
                u_hat = u / denom
                g = torch.sigmoid(cortex.gate_proj(torch.cat([h_cur.to(proj_dtype), u_hat.to(proj_dtype)], dim=-1)).float())
                h_cur = (1.0 - g) * h_cur + g * u_hat
            h_bf = h_cur.to(proj_dtype)
            f4 = F.linear(h_bf, w_f4, b_f4).float()
            df = cortex.d_f
            kf = safe_l2_norm(f4[..., :df])
            vf = f4[..., df : 2 * df]
            af = torch.sigmoid(f4[..., 2 * df : 2 * df + 1]).unsqueeze(-1)
            bf = torch.sigmoid(f4[..., 2 * df + 1 : 2 * df + 2]).unsqueeze(-1)
            F_dec = af * F_prev
            F_cur = F_dec + bf * (vf - torch.einsum("bnij,bnj->bni", F_dec, kf)).unsqueeze(-1) * kf.unsqueeze(-2)
            h_prev, F_prev = h_cur, F_cur
            outs_R.append(h_cur[:, 48:].reshape(B, 16 * cortex.d_c))
        return torch.stack(outs_R, dim=1), h_prev, F_prev

    cortex._scan_impl = fast_scan_impl
    cortex._compiled_scan = None
