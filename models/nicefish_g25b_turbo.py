"""nicefish-g2.5_b Turbo: 100% mathematically identical to g2.5_b, CUDAGraph-safe + Triton fused."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention

from nicefish_g2_5 import NicefishG2_5_b, safe_l2_norm, rotate, D, HEADS, KV, DH, WINDOWS
from triton_mhc import triton_route
from triton_lexpool import triton_lex_pool
from triton_ce import triton_cross_entropy


def build_turbo_model(idf_prior, dev, compile_swa=True, compile_cortex=True, use_triton_mhc=True, use_triton_lex=True):
    m = NicefishG2_5_b(d_ff=1072, flex=True, use_compile=False, idf_prior=idf_prior).to(dev)
    m.log_stats = False
    m._m_cap_buf = torch.tensor([[64]], device=dev, dtype=torch.long)

    if use_triton_mhc:
        m._route = triton_route

    # 1. Compiled FlexAttention SWA
    compiled_flex = torch.compile(flex_attention) if compile_swa else flex_attention

    def fast_swa(layer, x, mask, kv1, idx, block_mask=None):
        b, n, d = x.shape
        a = m._filter(layer.canon_a, layer.an(x), mask)
        z = m._filter(layer.canon_b, layer.qkv(a), mask).view(b, n, HEADS + 2 * KV, DH).transpose(1, 2)
        q, k, v = z[:, :HEADS], z[:, HEADS : HEADS + KV], z[:, HEADS + KV :]
        if idx == 0:
            kv1 = (k, v)
        else:
            k = torch.lerp(k, kv1[0], m.key_logits[idx - 1].sigmoid().to(k.dtype))
            v = torch.lerp(v, kv1[1], layer.vgate(a).sigmoid().transpose(1, 2).unsqueeze(-1).to(v.dtype))
        cos, sin = m.cos[:n].to(q.dtype), m.sin[:n].to(q.dtype)
        q = rotate((F.rms_norm(q.float(), (DH,), eps=1e-6) * layer.qk_gain[0]).to(q.dtype), cos, sin)
        k = rotate((F.rms_norm(k.float(), (DH,), eps=1e-6) * layer.qk_gain[1]).to(k.dtype), cos, sin)
        q = q * torch.exp(-layer.log_temp).to(q.dtype)[None, :, None, None]
        o, lse = compiled_flex(q, k, v, block_mask=block_mask, return_lse=True)
        lse = lse.reshape(b, HEADS, n)
        o = o * torch.sigmoid(lse.float() - layer.sink.float().reshape(1, -1, 1)).unsqueeze(-1).to(o.dtype)
        o = o * layer.g1(a).sigmoid().transpose(1, 2).unsqueeze(-1).to(o.dtype)
        return layer.attn_out(o.transpose(1, 2).reshape(b, n, d)), kv1

    m._swa = fast_swa

    # 2. Fused-projection + fused-[vd,vn] matmul SpatialCortex (zero .item() when log_stats=False)
    cortex = m.cortex

    def fast_scan_impl(inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat):
        B, NB, _, _ = inp_blk.shape
        N, H, dh = cortex.n_cols, cortex.n_heads, cortex.d_h
        proj_dtype = torch.bfloat16 if torch.is_autocast_enabled("cuda") else cortex.k_proj.weight.dtype
        tau_4d = tau_ij.view(1, 1, N, N).to(proj_dtype)
        one_m_tau = 1.0 - tau_4d
        geom_bf = geom_bias.to(proj_dtype)
        I_exp = I_ij.unsqueeze(0).expand(B, -1, -1)

        w_kvn = torch.cat([cortex.k_proj.weight, cortex.v_drive_proj.weight, cortex.v_nmda_proj.weight], dim=0).to(proj_dtype)
        w_qkvn = torch.cat([cortex.q_proj.weight, w_kvn], dim=0).to(proj_dtype)
        w_f4 = torch.cat([cortex.fk_proj.weight, cortex.fv_proj.weight, cortex.fa_proj.weight, cortex.fb_proj.weight], dim=0).to(proj_dtype)
        b_f4 = torch.cat([
            torch.zeros(cortex.d_f, device=w_f4.device, dtype=proj_dtype),
            torch.zeros(cortex.d_f, device=w_f4.device, dtype=proj_dtype),
            cortex.fa_proj.bias.to(proj_dtype),
            cortex.fb_proj.bias.to(proj_dtype),
        ], dim=0)
        w_fq = cortex.fq_proj.weight.to(proj_dtype)
        w_fout = cortex.f_out_proj.weight.to(proj_dtype)
        scale_inv = 1.0 / math.sqrt(dh)

        outs_R = []
        for b in range(NB):
            rst = rst_blk[:, b, None, None]
            h_prev = h_prev.masked_fill(rst, 0.0)
            F_prev = F_prev.masked_fill(rst.unsqueeze(-1), 0.0)
            h_cur = torch.cat([h_prev[:, :16] + inp_blk[:, b], h_prev[:, 16:]], dim=1)
            hn_prev = cortex.col_norm(h_prev).to(proj_dtype)
            kvn_prev = F.linear(hn_prev, w_kvn).view(B, N, 3, H, dh).permute(0, 3, 1, 2, 4)  # [B, H, N, 3, dh]
            k_prev_t = kvn_prev[:, :, :, 0, :].transpose(-2, -1)  # [B, H, dh, N]
            v_prev = kvn_prev[:, :, :, 1:, :].reshape(B, H, N, 2 * dh)  # [B, H, N, 2*dh]
            qf = safe_l2_norm(F.linear(hn_prev, w_fq))
            f_msg = F.linear(torch.einsum("bnij,bnj->bni", F_prev, qf.float()).to(proj_dtype), w_fout)
            for _ in range(cortex.k_ticks):
                hn_cur = cortex.col_norm(h_cur).to(proj_dtype)
                qkvn = F.linear(hn_cur, w_qkvn).view(B, N, 4, H, dh).permute(0, 3, 1, 2, 4)  # [B, H, N, 4, dh]
                q = qkvn[:, :, :, 0, :]  # [B, H, N, dh]
                k_cur_t = qkvn[:, :, :, 1, :].transpose(-2, -1)
                v_cur = qkvn[:, :, :, 2:, :].reshape(B, H, N, 2 * dh)
                logits = (one_m_tau * torch.matmul(q, k_cur_t) + tau_4d * torch.matmul(q, k_prev_t)) * scale_inv + geom_bf
                A = F.softmax(logits.float(), dim=-1)
                A_bar = A.mean(dim=1)
                A_fast = (A * one_m_tau.float()).to(proj_dtype)
                A_slow = (A * tau_4d.float()).to(proj_dtype)
                # 2 matmuls instead of 4 einsums!
                m_both = torch.matmul(A_fast, v_cur) + torch.matmul(A_slow, v_prev)  # [B, H, N, 2*dh]
                m_both = m_both.view(B, H, N, 2, dh).permute(0, 2, 3, 1, 4).reshape(B, N, 2, cortex.d_c)
                m_drive = m_both[:, :, 0, :] + torch.bmm(A_bar.to(proj_dtype), f_msg)
                m_nmda = m_both[:, :, 1, :]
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
    compiled_scan = torch.compile(fast_scan_impl, fullgraph=True) if compile_cortex else fast_scan_impl

    def fast_write_blocks(x, seg, good, state=None, use_compile=True):
        B, T, _ = x.shape
        NB = T // cortex.block_size
        p, d_ij, B_ij, tau_ij, I_ij, repel = cortex.precompute_geometry()
        x_blk = x.view(B, NB, cortex.block_size, cortex.d_model)
        g_blk = good.view(B, NB, cortex.block_size)
        x_pool = (x_blk * g_blk.unsqueeze(-1).to(x.dtype)).sum(2) / g_blk.sum(2, keepdim=True).clamp(min=1.0).to(x.dtype)
        inp_blk = cortex.w_in(cortex.in_norm(x_pool)).view(B, NB, 16, cortex.d_c).float()

        seg_blk = seg.view(B, NB, cortex.block_size)
        prev_seg = torch.cat([state["seg"][:, None] if state is not None else seg_blk[:, :1, 0], seg_blk[:, :-1, -1]], dim=1)
        rst_blk = (seg_blk[:, :, -1].ne(prev_seg)) | (~g_blk.any(dim=2))

        h_prev = state["h"] if state is not None else x.new_zeros(B, cortex.n_cols, cortex.d_c, dtype=torch.float32)
        F_prev = state["F"] if state is not None else x.new_zeros(B, cortex.n_cols, cortex.d_f, cortex.d_f, dtype=torch.float32)

        s_pen = F.softplus(cortex.s_dist).view(1, cortex.n_heads, 1, 1)
        geom_bias = -s_pen * d_ij.view(1, 1, cortex.n_cols, cortex.n_cols) + B_ij.view(1, 1, cortex.n_cols, cortex.n_cols)
        g_route = F.softplus(cortex.gamma_route)
        g_lat = F.softplus(cortex.gamma_lat)

        fn = compiled_scan if (compile_cortex and x.is_cuda) else fast_scan_impl
        outs_R, h_next, F_next = fn(inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat)
        codes = cortex.w_code(outs_R.to(x.dtype))

        prev_c = state["c"][:, None] if state is not None else codes.new_zeros(B, 1, cortex.r_dim)
        same_b0 = (seg_blk[:, 0, 0] == state["seg"]).view(B, 1, 1).to(codes.dtype) if state is not None else codes.new_zeros(B, 1, 1)
        c_shift = torch.cat([prev_c * same_b0, codes[:, :-1]], dim=1)
        same_blk = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=x.device), seg_blk[:, 1:, 0].eq(seg_blk[:, :-1, -1])], dim=1)
        c_shift = c_shift * same_blk.unsqueeze(-1).to(codes.dtype)
        c_tok = c_shift.repeat_interleave(cortex.block_size, dim=1)

        new_state = {"h": h_next.detach(), "F": F_next.detach(), "c": codes[:, -1].detach(), "seg": seg_blk[:, -1, -1].detach()}
        if m.log_stats:
            diag = dict(
                pos_disp=float((p.detach() - cortex.pos_init).norm(dim=-1).mean().item()),
                dist_std=float(d_ij.detach()[cortex.off_diag].std().item()),
                tau_mean=float(tau_ij.detach()[cortex.off_diag].mean().item()),
                repel_loss=repel,
            )
        else:
            diag = dict(repel_loss=repel)
        return c_tok, new_state, diag

    cortex.write_blocks = fast_write_blocks

    # 3. CUDAGraph-safe DeltaCAM (zero .item(), static m_cap, Triton lexpool)
    cam = m.cam
    if use_triton_lex:
        def fast_pool_with_seg(x_emb, ids, seg_mask, lags):
            B, T, _ = x_emb.shape
            s_tok = cam.idf_prior[ids] + cam.s_ent_net(x_emb).squeeze(-1).float()
            pooled = triton_lex_pool(x_emb, s_tok, m._cur_seg, m._cur_good, lags[0], len(lags))
            lex_h = cam.w_lex(pooled).view(B, T, 2, cam.d_head)
            return safe_l2_norm(lex_h, dim=-1, eps=1e-8)
        cam._pool_lexical = fast_pool_with_seg

    def fast_write_sequence(x, x_emb, ids, state=None, segments=None, seg_mask=None):
        B, T, _ = x.shape
        if state is None:
            state = cam.init_state(B, x.device, x.dtype)
        h = cam.w_norm(x)
        k = cam.compute_write_key(h, x_emb, ids, seg_mask=seg_mask)
        v = cam.v_proj(h)
        salience = torch.sigmoid(cam.salience_proj(h)).squeeze(-1)

        n_blocks = T // cam.block_size
        sal_blocks = salience.view(B, n_blocks, cam.block_size)
        if segments is None:
            segments = torch.zeros((B, T), device=x.device, dtype=torch.long)
        seg = segments.reshape_as(sal_blocks)
        prev = torch.cat([state.get("segment", segments[:, 0])[:, None], seg[:, :-1, -1]], 1)
        visible = seg == prev.unsqueeze(-1)
        keep = seg[:, :, -1] == prev
        eligible = seg == seg[:, :, -1:]
        sal_blocks = sal_blocks.masked_fill(~eligible, -1.0)
        _, top_idx = torch.topk(sal_blocks, cam.top_k, dim=-1)
        top_idx, _ = torch.sort(top_idx, dim=-1)

        valid = eligible.gather(2, top_idx)
        idx = (top_idx + torch.arange(n_blocks, device=x.device)[None, :, None] * cam.block_size).flatten(1)
        keys = k.gather(1, idx.unsqueeze(-1).expand(-1, -1, k.size(-1))).unbind(1)
        values = v.gather(1, idx.unsqueeze(-1).expand(-1, -1, v.size(-1))).unbind(1)
        gates = salience.unsqueeze(-1).gather(1, idx.unsqueeze(-1)).unbind(1)

        K, V = state["K"], state["V"]
        used, prio = state["used"], state["prio"]
        slots = torch.arange(cam.n_slots, device=x.device)
        cap_mask = slots.unsqueeze(0) < (m._m_cap_buf if cam.training else cam.n_slots)

        K_snaps, V_snaps, used_snaps = [], [], []
        hit_rates = [] if m.log_stats else None

        for b in range(n_blocks):
            K_snaps.append(K); V_snaps.append(V); used_snaps.append(used)
            retain = keep[:, b, None]
            K = K.masked_fill(~retain[:, :, None], 0)
            V = V.masked_fill(~retain[:, :, None], 0)
            used = used.masked_fill(~retain, 0)
            prio = prio.masked_fill(~retain, 0.0)
            for j in range(cam.top_k):
                ii = b * cam.top_k + j
                kt, vt, pt = keys[ii], values[ii], gates[ii]
                live = valid[:, b, j, None]
                sim_h = cam._mh_cosine_per_head(kt, K)
                sim = sim_h.mean(dim=-1)
                occ_cap = (used >= 0.5) & cap_mask
                sim_occ = sim.masked_fill(~occ_cap, -1e4)
                s_star, _ = sim_occ.max(dim=-1, keepdim=True)
                phi_hit = torch.sigmoid(16.0 * (s_star - cam.theta_hit))
                w_hit = F.softmax(sim_occ * 50.0, dim=-1)

                prio_occ = prio.masked_fill(~cap_mask, 1e4)
                m_min = prio_occ.argmin(dim=-1, keepdim=True)
                p_min = prio_occ.gather(1, m_min)
                phi_admit = (1.0 - phi_hit) * torch.sigmoid(20.0 * (pt.float() - p_min - 0.10))

                has_occ = (occ_cap.sum(dim=-1, keepdim=True) > 0).float()
                sim_h_occ = sim_h.masked_fill(~occ_cap.unsqueeze(-1), -1e4)
                w_pre_h = F.softmax(sim_h_occ / 0.07, dim=1) * has_occ.unsqueeze(-1)
                V_h = V.float().view(B, cam.n_slots, cam.n_heads, cam.dv_head)
                v_pre = torch.einsum("bmh,bmhv->bhv", w_pre_h.detach(), V_h.detach()).reshape(B, cam.d_v)
                err_t = (vt.float() - v_pre).norm(dim=-1, keepdim=True) / (vt.float().norm(dim=-1, keepdim=True) + 1e-6)
                phi_admit = phi_admit * torch.sigmoid(12.0 * (err_t - cam.theta_novel))

                w_admit = (slots == m_min).to(w_hit.dtype)
                w_write = torch.clamp(phi_hit * w_hit * 0.85 + phi_admit * w_admit, max=1.0) * live
                alpha = w_write.unsqueeze(-1).to(K.dtype)
                V = (1.0 - alpha) * V + alpha * vt.unsqueeze(1)
                K = (1.0 - alpha) * K + alpha * kt.unsqueeze(1)
                sel = torch.clamp(phi_hit * w_hit + phi_admit * w_admit, max=1.0) * live
                used = torch.clamp(used + (sel > 0.1).float(), max=1.0)
                prio = torch.maximum(prio, sel * pt.float())
                if m.log_stats:
                    hit_rates.append((phi_hit * live).sum())

        snaps = {"K": torch.stack(K_snaps, dim=1), "V": torch.stack(V_snaps, dim=1),
                 "used": torch.stack(used_snaps, dim=1), "visible": visible.reshape(B, T, 1)}
        new_state = {"segment": segments[:, -1], "K": K, "V": V, "used": used, "prio": prio}
        budget_loss = 0.05 * F.relu(salience.float().mean() - 0.008).square()
        if m.log_stats:
            count = valid.sum().float().clamp(min=1.0)
            stats = {
                "diffuse_loss": budget_loss / 0.1,
                "match_rate": float((torch.stack(hit_rates).sum() / count).detach().item()),
                "active_slots": float(used.sum(dim=-1).mean().detach().item()),
                "p_write": float(salience.detach().mean().item()),
                "cam_occ": float((used.sum(dim=-1) / cam.n_slots).mean().detach().item()),
            }
        else:
            stats = {"diffuse_loss": budget_loss / 0.1}
        return snaps, new_state, stats

    cam.write_sequence = fast_write_sequence

    orig_fwd = m.forward

    def wrapped_fwd(ids, block_mask=None, tbptt_state=None, clamp_w16=False):
        n0 = ids.size(1)
        pad_n = (-n0) % 16
        ids_p = F.pad(ids, (0, pad_n)) if pad_n else ids
        m._cur_seg = ids_p.eq(m.eos).to(torch.int32).cumsum(1, dtype=torch.int32)
        m._cur_good = ids_p.ne(m.pad) & ids_p.ne(m.eos)
        return orig_fwd(ids, block_mask=block_mask, tbptt_state=tbptt_state, clamp_w16=clamp_w16)

    m.forward = wrapped_fwd
    return m
