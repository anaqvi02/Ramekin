"""nicefish-g2.5_b Turbo V7: V6A + Fused Mix-and-mHC (exact doubly-stochastic identity) + Flash Triton CAM Read + Multi-Stream Fork/Join + optional Triton SpatialCortex."""
import torch
import torch.nn.functional as F

from nicefish_g2_5 import safe_l2_norm, D, WINDOWS
from triton_mhc import _TritonMHC
from triton_mix_and_mhc import triton_mix_and_mhc
from triton_lexpool import triton_lex_pool
from triton_cam_read import triton_cam_read
from fast_backbone import precompute_canon_masks
from nicefish_g25b_turbo_v5 import build_turbo_v5
from nicefish_g25b_turbo_v6a import _swa_block_v6, _mlp_block_v6


def _cam_read_v7(x, q_lex, Kh, Vh, snaps_used, snaps_vis, r_norm_w, q_ctx_w, out_w, r_gate):
    B, T, _ = x.shape
    n_blocks = T // 16
    rn = F.rms_norm(x, (D,), r_norm_w)
    q_ctx = safe_l2_norm(F.linear(rn, q_ctx_w).view(B, T, 2, 32), dim=-1, eps=1e-8)
    qh = torch.cat([q_lex, q_ctx], dim=2).view(B, n_blocks, 16, 4, 32)
    out = triton_cam_read(qh, Kh, Vh, snaps_used, snaps_vis).reshape(B, T, 256)
    return F.linear(out, out_w) * torch.sigmoid(r_gate).to(out.dtype)


def build_turbo_v7(idf_prior, dev, compile_parts=True, flex=True, force_m256=False, use_triton_cortex=False, use_fork=True, max_autotune=False):
    m = build_turbo_v5(idf_prior, dev, compile_parts=compile_parts, flex=flex, force_m256=force_m256)
    if use_triton_cortex:
        from triton_cortex import triton_cortex_scan
        cortex = m.cortex
        def triton_write_blocks(x, seg, good, state=None, use_compile=False):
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
            outs_R, h_next, F_next = triton_cortex_scan(
                cortex, inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat
            )
            codes = cortex.w_code(outs_R.to(x.dtype))
            prev_c = state["c"][:, None] if state is not None else codes.new_zeros(B, 1, cortex.r_dim)
            same_b0 = (seg_blk[:, 0, 0] == state["seg"]).view(B, 1, 1).to(codes.dtype) if state is not None else codes.new_zeros(B, 1, 1)
            c_shift = torch.cat([prev_c * same_b0, codes[:, :-1]], dim=1)
            same_blk = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=x.device), seg_blk[:, 1:, 0].eq(seg_blk[:, :-1, -1])], dim=1)
            c_shift = c_shift * same_blk.unsqueeze(-1).to(codes.dtype)
            c_tok = c_shift.repeat_interleave(cortex.block_size, dim=1)
            new_state = {"h": h_next.detach(), "F": F_next.detach(), "c": codes[:, -1].detach(), "seg": seg_blk[:, -1, -1].detach()}
            if getattr(m, "log_stats", False):
                diag = dict(repel_loss=repel, pos_disp=(p - cortex.pos_init).norm(dim=-1).mean().detach(), tau_mean=tau_ij[cortex.off_diag].mean().detach())
            else:
                diag = dict(repel_loss=repel)
            return c_tok, new_state, diag
        cortex.write_blocks = triton_write_blocks

    mode = "max-autotune-no-cudagraphs" if max_autotune else "default"
    compiled_swa = torch.compile(_swa_block_v6, mode=mode) if (compile_parts and flex) else None
    compiled_mlp = torch.compile(_mlp_block_v6, mode=mode) if compile_parts else _mlp_block_v6
    cam = m.cam
    m._side_stream = torch.cuda.Stream(device=dev) if use_fork else None

    def _route_logits(mean_s, proj):
        with torch.autocast(mean_s.device.type, enabled=False):
            return F.linear(mean_s.float(), proj.weight.float(), proj.bias.float())

    def forward_v7(ids, block_mask=None, tbptt_state=None, clamp_w16=False, return_hidden=False):
        n0 = ids.size(1)
        pad_n = (-n0) % 16
        ids_p = F.pad(ids, (0, pad_n)) if pad_n else ids
        n = ids_p.size(1)
        seg = ids_p.eq(m.eos).to(torch.int32).cumsum(1, dtype=torch.int32)
        good = ids_p.ne(m.pad) & ids_p.ne(m.eos)
        m._cur_seg = seg
        m._cur_good = good
        c1, c2, c3 = precompute_canon_masks(seg, good)
        allowed = None if flex else ((seg[:, :, None].eq(seg[:, None, :]) & good[:, None, :]) | m.diag[:n, :n])

        tok_ids = torch.where(good, ids_p, m.bos)
        x_emb = m.embed(tok_ids)
        # Initial route: streams_0 = 4 identical copies of x_emb, mean_s = x_emb.float()
        streams0 = x_emb.unsqueeze(2).expand(-1, -1, 4, -1)
        mean_s = x_emb.float()

        bm64, bm128 = block_mask if isinstance(block_mask, tuple) else (block_mask, block_mask)
        c_tok = snaps = Kh_shared = Vh_shared = None
        kv1_k = kv1_v = None
        cort_diag = {}
        new_cort = None
        cort_in_state = tbptt_state["cort"] if tbptt_state is not None else None
        cos_n = m.cos[:n]
        sin_n = m.sin[:n]

        s_tok = cam.idf_prior[tok_ids] + cam.s_ent_net(x_emb).squeeze(-1).float()
        pooled_r = triton_lex_pool(x_emb, s_tok, seg, good, 0, 5)
        q_lex_shared = safe_l2_norm(cam.w_lex(pooled_r).view(ids_p.size(0), n, 2, 32), dim=-1, eps=1e-8)

        main_s = torch.cuda.current_stream()
        side_s = m._side_stream

        # Layer 0 route[0] directly from streams0
        skip, x, post = _TritonMHC.apply(streams0, _route_logits(mean_s, m.layers[0].routes[0]))

        for i, layer in enumerate(m.layers):
            bm_i = bm64 if (clamp_w16 or WINDOWS[i] == 64) else bm128
            if flex and compiled_swa is not None:
                delta, kv1_k, kv1_v = compiled_swa(
                    x, c1, c2, c3, bm_i, cos_n, sin_n,
                    layer.an.weight, layer.canon_a.weight, layer.qkv.weight, layer.canon_b.weight,
                    layer.qk_gain, layer.log_temp, layer.sink, layer.g1.weight, layer.g1.bias, layer.attn_out.weight,
                    kv1_k, kv1_v,
                    None if i == 0 else m.key_logits[i - 1],
                    None if i == 0 else layer.vgate.weight,
                    None if i == 0 else layer.vgate.bias,
                )
            else:
                win_band = m.band_16 if clamp_w16 else (m.band_64 if WINDOWS[i] == 64 else m.band_128)
                mask = allowed & win_band[:n, :n]
                delta, kv1_pair = m._swa(layer, x, mask, None if i == 0 else (kv1_k, kv1_v), i, block_mask=bm_i)
                kv1_k, kv1_v = kv1_pair
            if i == 2:
                z = x + delta
                if side_s is not None:
                    side_s.wait_stream(main_s)
                    z.record_stream(side_s)
                    with torch.cuda.stream(side_s):
                        c_tok, new_cort, cort_diag = m.cortex.write_blocks(z, seg, good, state=cort_in_state)
                else:
                    c_tok, new_cort, cort_diag = m.cortex.write_blocks(z, seg, good, state=cort_in_state)
                sub_delta = delta
            elif i in m.cam_layers:
                z = x + delta
                r_idx = int(i == m.cam_layers[1])
                if i == m.cam_layers[0]:
                    snaps, _, cam_stats = cam.write_sequence(z, x_emb, tok_ids, state=None, segments=seg, seg_mask=None)
                    n_blocks = n // 16
                    M_eff = snaps["K"].size(2)
                    Kh_shared = safe_l2_norm(snaps["K"].float().view(ids_p.size(0), n_blocks, M_eff, 4, 32), dim=-1, eps=1e-8)
                    Vh_shared = snaps["V"].view(ids_p.size(0), n_blocks, M_eff, 4, 64)
                r_cam = _cam_read_v7(
                    z, q_lex_shared, Kh_shared, Vh_shared, snaps["used"], snaps["visible"],
                    cam.r_norms[r_idx].weight, cam.q_ctx_projs[r_idx].weight, cam.out_projs[r_idx].weight, cam.r_gates[r_idx],
                )
                if r_idx == 0:
                    if side_s is not None:
                        main_s.wait_stream(side_s)
                        c_tok.record_stream(main_s)
                    m.stats = dict(cam_stats, **cort_diag)
                sub_delta = delta + m.cortex.read(c_tok, r_idx) + r_cam
            else:
                sub_delta = delta

            # Exact doubly-stochastic identity: mean_s_next = mean_s + sub_delta
            mean_s = mean_s + sub_delta.float()
            # Fused stream_mix + layer.routes[1] (zero intermediate streams HBM traffic!)
            skip, x, post = triton_mix_and_mhc(skip, post, sub_delta, _route_logits(mean_s, layer.routes[1]))

            mlp_out = compiled_mlp(layer.canon_c.weight, layer.canon_d.weight, layer.fn.weight, layer.up.weight, layer.down.weight, x, c1, c2, c3)
            mean_s = mean_s + mlp_out.float()
            if i + 1 < len(m.layers):
                skip, x, post = triton_mix_and_mhc(skip, post, mlp_out, _route_logits(mean_s, m.layers[i + 1].routes[0]))

        m._next_tbptt = {"cort": new_cort}
        h_out = mean_s[:, :n0]
        if return_hidden:
            return h_out
        return F.linear(m.norm(h_out), m.embed.weight)

    m.forward = forward_v7
    return m
