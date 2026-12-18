"""nicefish-g2.5_b Turbo V4: Full compiled SWA + MLP + CAM_read + Triton mHC/LexPool/CE + M_eff=64 + CUDAGraph."""
import math
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention

from nicefish_g2_5 import NicefishG2_5_b, safe_l2_norm, rotate, reference_softmax1, D, HEADS, KV, DH, WINDOWS
from triton_mhc import triton_route
from triton_lexpool import triton_lex_pool
from nicefish_g25b_turbo_v3 import _mlp_block, _cam_step_body


def _filter_fast(canon_w, raw, mask):
    taps = canon_w[:, 0, :].to(raw.dtype)
    delta = raw * taps[:, 3]
    for lag in (1, 2, 3):
        al = mask.diagonal(-lag, 1, 2).unsqueeze(-1)
        delta = delta + F.pad(raw[:, :-lag] * taps[:, 3 - lag] * al, (0, 0, lag, 0))
    return raw + delta


def _swa_block_flex(
    x, mask, block_mask, cos, sin,
    an_w, canon_a_w, qkv_w, canon_b_w, qk_gain, log_temp, sink, g1_w, g1_b, attn_out_w,
    kv1_k, kv1_v, key_logit, vgate_w, vgate_b,
):
    b, n, d = x.shape
    an_x = F.rms_norm(x.float(), (D,), an_w.float(), eps=1e-5).to(x.dtype)
    a = _filter_fast(canon_a_w, an_x, mask)
    z = _filter_fast(canon_b_w, F.linear(a, qkv_w), mask).view(b, n, HEADS + 2 * KV, DH).transpose(1, 2)
    q, k, v = z[:, :HEADS], z[:, HEADS : HEADS + KV], z[:, HEADS + KV :]
    if kv1_k is None:
        kv1_k, kv1_v = k, v
    else:
        k = torch.lerp(k, kv1_k, key_logit.sigmoid().to(k.dtype))
        v = torch.lerp(v, kv1_v, F.linear(a, vgate_w, vgate_b).sigmoid().transpose(1, 2).unsqueeze(-1).to(v.dtype))
    q = rotate((F.rms_norm(q.float(), (DH,), eps=1e-6) * qk_gain[0]).to(q.dtype), cos.to(q.dtype), sin.to(q.dtype))
    k = rotate((F.rms_norm(k.float(), (DH,), eps=1e-6) * qk_gain[1]).to(k.dtype), cos.to(q.dtype), sin.to(q.dtype))
    q = q * torch.exp(-log_temp).to(q.dtype)[None, :, None, None]
    o, lse = flex_attention(q, k, v, block_mask=block_mask, return_lse=True)
    lse = lse.reshape(b, HEADS, n)
    o = o * torch.sigmoid(lse.float() - sink.float().reshape(1, -1, 1)).unsqueeze(-1).to(o.dtype)
    o = o * F.linear(a, g1_w, g1_b).sigmoid().transpose(1, 2).unsqueeze(-1).to(o.dtype)
    return F.linear(o.transpose(1, 2).reshape(b, n, d), attn_out_w), kv1_k, kv1_v


def _cam_read_block(x, q_lex, snaps_K, snaps_V, snaps_used, snaps_vis, r_norm_w, q_ctx_w, out_w, r_gate):
    B, T, _ = x.shape
    n_blocks = T // 16
    M_eff = snaps_K.size(2)
    rn = F.rms_norm(x, (D,), r_norm_w)
    q_ctx = safe_l2_norm(F.linear(rn, q_ctx_w).view(B, T, 2, 32), dim=-1, eps=1e-8)
    q = torch.cat([q_lex, q_ctx], dim=2).view(B, n_blocks, 16, 4, 32)
    qh = safe_l2_norm(q.float(), dim=-1, eps=1e-8)
    Kh = safe_l2_norm(snaps_K.float().view(B, n_blocks, M_eff, 4, 32), dim=-1, eps=1e-8)
    sims_h = torch.einsum("bnshd,bnmhd->bnshm", qh, Kh)
    occ = snaps_used[:, :, None, None, :] >= 0.5
    attn_h = F.softmax(sims_h.masked_fill(~occ, -1e4) / 0.07, dim=-1).to(snaps_V.dtype)
    V_h = snaps_V.view(B, n_blocks, M_eff, 4, 64)
    out = torch.einsum("bnshm,bnmhv->bnshv", attn_h, V_h).reshape(B, T, 256)
    out = out.masked_fill(~snaps_vis, 0.0)
    return F.linear(out, out_w) * torch.sigmoid(r_gate).to(out.dtype)


def _stream_mix(skip, post, delta):
    return skip + post * delta.unsqueeze(2)


def build_turbo_v4(idf_prior, dev, compile_parts=True, flex=True):
    from nicefish_g25b_turbo_v3 import build_turbo_v3
    m = build_turbo_v3(idf_prior, dev, compile_parts=compile_parts, flex=flex)

    compiled_swa = torch.compile(_swa_block_flex) if (compile_parts and flex) else None
    compiled_mlp = torch.compile(_mlp_block) if compile_parts else _mlp_block
    compiled_cam_read = torch.compile(_cam_read_block) if compile_parts else _cam_read_block
    compiled_stream_mix = torch.compile(_stream_mix) if compile_parts else _stream_mix

    cam = m.cam
    def turbo_v4_forward(ids, block_mask=None, tbptt_state=None, clamp_w16=False):
        n0 = ids.size(1)
        pad_n = (-n0) % 16
        ids_p = F.pad(ids, (0, pad_n)) if pad_n else ids
        n = ids_p.size(1)
        seg = ids_p.eq(m.eos).to(torch.int32).cumsum(1, dtype=torch.int32)
        good = ids_p.ne(m.pad) & ids_p.ne(m.eos)
        m._cur_seg = seg
        m._cur_good = good
        allowed = (seg[:, :, None].eq(seg[:, None, :]) & good[:, None, :]) | m.diag[:n, :n]
        tok_ids = torch.where(good, ids_p, m.bos)
        x_emb = m.embed(tok_ids)
        streams = x_emb.unsqueeze(2).expand(-1, -1, 4, -1)

        bm64, bm128 = block_mask if isinstance(block_mask, tuple) else (block_mask, block_mask)
        c_tok = snaps = None
        kv1_k = kv1_v = None
        cort_diag = {}
        new_cort = None
        cort_in_state = tbptt_state["cort"] if tbptt_state is not None else None
        cos_n = m.cos[:n].to(x_emb.dtype)
        sin_n = m.sin[:n].to(x_emb.dtype)

        # Precompute q_lex ONCE for both L3 and L5 readers! (x_emb and tok_ids are identical for L3 and L5!)
        s_tok = cam.idf_prior[tok_ids] + cam.s_ent_net(x_emb).squeeze(-1).float()
        pooled_r = triton_lex_pool(x_emb, s_tok, seg, good, 0, 5)
        q_lex_shared = safe_l2_norm(cam.w_lex(pooled_r).view(ids_p.size(0), n, 2, 32), dim=-1, eps=1e-8)

        for i, layer in enumerate(m.layers):
            win_band = m.band_16 if clamp_w16 else (m.band_64 if WINDOWS[i] == 64 else m.band_128)
            mask = allowed & win_band[:n, :n]
            bm_i = bm64 if (clamp_w16 or WINDOWS[i] == 64) else bm128
            skip, x, post = m._route(streams, layer.routes[0])
            if flex and compiled_swa is not None:
                delta, kv1_k, kv1_v = compiled_swa(
                    x, mask, bm_i, cos_n, sin_n,
                    layer.an.weight, layer.canon_a.weight, layer.qkv.weight, layer.canon_b.weight,
                    layer.qk_gain, layer.log_temp, layer.sink, layer.g1.weight, layer.g1.bias, layer.attn_out.weight,
                    kv1_k, kv1_v,
                    None if i == 0 else m.key_logits[i - 1],
                    None if i == 0 else layer.vgate.weight,
                    None if i == 0 else layer.vgate.bias,
                )
            else:
                delta, kv1_pair = m._swa(layer, x, mask, None if i == 0 else (kv1_k, kv1_v), i, block_mask=bm_i)
                kv1_k, kv1_v = kv1_pair
            z = x + delta
            if i == 2:
                c_tok, new_cort, cort_diag = m.cortex.write_blocks(z, seg, good, state=cort_in_state)
            if i in m.cam_layers:
                r_idx = int(i == m.cam_layers[1])
                if i == m.cam_layers[0]:
                    snaps, _, cam_stats = cam.write_sequence(z, x_emb, tok_ids, state=None, segments=seg, seg_mask=mask)
                    m.stats = dict(cam_stats, **cort_diag)
                r_cam = compiled_cam_read(
                    z, q_lex_shared, snaps["K"], snaps["V"], snaps["used"], snaps["visible"],
                    cam.r_norms[r_idx].weight, cam.q_ctx_projs[r_idx].weight, cam.out_projs[r_idx].weight, cam.r_gates[r_idx],
                )
                z = z + m.cortex.read(c_tok, r_idx) + r_cam
            streams = compiled_stream_mix(skip, post, z - x)
            skip, x, post = m._route(streams, layer.routes[1])
            mlp_out = compiled_mlp(layer.canon_c.weight, layer.canon_d.weight, layer.fn.weight, layer.up.weight, layer.down.weight, x, mask)
            streams = compiled_stream_mix(skip, post, mlp_out)

        m._next_tbptt = {"cort": new_cort}
        return F.linear(m.norm(streams[:, :n0].mean(2)), m.embed.weight)

    m.forward = turbo_v4_forward
    return m
