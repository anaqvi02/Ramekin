"""nicefish-g2.5_b Turbo V6A: V5 + triton_stream_mix_and_mean + 1D Canon masks + fused_lm_head_ce."""
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention

from nicefish_g2_5 import safe_l2_norm, rotate, D, HEADS, KV, DH, WINDOWS
from triton_mhc import _TritonMHC
from triton_lexpool import triton_lex_pool
from triton_stream_mix import triton_stream_mix_and_mean
from fast_backbone import precompute_canon_masks, fast_canon_filter, fused_lm_head_ce
from nicefish_g25b_turbo_v4 import _cam_read_block
from nicefish_g25b_turbo_v5 import build_turbo_v5


def _swa_block_v6(
    x, c1, c2, c3, block_mask, cos, sin,
    an_w, canon_a_w, qkv_w, canon_b_w, qk_gain, log_temp, sink, g1_w, g1_b, attn_out_w,
    kv1_k, kv1_v, key_logit, vgate_w, vgate_b,
):
    b, n, d = x.shape
    an_x = F.rms_norm(x.float(), (D,), an_w.float(), eps=1e-5).to(x.dtype)
    a = fast_canon_filter(canon_a_w, an_x, c1, c2, c3)
    z = fast_canon_filter(canon_b_w, F.linear(a, qkv_w), c1, c2, c3).view(b, n, HEADS + 2 * KV, DH).transpose(1, 2)
    q, k, v = z[:, :HEADS], z[:, HEADS : HEADS + KV], z[:, HEADS + KV :]
    if kv1_k is None:
        kv1_k, kv1_v = k, v
    else:
        k = torch.lerp(k, kv1_k, key_logit.sigmoid().to(k.dtype))
        v = torch.lerp(v, kv1_v, F.linear(a, vgate_w, vgate_b).sigmoid().transpose(1, 2).unsqueeze(-1).to(v.dtype))
    q = rotate((F.rms_norm(q.float(), (DH,), eps=1e-6) * qk_gain[0]).to(q.dtype), cos.to(q.dtype), sin.to(q.dtype))
    k = rotate((F.rms_norm(k.float(), (DH,), eps=1e-6) * qk_gain[1]).to(k.dtype), cos.to(k.dtype), sin.to(k.dtype))
    q = q * torch.exp(-log_temp).to(q.dtype)[None, :, None, None]
    o, lse = flex_attention(q, k, v, block_mask=block_mask, return_lse=True)
    lse = lse.reshape(b, HEADS, n)
    o = o * torch.sigmoid(lse.float() - sink.float().reshape(1, -1, 1)).unsqueeze(-1).to(o.dtype)
    o = o * F.linear(a, g1_w, g1_b).sigmoid().transpose(1, 2).unsqueeze(-1).to(o.dtype)
    return F.linear(o.transpose(1, 2).reshape(b, n, d), attn_out_w), kv1_k, kv1_v


def _mlp_block_v6(canon_c_w, canon_d_w, fn_w, up_w, down_w, x, c1, c2, c3):
    xf = F.rms_norm(x.float(), (D,), fn_w.float(), eps=1e-5).to(x.dtype)
    a = fast_canon_filter(canon_c_w, xf, c1, c2, c3)
    gate, value = F.linear(a, up_w).chunk(2, -1)
    gv = F.silu(gate) * value
    u = fast_canon_filter(canon_d_w, gv, c1, c2, c3)
    return F.linear(u, down_w)


def _route_with_mean(streams, mean_s, proj):
    with torch.autocast(streams.device.type, enabled=False):
        logits = F.linear(mean_s.float(), proj.weight.float(), proj.bias.float())
    return _TritonMHC.apply(streams, logits)


def build_turbo_v6a(idf_prior, dev, compile_parts=True, flex=True, force_m256=False):
    m = build_turbo_v5(idf_prior, dev, compile_parts=compile_parts, flex=flex, force_m256=force_m256)
    compiled_swa = torch.compile(_swa_block_v6) if (compile_parts and flex) else None
    compiled_mlp = torch.compile(_mlp_block_v6) if compile_parts else _mlp_block_v6
    compiled_cam_read = torch.compile(_cam_read_block) if compile_parts else _cam_read_block
    cam = m.cam

    def forward_v6a(ids, block_mask=None, tbptt_state=None, clamp_w16=False, return_hidden=False):
        n0 = ids.size(1)
        pad_n = (-n0) % 16
        ids_p = F.pad(ids, (0, pad_n)) if pad_n else ids
        n = ids_p.size(1)
        seg = ids_p.eq(m.eos).to(torch.int32).cumsum(1, dtype=torch.int32)
        good = ids_p.ne(m.pad) & ids_p.ne(m.eos)
        m._cur_seg = seg
        m._cur_good = good
        c1, c2, c3 = precompute_canon_masks(seg, good)
        # Only build 2D allowed mask when flex=False (eager parity)
        allowed = None if flex else ((seg[:, :, None].eq(seg[:, None, :]) & good[:, None, :]) | m.diag[:n, :n])

        tok_ids = torch.where(good, ids_p, m.bos)
        x_emb = m.embed(tok_ids)
        streams = x_emb.unsqueeze(2).expand(-1, -1, 4, -1)
        mean_s = x_emb.float()  # exact mean of 4 identical copies of x_emb!

        bm64, bm128 = block_mask if isinstance(block_mask, tuple) else (block_mask, block_mask)
        c_tok = snaps = None
        kv1_k = kv1_v = None
        cort_diag = {}
        new_cort = None
        cort_in_state = tbptt_state["cort"] if tbptt_state is not None else None
        cos_n = m.cos[:n]
        sin_n = m.sin[:n]

        s_tok = cam.idf_prior[tok_ids] + cam.s_ent_net(x_emb).squeeze(-1).float()
        pooled_r = triton_lex_pool(x_emb, s_tok, seg, good, 0, 5)
        q_lex_shared = safe_l2_norm(cam.w_lex(pooled_r).view(ids_p.size(0), n, 2, 32), dim=-1, eps=1e-8)

        for i, layer in enumerate(m.layers):
            bm_i = bm64 if (clamp_w16 or WINDOWS[i] == 64) else bm128
            skip, x, post = _route_with_mean(streams, mean_s, layer.routes[0])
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
            z = x + delta
            if i == 2:
                c_tok, new_cort, cort_diag = m.cortex.write_blocks(z, seg, good, state=cort_in_state)
            if i in m.cam_layers:
                r_idx = int(i == m.cam_layers[1])
                if i == m.cam_layers[0]:
                    snaps, _, cam_stats = cam.write_sequence(z, x_emb, tok_ids, state=None, segments=seg, seg_mask=None)
                    m.stats = dict(cam_stats, **cort_diag)
                r_cam = compiled_cam_read(
                    z, q_lex_shared, snaps["K"], snaps["V"], snaps["used"], snaps["visible"],
                    cam.r_norms[r_idx].weight, cam.q_ctx_projs[r_idx].weight, cam.out_projs[r_idx].weight, cam.r_gates[r_idx],
                )
                z = z + m.cortex.read(c_tok, r_idx) + r_cam
            streams, mean_s = triton_stream_mix_and_mean(skip, post, z - x)
            skip, x, post = _route_with_mean(streams, mean_s, layer.routes[1])
            mlp_out = compiled_mlp(layer.canon_c.weight, layer.canon_d.weight, layer.fn.weight, layer.up.weight, layer.down.weight, x, c1, c2, c3)
            streams, mean_s = triton_stream_mix_and_mean(skip, post, mlp_out)

        m._next_tbptt = {"cort": new_cort}
        h_out = mean_s[:, :n0]
        if return_hidden:
            return h_out
        return F.linear(m.norm(h_out), m.embed.weight)

    m.forward = forward_v6a
    return m
