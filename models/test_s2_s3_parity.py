"""Fail-closed parity gate for Stage 2 (Triton LexPool) + Stage 3 (Fused Cortex Projs)."""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nicefish_g2_5 import NicefishG2_5_b, safe_l2_norm
from triton_mhc import triton_route
from triton_lexpool import triton_lex_pool
from fast_cortex import patch_cortex_fused_projs
from parity_gate import run_parity


def patch_cam_lexpool(cam):
    def fast_pool(x_emb, ids, seg_mask, lags):
        B, T, D_ = x_emb.shape
        s_tok = cam.idf_prior[ids] + cam.s_ent_net(x_emb).squeeze(-1).float()
        seg = ids.eq(2).to(torch.int32).cumsum(1, dtype=torch.int32)
        good = ids.ne(0) & ids.ne(2)
        pooled = triton_lex_pool(x_emb, s_tok, seg, good, lags[0], len(lags))
        lex_h = cam.w_lex(pooled).view(B, T, 2, cam.d_head)
        return safe_l2_norm(lex_h, dim=-1, eps=1e-8)

    # Note: write_sequence/read_causal pass tok_ids (where pad/eos already replaced with bos=1, so good=ids.ne(0)&ids.ne(2))
    # Wait: in forward(), tok_ids replaced pad/eos with bos=1, so let's pass original ids or use seg_mask!
    # Actually, let's check: in forward(), seg_mask = allowed & win_band, where allowed has good_src = ids.ne(0) & ids.ne(2)!
    # If we pass seg_mask directly or store _cur_seg, _cur_good on model, it's 100% exact!
    cam._pool_lexical_triton = fast_pool


def make_s2_s3_model(state, idf, dev):
    m = NicefishG2_5_b(d_ff=1072, flex=False, use_compile=False, idf_prior=idf).to(dev)
    m.load_state_dict(state)
    m._route = triton_route
    patch_cortex_fused_projs(m.cortex)
    # Wrap cam._pool_lexical using exact seg & good from forward's ids
    orig_fwd = m.forward
    orig_pool = m.cam._pool_lexical

    def fast_pool_with_seg(x_emb, ids, seg_mask, lags):
        B, T, _ = x_emb.shape
        s_tok = m.cam.idf_prior[ids] + m.cam.s_ent_net(x_emb).squeeze(-1).float()
        pooled = triton_lex_pool(x_emb, s_tok, m._cur_seg, m._cur_good, lags[0], len(lags))
        lex_h = m.cam.w_lex(pooled).view(B, T, 2, m.cam.d_head)
        return safe_l2_norm(lex_h, dim=-1, eps=1e-8)

    m.cam._pool_lexical = fast_pool_with_seg

    def wrapped_fwd(ids, block_mask=None, tbptt_state=None, clamp_w16=False):
        n0 = ids.size(1)
        pad_n = (-n0) % 16
        ids_p = torch.nn.functional.pad(ids, (0, pad_n)) if pad_n else ids
        m._cur_seg = ids_p.eq(m.eos).to(torch.int32).cumsum(1, dtype=torch.int32)
        m._cur_good = ids_p.ne(m.pad) & ids_p.ne(m.eos)
        return orig_fwd(ids, block_mask=block_mask, tbptt_state=tbptt_state, clamp_w16=clamp_w16)

    m.forward = wrapped_fwd
    return m, m, None


if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name())
    run_parity(make_s2_s3_model, "Stage1+2+3_mHC_LexPool_FusedCortex")
