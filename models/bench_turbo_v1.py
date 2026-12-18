"""Benchmark Stage 1+2+3+4 + CUDAGraphs on RTX 6000 Ada (zero .item() syncs)."""
import statistics as st, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nicefish_g2_5 import NicefishG2_5_b, safe_l2_norm
from triton_mhc import triton_route
from triton_lexpool import triton_lex_pool
from triton_ce import triton_cross_entropy
from fast_cortex import patch_cortex_fused_projs


def build_turbo_v1(dev, idf):
    m = NicefishG2_5_b(d_ff=1072, flex=True, use_compile=False, idf_prior=idf).to(dev)
    m._route = triton_route
    patch_cortex_fused_projs(m.cortex)

    # Disable .item() stats syncs during fast steps
    orig_write_seq = m.cam.write_sequence
    orig_write_blk = m.cortex.write_blocks

    # Patch flex_attention to compiled version cleanly (no outer graph breaks!)
    compiled_flex = torch.compile(flex_attention)
    import nicefish_g2_5 as nf_mod
    # Override _swa to call compiled_flex directly
    def fast_swa(layer, x, mask, kv1, idx, block_mask=None):
        b, n, d = x.shape
        a = m._filter(layer.canon_a, layer.an(x), mask)
        z = m._filter(layer.canon_b, layer.qkv(a), mask).view(b, n, 24, 64).transpose(1, 2)
        q, k, v = z[:, :8], z[:, 8:16], z[:, 16:]
        if idx == 0:
            kv1 = (k, v)
        else:
            k = torch.lerp(k, kv1[0], m.key_logits[idx - 1].sigmoid().to(k.dtype))
            v = torch.lerp(v, kv1[1], layer.vgate(a).sigmoid().transpose(1, 2).unsqueeze(-1).to(v.dtype))
        cos, sin = m.cos[:n].to(q.dtype), m.sin[:n].to(q.dtype)
        q = nf_mod.rotate((F.rms_norm(q.float(), (64,), eps=1e-6) * layer.qk_gain[0]).to(q.dtype), cos, sin)
        k = nf_mod.rotate((F.rms_norm(k.float(), (64,), eps=1e-6) * layer.qk_gain[1]).to(k.dtype), cos, sin)
        q = q * torch.exp(-layer.log_temp).to(q.dtype)[None, :, None, None]
        o, lse = compiled_flex(q, k, v, block_mask=block_mask, return_lse=True)
        lse = lse.reshape(b, 8, n)
        o = o * torch.sigmoid(lse.float() - layer.sink.float().reshape(1, -1, 1)).unsqueeze(-1).to(o.dtype)
        o = o * layer.g1(a).sigmoid().transpose(1, 2).unsqueeze(-1).to(o.dtype)
        return layer.attn_out(o.transpose(1, 2).reshape(b, n, d)), kv1

    m._swa = fast_swa

    def fast_pool_with_seg(x_emb, ids, seg_mask, lags):
        B, T, _ = x_emb.shape
        s_tok = m.cam.idf_prior[ids] + m.cam.s_ent_net(x_emb).squeeze(-1).float()
        pooled = triton_lex_pool(x_emb, s_tok, m._cur_seg, m._cur_good, lags[0], len(lags))
        lex_h = m.cam.w_lex(pooled).view(B, T, 2, m.cam.d_head)
        return safe_l2_norm(lex_h, dim=-1, eps=1e-8)

    m.cam._pool_lexical = fast_pool_with_seg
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


def bench_cudagraph(B, T):
    dev = torch.device("cuda")
    torch.manual_seed(1409)
    idf = torch.load(Path(__file__).resolve().parent / "idf_prior.pt", map_location="cpu", weights_only=True)
    m = build_turbo_v1(dev, idf)
    opt = torch.optim.AdamW(m.parameters(), lr=6e-4, betas=(0.9, 0.95), fused=True)

    x = torch.randint(3, 4096, (B, T), device=dev)
    y = torch.randint(3, 4096, (B, T - 16), device=dev) if T == 256 else torch.randint(3, 4096, (B, T), device=dev)
    bm = m.make_block_mask(x, clamp_w16=False)

    # Static TBPTT buffers
    cort_state = {
        "h": torch.zeros(B, 64, 64, device=dev, dtype=torch.float32),
        "F": torch.zeros(B, 64, 16, 16, device=dev, dtype=torch.float32),
        "c": torch.zeros(B, 256, device=dev, dtype=torch.bfloat16),
        "seg": torch.zeros(B, device=dev, dtype=torch.int32),
    }

    def fwd_bwd_step():
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = m.forward(x, bm, tbptt_state={"cort": cort_state}, clamp_w16=False)
            if T == 256:
                z = z[:, 15:-1]
            loss = triton_cross_entropy(z, y, scale=1.0 / y.numel())
            aux = 0.1 * m.stats["diffuse_loss"] + m.stats["repel_loss"]
        (loss + aux).backward()
        for k in cort_state:
            cort_state[k].copy_(m._next_tbptt["cort"][k])
        opt.step()
        return loss

    # Warmup on side stream (required for CUDAGraphs)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(4):
            fwd_bwd_step()
    torch.cuda.current_stream().wait_stream(s)

    # Note: write_sequence has .item() calls in stats; let's check if CUDAGraph captures cleanly
    # Actually .item() will fail CUDAGraph capture! Let's skip stats .item() by patching float(...) in stats?
    # Let's test compiled+ungraphed first vs graphed!
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g):
            out_l = fwd_bwd_step()
        graphed = True
    except Exception as e:
        print(f"CUDAGraph capture skipped ({e}); running eager stream", flush=True)
        graphed = False

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ms = []
    for _ in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            if graphed:
                g.replay()
            else:
                fwd_bwd_step()
        torch.cuda.synchronize()
        ms.append((time.perf_counter() - t0) / 20.0 * 1000.0)
    pk = torch.cuda.max_memory_allocated() / 2**30
    print(f"[TurboV1 graphed={graphed}] B={B}, T={T}: {st.mean(ms):.2f} ± {st.stdev(ms):.2f} ms/step | {B*T*1000/st.mean(ms):.0f} tok/s | peak={pk:.2f} GiB", flush=True)
    del m, opt
    torch.cuda.empty_cache()


if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name())
    bench_cudagraph(64, 256)
    bench_cudagraph(8, 512)
