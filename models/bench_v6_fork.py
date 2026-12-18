"""Test Multi-Stream Fork/Join (SpatialCortex overlapped with L2 MLP + L3 SWA + L3 DeltaCAM) on TurboV6A."""
import statistics as st, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nicefish_g2_5 import safe_l2_norm, WINDOWS
from triton_lexpool import triton_lex_pool
from triton_stream_mix import triton_stream_mix_and_mean
from fast_backbone import precompute_canon_masks, fused_lm_head_ce
from nicefish_g25b_turbo_v4 import _cam_read_block
from nicefish_g25b_turbo_v5 import build_turbo_v5
from nicefish_g25b_turbo_v6a import _swa_block_v6, _mlp_block_v6, _route_with_mean
from parity_gate import run_parity


def build_turbo_v6_fork(idf_prior, dev, compile_parts=True, flex=True, force_m256=False, max_autotune=False):
    m = build_turbo_v5(idf_prior, dev, compile_parts=compile_parts, flex=flex, force_m256=force_m256)
    mode = "max-autotune-no-cudagraphs" if max_autotune else "default"
    compiled_swa = torch.compile(_swa_block_v6, mode=mode) if (compile_parts and flex) else None
    compiled_mlp = torch.compile(_mlp_block_v6, mode=mode) if compile_parts else _mlp_block_v6
    compiled_cam_read = torch.compile(_cam_read_block, mode=mode) if compile_parts else _cam_read_block
    cam = m.cam
    m._side_stream = torch.cuda.Stream(device=dev)

    def forward_v6_fork(ids, block_mask=None, tbptt_state=None, clamp_w16=False, return_hidden=False):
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
        streams = x_emb.unsqueeze(2).expand(-1, -1, 4, -1)
        mean_s = x_emb.float()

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

        main_s = torch.cuda.current_stream()
        side_s = m._side_stream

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
                # Fork SpatialCortex onto side_s while main_s runs L2 MLP + L3 SWA + L3 DeltaCAM!
                side_s.wait_stream(main_s)
                z.record_stream(side_s)
                with torch.cuda.stream(side_s):
                    c_tok, new_cort, cort_diag = m.cortex.write_blocks(z, seg, good, state=cort_in_state)
            if i in m.cam_layers:
                r_idx = int(i == m.cam_layers[1])
                if i == m.cam_layers[0]:
                    snaps, _, cam_stats = cam.write_sequence(z, x_emb, tok_ids, state=None, segments=seg, seg_mask=None)
                r_cam = compiled_cam_read(
                    z, q_lex_shared, snaps["K"], snaps["V"], snaps["used"], snaps["visible"],
                    cam.r_norms[r_idx].weight, cam.q_ctx_projs[r_idx].weight, cam.out_projs[r_idx].weight, cam.r_gates[r_idx],
                )
                if r_idx == 0:
                    # Join side_s right before consuming c_tok!
                    main_s.wait_stream(side_s)
                    c_tok.record_stream(main_s)
                    m.stats = dict(cam_stats, **cort_diag)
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

    m.forward = forward_v6_fork
    return m


def bench_fork(B, T, force_m256=False, max_autotune=False, label=""):
    dev = torch.device("cuda")
    torch.manual_seed(1409)
    torch.cuda.reset_peak_memory_stats()
    idf = torch.load(Path(__file__).resolve().parent / "idf_prior.pt", map_location="cpu", weights_only=True)
    m = build_turbo_v6_fork(idf, dev, compile_parts=True, flex=True, force_m256=force_m256, max_autotune=max_autotune)
    opt = torch.optim.AdamW(m.parameters(), lr=6e-4, betas=(0.9, 0.95), fused=True, capturable=True)
    x = torch.randint(3, 4096, (B, T), device=dev)
    y = torch.randint(3, 4096, (B, T - 16), device=dev) if T == 256 else torch.randint(3, 4096, (B, T), device=dev)
    bm = m.make_block_mask(x, clamp_w16=False)
    cort_state = {
        "h": torch.zeros(B, 64, 64, device=dev, dtype=torch.float32),
        "F": torch.zeros(B, 64, 16, 16, device=dev, dtype=torch.float32),
        "c": torch.zeros(B, 256, device=dev, dtype=torch.bfloat16),
        "seg": torch.zeros(B, device=dev, dtype=torch.int32),
    }

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = m.forward(x, bm, tbptt_state={"cort": cort_state}, clamp_w16=False, return_hidden=True)
            if T == 256:
                h = h[:, 15:-1]
            loss = fused_lm_head_ce(h, m.norm.weight, m.embed.weight, y, scale=1.0 / y.numel())
            aux = 0.1 * m.stats["diffuse_loss"] + m.stats["repel_loss"]
        (loss + aux).backward()
        for k in cort_state:
            cort_state[k].copy_(m._next_tbptt["cort"][k])
        opt.step()
        return loss

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(5):
            step()
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_l = step()

    torch.cuda.synchronize()
    pk = torch.cuda.max_memory_allocated() / 2**30
    ms = []
    for _ in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            g.replay()
        torch.cuda.synchronize()
        ms.append((time.perf_counter() - t0) / 30.0 * 1000.0)
    print(f"[TurboV6Fork {label}] B={B}, T={T}, M={256 if force_m256 else 64}: {st.mean(ms):.2f} ± {st.stdev(ms):.2f} ms/step | {B*T*1000/st.mean(ms):.0f} tok/s | peak={pk:.2f} GiB", flush=True)
    del g, m, opt
    torch.cuda.empty_cache()


if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name(), flush=True)
    bench_fork(64, 256, force_m256=False, max_autotune=False, label="FORK_M64")
    bench_fork(64, 256, force_m256=True, max_autotune=False, label="FORK_M256")
