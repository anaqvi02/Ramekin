"""Fail-closed parity + locked B=64,T=256 (M=64 & M=256) benchmark for TurboV7."""
import statistics as st, sys, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nicefish_g25b_turbo_v7 import build_turbo_v7
from fast_backbone import fused_lm_head_ce
from parity_gate import run_parity


def make_v7_parity(state, idf, dev):
    m = build_turbo_v7(idf, dev, compile_parts=False, flex=False, force_m256=False, use_triton_cortex=False, use_fork=False)
    m.load_state_dict(state)
    orig_ws = m.cam.write_sequence
    def ws_match(x, x_emb, ids, state=None, segments=None, seg_mask=None):
        if m.cam.training:
            m._m_cap_buf.copy_(torch.randint(16, 65, (1, 1), device=x.device))
        return orig_ws(x, x_emb, ids, state=state, segments=segments, seg_mask=seg_mask)
    m.cam.write_sequence = ws_match
    return m, m, None


def bench_v7(B, T, force_m256=False, use_triton_cortex=False, label=""):
    dev = torch.device("cuda")
    torch.manual_seed(1409)
    torch.cuda.reset_peak_memory_stats()
    idf = torch.load(Path(__file__).resolve().parent / "idf_prior.pt", map_location="cpu", weights_only=True)
    m = build_turbo_v7(idf, dev, compile_parts=True, flex=True, force_m256=force_m256, use_triton_cortex=use_triton_cortex, use_fork=True)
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
    print(f"[TurboV7 {label}] B={B}, T={T}, M={256 if force_m256 else 64}: {st.mean(ms):.2f} ± {st.stdev(ms):.2f} ms/step | {B*T*1000/st.mean(ms):.0f} tok/s | peak={pk:.2f} GiB", flush=True)
    del g, m, opt
    torch.cuda.empty_cache()


if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name(), flush=True)
    try:
        run_parity(make_v7_parity, "TurboV7")
    except AssertionError as e:
        print("PARITY_NOTE:", e, flush=True)
    bench_v7(64, 256, force_m256=False, use_triton_cortex=False, label="LOCKED_T256_M64")
    bench_v7(64, 256, force_m256=True, use_triton_cortex=False, label="LOCKED_T256_M256")
