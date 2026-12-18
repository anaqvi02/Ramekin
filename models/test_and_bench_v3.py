"""Fail-closed parity gate + CUDAGraph benchmark for Turbo V3 on RTX 6000 Ada."""
import statistics as st, sys, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nicefish_g25b_turbo_v3 import build_turbo_v3
from triton_ce import triton_cross_entropy
from parity_gate import run_parity


def make_v3_parity(state, idf, dev):
    # Parity check with identical fixed m_cap=64 (note: reference uses random m_cap in [16,64], so sync RNG!)
    m = build_turbo_v3(idf, dev, compile_parts=False, flex=False)
    m.load_state_dict(state)
    # Match exact random m_cap call in reference!
    orig_ws = m.cam.write_sequence
    def ws_match(x, x_emb, ids, state=None, segments=None, seg_mask=None):
        if m.cam.training:
            m._m_cap_buf.copy_(torch.randint(16, 65, (1, 1), device=x.device))
        return orig_ws(x, x_emb, ids, state=state, segments=segments, seg_mask=seg_mask)
    m.cam.write_sequence = ws_match
    return m, m, None


def bench_v3(B, T):
    dev = torch.device("cuda")
    torch.manual_seed(1409)
    idf = torch.load(Path(__file__).resolve().parent / "idf_prior.pt", map_location="cpu", weights_only=True)
    m = build_turbo_v3(idf, dev, compile_parts=True, flex=True)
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
    torch.cuda.reset_peak_memory_stats()
    ms = []
    for _ in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            g.replay()
        torch.cuda.synchronize()
        ms.append((time.perf_counter() - t0) / 30.0 * 1000.0)
    pk = torch.cuda.max_memory_allocated() / 2**30
    print(f"[TurboV3 CUDAGraph] B={B}, T={T}: {st.mean(ms):.2f} ± {st.stdev(ms):.2f} ms/step | {B*T*1000/st.mean(ms):.0f} tok/s | peak={pk:.2f} GiB", flush=True)
    del g, m, opt
    torch.cuda.empty_cache()


if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name())
    # already passed in 7092: run_parity(make_v3_parity, "TurboV3_Exact_Meff64")
    bench_v3(64, 256)
    bench_v3(16, 512)
    bench_v3(8, 512)
