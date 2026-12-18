"""Stage 0: Exact Profiler Autopsy of unmodified g2.5_b on RTX 6000 Ada."""
import json, statistics as st, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function

ROOT = Path("/work/ah2naqvi/caldera")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nicefish_g2_5 import NicefishG2_5_b, D, HEADS, KV, DH, WINDOWS


def instrument_model(m):
    """Wrap key submodules with record_function for exact profiler attribution (zero math change)."""
    orig_route = m._route
    orig_swa = m._swa
    orig_cort_w = m.cortex.write_blocks
    orig_cort_r = m.cortex.read
    orig_cam_w = m.cam.write_sequence
    orig_cam_r = m.cam.read_causal

    def w_route(x, proj):
        with record_function("PROF_mHC"):
            return orig_route(x, proj)

    def w_swa(layer, x, mask, kv1, idx, block_mask=None):
        with record_function("PROF_SWA"):
            return orig_swa(layer, x, mask, kv1, idx, block_mask=block_mask)

    def w_cort_w(*a, **kw):
        with record_function("PROF_SpatialCortex"):
            return orig_cort_w(*a, **kw)

    def w_cort_r(*a, **kw):
        with record_function("PROF_SpatialCortex"):
            return orig_cort_r(*a, **kw)

    def w_cam_w(*a, **kw):
        with record_function("PROF_DeltaCAM"):
            return orig_cam_w(*a, **kw)

    def w_cam_r(*a, **kw):
        with record_function("PROF_DeltaCAM"):
            return orig_cam_r(*a, **kw)

    m._route = w_route
    m._swa = w_swa
    m.cortex.write_blocks = w_cort_w
    m.cortex.read = w_cort_r
    m.cam.write_sequence = w_cam_w
    m.cam.read_causal = w_cam_r


def bench_config(B, T, use_compile=True):
    dev = torch.device("cuda")
    torch.manual_seed(1409)
    idf = torch.load(Path(__file__).resolve().parent / "idf_prior.pt", map_location="cpu", weights_only=True)
    m = NicefishG2_5_b(d_ff=1072, flex=True, use_compile=use_compile, idf_prior=idf).to(dev)
    if not use_compile:
        instrument_model(m)
    fwd = torch.compile(m) if use_compile else m
    opt = torch.optim.AdamW(m.parameters(), lr=6e-4, betas=(0.9, 0.95), fused=True)

    x = torch.randint(3, 4096, (B, T), device=dev)
    y = torch.randint(3, 4096, (B, T), device=dev)
    bm = m.make_block_mask(x, clamp_w16=False)

    def one_step(tbptt=None):
        opt.zero_grad(set_to_none=True)
        with record_function("PROF_FWD"):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = fwd(x, bm, tbptt_state=tbptt, clamp_w16=False)
                with record_function("PROF_CrossEntropy"):
                    loss = F.cross_entropy(logits.reshape(-1, 4096).float(), y.reshape(-1))
                aux = 0.1 * m.stats["diffuse_loss"] + m.stats["repel_loss"]
        with record_function("PROF_BWD"):
            (loss + aux).backward()
        with record_function("PROF_AdamW"):
            opt.step()
        return m._next_tbptt

    # Warmup
    state = None
    for _ in range(10):
        state = one_step(state)
    torch.cuda.synchronize()

    # 3 repeats x 30 timed steps
    ms_list, toks_list = [], []
    for _ in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            state = one_step(state)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / 30.0
        ms_list.append(dt * 1000.0)
        toks_list.append((B * T) / dt)
    pk = torch.cuda.max_memory_allocated() / 2**30
    print(f"Config B={B}, T={T}, compile={use_compile}: {st.mean(ms_list):.2f} ± {st.stdev(ms_list):.2f} ms/step | {st.mean(toks_list):.0f} ± {st.stdev(toks_list):.0f} tok/s | peak={pk:.2f} GiB")

    if not use_compile:
        # Profile 5 steps for exact component breakdown
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
            for _ in range(5):
                state = one_step(state)
            torch.cuda.synchronize()
        evts = prof.key_averages()
        total_cpu = sum(e.cpu_time_total for e in evts if e.key == "PROF_FWD" or e.key == "PROF_BWD" or e.key == "PROF_AdamW") / 5000.0
        # Collect self_device_time_total or device_time_total for PROF_ tags
        by_key = {e.key: (e.cpu_time_total / 5000.0, e.device_time_total / 5000.0) for e in evts if e.key.startswith("PROF_")}
        print("Component breakdown (eager instrument, ms/step, CPU_incl / CUDA_incl):")
        for k, (c, g) in sorted(by_key.items(), key=lambda kv: -kv[1][1]):
            print(f"  {k:<20} CPU={c:7.2f} ms | CUDA={g:7.2f} ms")


def main():
    print("GPU:", torch.cuda.get_device_name())
    bench_config(64, 256, use_compile=True)
    bench_config(8, 512, use_compile=True)
    # Also run eager instrumented profile to see exact module % breakdown
    bench_config(64, 256, use_compile=False)
    bench_config(8, 512, use_compile=False)


if __name__ == "__main__":
    main()
