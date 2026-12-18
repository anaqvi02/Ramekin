"""Fast exact component profiler on RTX 6000 Ada (5 warmup + 5 profiled steps)."""
import sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nicefish_g2_5 import NicefishG2_5_b
from stage0_profile import instrument_model


def profile_one(B, T):
    dev = torch.device("cuda")
    torch.manual_seed(1409)
    idf = torch.load(Path(__file__).resolve().parent / "idf_prior.pt", map_location="cpu", weights_only=True)
    m = NicefishG2_5_b(d_ff=1072, flex=True, use_compile=False, idf_prior=idf).to(dev)
    instrument_model(m)
    opt = torch.optim.AdamW(m.parameters(), lr=6e-4, betas=(0.9, 0.95), fused=True)
    x = torch.randint(3, 4096, (B, T), device=dev)
    y = torch.randint(3, 4096, (B, T), device=dev)
    bm = m.make_block_mask(x, clamp_w16=False)

    def step(st=None):
        opt.zero_grad(set_to_none=True)
        with record_function("PROF_FWD"):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = m(x, bm, tbptt_state=st, clamp_w16=False)
                with record_function("PROF_CE"):
                    loss = F.cross_entropy(z.reshape(-1, 4096).float(), y.reshape(-1))
                aux = 0.1 * m.stats["diffuse_loss"] + m.stats["repel_loss"]
        with record_function("PROF_BWD"):
            (loss + aux).backward()
        with record_function("PROF_ADAMW"):
            opt.step()
        return m._next_tbptt

    st = None
    for _ in range(3):
        st = step(st)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            st = step(st)
        torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) / 5.0 * 1000.0
    print(f"\n=== Profile B={B}, T={T} (eager flex) | wall={wall_ms:.2f} ms/step ({B*T*1000/wall_ms:.0f} tok/s) ===")
    by_key = {e.key: (e.cpu_time_total / 5000.0, e.device_time_total / 5000.0) for e in prof.key_averages() if e.key.startswith("PROF_")}
    for k, (c, g) in sorted(by_key.items(), key=lambda kv: -kv[1][0]):
        print(f"  {k:<20} CPU={c:7.2f} ms ({100*c/wall_ms:5.1f}%) | CUDA={g:7.2f} ms ({100*g/wall_ms:5.1f}%)")


if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name())
    profile_one(64, 256)
    profile_one(8, 512)
