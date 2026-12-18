"""Stage 0 compiled profiler + Stage 1 Triton mHC parity & benchmark."""
import statistics as st, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nicefish_g2_5 import NicefishG2_5_b
from triton_mhc import triton_route
from parity_gate import run_parity


def profile_compiled(B, T):
    dev = torch.device("cuda")
    torch.manual_seed(1409)
    idf = torch.load(Path(__file__).resolve().parent / "idf_prior.pt", map_location="cpu", weights_only=True)
    m = NicefishG2_5_b(d_ff=1072, flex=True, use_compile=True, idf_prior=idf).to(dev)
    fwd = torch.compile(m)
    opt = torch.optim.AdamW(m.parameters(), lr=6e-4, betas=(0.9, 0.95), fused=True)
    x = torch.randint(3, 4096, (B, T), device=dev)
    y = torch.randint(3, 4096, (B, T), device=dev)
    bm = m.make_block_mask(x, clamp_w16=False)

    def one_step(tb=None):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = fwd(x, bm, tbptt_state=tb, clamp_w16=False)
            loss = F.cross_entropy(z.reshape(-1, 4096).float(), y.reshape(-1))
            aux = 0.1 * m.stats["diffuse_loss"] + m.stats["repel_loss"]
        (loss + aux).backward()
        opt.step()
        return m._next_tbptt

    tb = None
    for _ in range(10):
        tb = one_step(tb)
    torch.cuda.synchronize()

    ms = []
    for _ in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            tb = one_step(tb)
        torch.cuda.synchronize()
        ms.append((time.perf_counter() - t0) / 30.0 * 1000.0)
    print(f"\n[Stage 0 Compiled] B={B}, T={T}: {st.mean(ms):.2f} ± {st.stdev(ms):.2f} ms/step | {B*T*1000/st.mean(ms):.0f} tok/s | peak={torch.cuda.max_memory_allocated()/2**30:.2f} GiB")

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            tb = one_step(tb)
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=18))


def make_mhc_model(state, idf, dev):
    m = NicefishG2_5_b(d_ff=1072, flex=False, use_compile=False, idf_prior=idf).to(dev)
    m.load_state_dict(state)
    m._route = triton_route
    return m, m, None


if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name())
    run_parity(make_mhc_model, "Stage1_Triton_mHC")
    profile_compiled(64, 256)
    profile_compiled(8, 512)
