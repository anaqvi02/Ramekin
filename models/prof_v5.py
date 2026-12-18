"""Exact per-module breakdown of TurboV5 (100.97 ms) + M=256 8k benchmarks."""
import statistics as st, sys, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nicefish_g25b_turbo_v5 import build_turbo_v5
from triton_ce import triton_cross_entropy
from test_and_bench_v5 import bench_v5

dev = torch.device("cuda")
print("GPU:", torch.cuda.get_device_name())
idf = torch.load(Path(__file__).resolve().parent / "idf_prior.pt", map_location="cpu", weights_only=True)
m = build_turbo_v5(idf, dev, compile_parts=True, flex=True, force_m256=False)
opt = torch.optim.AdamW(m.parameters(), lr=6e-4, betas=(0.9, 0.95), fused=True, capturable=True)
x = torch.randint(3, 4096, (64, 256), device=dev)
y = torch.randint(3, 4096, (64, 240), device=dev)
bm = m.make_block_mask(x, clamp_w16=False)
cort_state = {
    "h": torch.zeros(64, 64, 64, device=dev, dtype=torch.float32),
    "F": torch.zeros(64, 64, 16, 16, device=dev, dtype=torch.float32),
    "c": torch.zeros(64, 256, device=dev, dtype=torch.bfloat16),
    "seg": torch.zeros(64, device=dev, dtype=torch.int32),
}

# Measure FWD+BWD of isolated components by timing full vs ablated? No, use CUDA events on FWD + total BWD!
ev_pairs = []
def wrap(name, fn):
    def f(*a, **kw):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); out = fn(*a, **kw); e.record()
        ev_pairs.append((name, s, e))
        return out
    return f

m._route = wrap("mHC", m._route)
m.cortex.write_blocks = wrap("Cortex_W", m.cortex.write_blocks)
m.cam.write_sequence = wrap("CAM_W", m.cam.write_sequence)

times = {k: 0.0 for k in ["mHC", "Cortex_W", "CAM_W", "FWD_tot", "BWD_tot", "AdamW"]}
for it in range(15):
    ev_pairs = []
    opt.zero_grad(set_to_none=True)
    sf, ef = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    sb, eb = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    so, eo = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    sf.record()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        z = m.forward(x, bm, tbptt_state={"cort": cort_state}, clamp_w16=False)[:, 15:-1]
        loss = triton_cross_entropy(z, y, scale=1.0 / y.numel())
        aux = 0.1 * m.stats["diffuse_loss"] + m.stats["repel_loss"]
    ef.record()
    sb.record()
    (loss + aux).backward()
    eb.record()
    for k in cort_state: cort_state[k].copy_(m._next_tbptt["cort"][k])
    so.record(); opt.step(); eo.record()
    torch.cuda.synchronize()
    if it >= 5:
        times["FWD_tot"] += sf.elapsed_time(ef)
        times["BWD_tot"] += sb.elapsed_time(eb)
        times["AdamW"] += so.elapsed_time(eo)
        for nm, s, e in ev_pairs:
            times[nm] += s.elapsed_time(e)

N = 10.0
tot = (times["FWD_tot"] + times["BWD_tot"] + times["AdamW"]) / N
print(f"\n=== TurboV5 Event Breakdown (FWD={times['FWD_tot']/N:.2f} + BWD={times['BWD_tot']/N:.2f} + Opt={times['AdamW']/N:.2f} = {tot:.2f} ms) ===")
for k in ["mHC", "Cortex_W", "CAM_W"]:
    print(f"  {k:<12} FWD: {times[k]/N:6.2f} ms")
print(f"  SWA+MLP+CAM_R+CE FWD: {(times['FWD_tot']-times['mHC']-times['Cortex_W']-times['CAM_W'])/N:6.2f} ms")
del m, opt
torch.cuda.empty_cache()

# Now benchmark M=256 and 8k chunks!
bench_v5(64, 256, force_m256=True, label="T256_M256")
bench_v5(8, 512, force_m256=True, label="8k_chunk512_M256")
bench_v5(16, 512, force_m256=True, label="8k_B16_chunk512_M256")
bench_v5(8, 1024, force_m256=True, label="8k_chunk1024_M256")
