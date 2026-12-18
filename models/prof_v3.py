"""Exact per-module FWD + BWD breakdown of TurboV3 (B=64, T=256)."""
import sys, time
from pathlib import Path
import torch
from torch.profiler import ProfilerActivity, profile, record_function

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nicefish_g25b_turbo_v3 import build_turbo_v3
from triton_ce import triton_cross_entropy

dev = torch.device("cuda")
print("GPU:", torch.cuda.get_device_name())
idf = torch.load(Path(__file__).resolve().parent / "idf_prior.pt", map_location="cpu", weights_only=True)
m = build_turbo_v3(idf, dev, compile_parts=True, flex=True)
opt = torch.optim.AdamW(m.parameters(), lr=6e-4, betas=(0.9, 0.95), fused=True, capturable=True)

# Measure per-module FWD times with CUDA events
ev_pairs = []
def wrap(name, fn):
    def f(*a, **kw):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); out = fn(*a, **kw); e.record()
        ev_pairs.append((name, s, e))
        return out
    return f

m._route = wrap("mHC", m._route)
m._swa = wrap("SWA", m._swa)
m.cortex.write_blocks = wrap("Cortex_W", m.cortex.write_blocks)
m.cortex.read = wrap("Cortex_R", m.cortex.read)
m.cam.write_sequence = wrap("CAM_W", m.cam.write_sequence)
m.cam.read_causal = wrap("CAM_R", m.cam.read_causal)

x = torch.randint(3, 4096, (64, 256), device=dev)
y = torch.randint(3, 4096, (64, 240), device=dev)
bm = m.make_block_mask(x, clamp_w16=False)
cort_state = {
    "h": torch.zeros(64, 64, 64, device=dev, dtype=torch.float32),
    "F": torch.zeros(64, 64, 16, 16, device=dev, dtype=torch.float32),
    "c": torch.zeros(64, 256, device=dev, dtype=torch.bfloat16),
    "seg": torch.zeros(64, device=dev, dtype=torch.int32),
}

times = {k: 0.0 for k in ["mHC", "SWA", "Cortex_W", "Cortex_R", "CAM_W", "CAM_R", "CE", "BWD", "AdamW", "Total"]}
for it in range(15):
    ev_pairs = []
    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        z = m.forward(x, bm, tbptt_state={"cort": cort_state}, clamp_w16=False)[:, 15:-1]
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); loss = triton_cross_entropy(z, y, scale=1.0 / y.numel()); e.record()
        ev_pairs.append(("CE", s, e))
        aux = 0.1 * m.stats["diffuse_loss"] + m.stats["repel_loss"]
    sb, eb = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    sb.record(); (loss + aux).backward(); eb.record()
    ev_pairs.append(("BWD", sb, eb))
    for k in cort_state: cort_state[k].copy_(m._next_tbptt["cort"][k])
    so, eo = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    so.record(); opt.step(); eo.record()
    ev_pairs.append(("AdamW", so, eo))
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) * 1000.0
    if it >= 5:
        times["Total"] += dt
        for nm, s, e in ev_pairs:
            times[nm] += s.elapsed_time(e)

N = 10.0
tot = times["Total"] / N
print(f"\n=== TurboV3 Un-Graphed Breakdown ({16384*1000/tot:.0f} tok/s, {tot:.2f} ms/step, peak={torch.cuda.max_memory_allocated()/2**30:.2f} GiB) ===")
known = sum(times[k] / N for k in times if k != "Total")
for k in ["BWD", "CAM_W", "Cortex_W", "SWA", "mHC", "CAM_R", "Cortex_R", "CE", "AdamW"]:
    v = times[k] / N
    print(f"  {k:<12}: {v:7.2f} ms ({100*v/tot:5.1f}%)")
print(f"  {'MLP/LM/Gap':<12}: {tot-known:7.2f} ms ({100*(tot-known)/tot:5.1f}%)")

# Also run a 2-step CUDA profiler to see top 20 actual GPU kernels (incl. BWD!)
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = m.forward(x, bm, tbptt_state={"cort": cort_state}, clamp_w16=False)[:, 15:-1]
            loss = triton_cross_entropy(z, y, scale=1.0 / y.numel())
            aux = 0.1 * m.stats["diffuse_loss"] + m.stats["repel_loss"]
        (loss + aux).backward()
        opt.step()
    torch.cuda.synchronize()
print("\n=== Top 20 CUDA Kernels (2 steps) ===")
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))
