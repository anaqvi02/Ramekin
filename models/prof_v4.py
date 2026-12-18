"""Profile exact CUDA kernels inside TurboV4 (103.03 ms/step, 159k tok/s)."""
import sys, time
from pathlib import Path
import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nicefish_g25b_turbo_v4 import build_turbo_v4
from triton_ce import triton_cross_entropy

dev = torch.device("cuda")
print("GPU:", torch.cuda.get_device_name())
idf = torch.load(Path(__file__).resolve().parent / "idf_prior.pt", map_location="cpu", weights_only=True)
m = build_turbo_v4(idf, dev, compile_parts=True, flex=True)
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

def step():
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        z = m.forward(x, bm, tbptt_state={"cort": cort_state}, clamp_w16=False)[:, 15:-1]
        loss = triton_cross_entropy(z, y, scale=1.0 / y.numel())
        aux = 0.1 * m.stats["diffuse_loss"] + m.stats["repel_loss"]
    (loss + aux).backward()
    for k in cort_state: cort_state[k].copy_(m._next_tbptt["cort"][k])
    opt.step()

for _ in range(5):
    step()
torch.cuda.synchronize()

with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(3):
        step()
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=22))
