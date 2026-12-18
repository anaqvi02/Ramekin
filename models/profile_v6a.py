"""Exact per-component FWD+BWD profiler on TurboV6A (B=64, T=256, M=64 & M=256)."""
import sys, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nicefish_g25b_turbo_v6a import build_turbo_v6a
from fast_backbone import fused_lm_head_ce


def profile_v6a(force_m256=False):
    dev = torch.device("cuda")
    torch.manual_seed(1409)
    idf = torch.load(Path(__file__).resolve().parent / "idf_prior.pt", map_location="cpu", weights_only=True)
    m = build_turbo_v6a(idf, dev, compile_parts=True, flex=True, force_m256=force_m256)
    opt = torch.optim.AdamW(m.parameters(), lr=6e-4, betas=(0.9, 0.95), fused=True, capturable=True)
    B, T = 64, 256
    x = torch.randint(3, 4096, (B, T), device=dev)
    y = torch.randint(3, 4096, (B, T - 16), device=dev)
    bm = m.make_block_mask(x, clamp_w16=False)
    cort_state = {
        "h": torch.zeros(B, 64, 64, device=dev, dtype=torch.float32),
        "F": torch.zeros(B, 64, 16, 16, device=dev, dtype=torch.float32),
        "c": torch.zeros(B, 256, device=dev, dtype=torch.bfloat16),
        "seg": torch.zeros(B, device=dev, dtype=torch.int32),
    }

    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = m.forward(x, bm, tbptt_state={"cort": cort_state}, clamp_w16=False, return_hidden=True)[:, 15:-1]
            loss = fused_lm_head_ce(h, m.norm.weight, m.embed.weight, y, scale=1.0 / y.numel())
            aux = 0.1 * m.stats["diffuse_loss"] + m.stats["repel_loss"]
        (loss + aux).backward()
        opt.step()
    torch.cuda.synchronize()

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
    ) as prof:
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = m.forward(x, bm, tbptt_state={"cort": cort_state}, clamp_w16=False, return_hidden=True)[:, 15:-1]
                loss = fused_lm_head_ce(h, m.norm.weight, m.embed.weight, y, scale=1.0 / y.numel())
                aux = 0.1 * m.stats["diffuse_loss"] + m.stats["repel_loss"]
            (loss + aux).backward()
            opt.step()
        torch.cuda.synchronize()

    print(f"\n=== CUDA Kernel Profile: TurboV6A (B=64, T=256, M={256 if force_m256 else 64}, avg over 3 steps) ===", flush=True)
    events = prof.key_averages()
    total_us = sum(e.device_time_total for e in events)
    print(f"Total GPU kernel time / step: {total_us / 3000.0:.2f} ms", flush=True)
    # Categorize
    cats = {}
    for e in events:
        k = e.key.lower()
        if "mhc" in k or "stream_mix" in k:
            c = "mHC + stream_mix"
        elif "cam_write" in k or "lex_pool" in k:
            c = "DeltaCAM write + lexpool"
        elif "flex_attention" in k or "flash" in k or "sdpa" in k:
            c = "SWA FlexAttention"
        elif "adam" in k or "multi_tensor" in k:
            c = "AdamW"
        elif "gemm" in k or "cutlass" in k or "cublas" in k or "bmm" in k or "mm" in k:
            c = "GEMM / cuBLAS / BMM"
        elif "triton_" in k:
            c = "Inductor Triton fused"
        else:
            c = "Other CUDA"
        cats[c] = cats.get(c, 0.0) + e.device_time_total / 3000.0
    for c, v in sorted(cats.items(), key=lambda kv: -kv[1]):
        print(f"  {c:26s}: {v:6.2f} ms ({100*v/(total_us/3000.0):5.1f}%)", flush=True)
    print("\nTop 25 individual CUDA kernels (ms/step):", flush=True)
    for e in sorted(events, key=lambda x: -x.device_time_total)[:25]:
        print(f"  {e.device_time_total/3000.0:6.2f} ms ({e.count//3:4d} calls) | {e.key[:100]}", flush=True)


if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name(), flush=True)
    profile_v6a(force_m256=False)
    profile_v6a(force_m256=True)
