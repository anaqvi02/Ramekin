"""Standalone FP32 + BF16 forward+backward parity & speed test for triton_cortex_scan."""
import sys, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nicefish_g2_5 as ref_mod
from triton_cortex import triton_cortex_scan


def run_test(dtype, B=4, T=64):
    torch.manual_seed(1234)
    dev = "cuda"
    cortex_ref = ref_mod.ParallelBlockCortex(512).to(dev)
    cortex_tri = ref_mod.ParallelBlockCortex(512).to(dev)
    cortex_tri.load_state_dict(cortex_ref.state_dict())

    cortex_tri._scan_impl = lambda inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat: (
        triton_cortex_scan(cortex_tri, inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat)
    )

    x = torch.randn(B, T, 512, device=dev, dtype=torch.float32) * 0.5
    seg = torch.zeros(B, T, device=dev, dtype=torch.int32)
    seg[:, T // 2:] = 1
    good = torch.ones(B, T, device=dev, dtype=torch.bool)
    h0 = torch.randn(B, 64, 64, device=dev, dtype=torch.float32) * 0.3
    F0 = torch.randn(B, 64, 16, 16, device=dev, dtype=torch.float32) * 0.2
    c0 = torch.randn(B, 256, device=dev, dtype=torch.float32) * 0.1
    seg0 = torch.zeros(B, device=dev, dtype=torch.int32)

    g_out = torch.randn(B, T, 256, device=dev, dtype=torch.float32)

    x_r = x.clone().requires_grad_(True)
    x_t = x.clone().requires_grad_(True)
    st_r = {"h": h0.clone().requires_grad_(True), "F": F0.clone().requires_grad_(True), "c": c0.clone(), "seg": seg0}
    st_t = {"h": h0.clone().requires_grad_(True), "F": F0.clone().requires_grad_(True), "c": c0.clone(), "seg": seg0}

    use_amp = (dtype == torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        out_r, nst_r, diag_r = cortex_ref.write_blocks(x_r, seg, good, state=st_r, use_compile=False)
        loss_r = (out_r.float() * g_out).sum()
    loss_r.backward()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        out_t, nst_t, diag_t = cortex_tri.write_blocks(x_t, seg, good, state=st_t, use_compile=False)
        loss_t = (out_t.float() * g_out).sum()
    loss_t.backward()

    tag = "BF16" if use_amp else "FP32"
    print(f"\n=== {tag} End-to-End ParallelBlockCortex Parity (B={B}, T={T}) ===", flush=True)
    print(f"  out max_abs: {(out_r.float() - out_t.float()).abs().max().item():.3e}")
    print(f"  hf  max_abs: {(nst_r['h'].float() - nst_t['h'].float()).abs().max().item():.3e}")
    print(f"  Ff  max_abs: {(nst_r['F'].float() - nst_t['F'].float()).abs().max().item():.3e}")

    def rel(a, b):
        num = (a.float() - b.float()).norm().item()
        den = max(a.float().norm().item(), 1e-12)
        return num / den

    print(f"  d_x  rel: {rel(x_r.grad, x_t.grad):.3e}")
    print(f"  d_h0 rel: {rel(st_r['h'].grad, st_t['h'].grad):.3e}")
    print(f"  d_F0 rel: {rel(st_r['F'].grad, st_t['F'].grad):.3e}")

    worst_name, worst_rel = "", 0.0
    for (n, pr), (_, pt) in zip(cortex_ref.named_parameters(), cortex_tri.named_parameters()):
        if pr.grad is None and pt.grad is None:
            continue
        r = rel(pr.grad, pt.grad)
        if r > worst_rel:
            worst_rel, worst_name = r, n
        if r > 5e-4:
            print(f"    HIGH {n}: rel={r:.3e} (ref={pr.grad.norm().item():.3e}, tri={pt.grad.norm().item():.3e})")
    print(f"  WORST param: {worst_name} rel={worst_rel:.3e}", flush=True)


def bench(B=64, T=256):
    dev = "cuda"
    cortex = ref_mod.ParallelBlockCortex(512).to(dev)
    cortex._scan_impl = lambda inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat: (
        triton_cortex_scan(cortex, inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat)
    )
    x = torch.randn(B, T, 512, device=dev, dtype=torch.bfloat16, requires_grad=True)
    seg = torch.zeros(B, T, device=dev, dtype=torch.int32)
    good = torch.ones(B, T, device=dev, dtype=torch.bool)

    for _ in range(5):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o, _, _ = cortex.write_blocks(x, seg, good, state=None, use_compile=False)
            o.sum().backward()
        cortex.zero_grad(set_to_none=True)
        x.grad = None
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o, _, _ = cortex.write_blocks(x, seg, good, state=None, use_compile=False)
            o.sum().backward()
        cortex.zero_grad(set_to_none=True)
        x.grad = None
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000 / 20
    print(f"\nBENCH Triton ParallelBlockCortex FWD+BWD (B={B}, T={T}, BF16): {ms:.2f} ms", flush=True)


if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name(), flush=True)
    run_test(torch.float32, B=4, T=64)
    run_test(torch.bfloat16, B=4, T=64)
    bench(B=64, T=256)
