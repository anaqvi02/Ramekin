"""Verify _cortex_fwd_kernel exact FP32 parity and measure FWD speedup (29.7 ms -> ? ms)."""
import sys, time
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nicefish_g2_5 import ParallelBlockCortex
from triton_cortex import _cortex_fwd_kernel

dev = torch.device("cuda")
print("GPU:", torch.cuda.get_device_name())
torch.manual_seed(1409)
torch.set_float32_matmul_precision("highest")
c = ParallelBlockCortex().to(dev).eval()

for B, NB, is_bf16 in [(4, 8, False), (64, 32, True)]:
    inp = torch.randn(B, NB, 16, 64, device=dev)
    rst = torch.rand(B, NB, device=dev) < 0.1
    h0 = torch.randn(B, 64, 64, device=dev)
    F0 = torch.randn(B, 64, 16, 16, device=dev)
    p, d_ij, B_ij, tau_ij, I_ij, _ = c.precompute_geometry()
    s_pen = F.softplus(c.s_dist).view(1, 4, 1, 1)
    geom = (-s_pen * d_ij.view(1, 1, 64, 64) + B_ij.view(1, 1, 64, 64)).squeeze(0).contiguous()
    g_route = F.softplus(c.gamma_route)
    g_lat = F.softplus(c.gamma_lat)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=is_bf16):
        o_ref, h_ref, F_ref = c._scan_impl(inp, rst, h0.clone(), F0.clone(), tau_ij, geom.unsqueeze(0), I_ij, g_route, g_lat)

    outs_R = torch.empty((B, NB, 1024), device=dev, dtype=torch.float32)
    h_fin = torch.empty((B, 64, 64), device=dev, dtype=torch.float32)
    F_fin = torch.empty((B, 64, 16, 16), device=dev, dtype=torch.float32)
    h_hist = torch.empty((B, NB, 64, 64), device=dev, dtype=torch.float32)
    F_hist = torch.empty((B, NB, 64, 16, 16), device=dev, dtype=torch.float32)
    ht_hist = torch.empty((B, NB, 2, 64, 64), device=dev, dtype=torch.float32)
    scratch = torch.empty((B, 6, 64, 64), device=dev, dtype=torch.float32)

    wg_h = c.gate_proj.weight[:, :64].contiguous()
    wg_u = c.gate_proj.weight[:, 64:].contiguous()

    def run_tri():
        _cortex_fwd_kernel[(B,)](
            inp.contiguous(), rst.to(torch.int8).contiguous(), h0.contiguous(), F0.contiguous(),
            tau_ij.contiguous(), geom, I_ij.contiguous(), g_route, g_lat,
            c.col_norm.weight.contiguous(),
            c.q_proj.weight.contiguous(), c.k_proj.weight.contiguous(), c.v_drive_proj.weight.contiguous(), c.v_nmda_proj.weight.contiguous(),
            c.w_nmda.weight.contiguous(), c.w_nmda.bias.contiguous(), wg_h, wg_u, c.gate_proj.bias.contiguous(),
            c.fq_proj.weight.contiguous(), c.f_out_proj.weight.contiguous(),
            c.fk_proj.weight.contiguous(), c.fv_proj.weight.contiguous(),
            c.fa_proj.weight.squeeze(0).contiguous(), c.fa_proj.bias.squeeze(0),
            c.fb_proj.weight.squeeze(0).contiguous(), c.fb_proj.bias.squeeze(0),
            outs_R, h_fin, F_fin, h_hist, F_hist, ht_hist, scratch,
            B, NB=NB, IS_BF16=is_bf16, PREC=("tf32" if is_bf16 else "ieee"), num_warps=4, num_stages=1,
        )

    run_tri()
    torch.cuda.synchronize()
    print(f"[B={B}, NB={NB}, bf16={is_bf16}] max_abs outs_R={(outs_R - o_ref).abs().max().item():.2e} | h={(h_fin - h_ref).abs().max().item():.2e} | F={(F_fin - F_ref).abs().max().item():.2e}")

    if B == 64:
        for _ in range(5): run_tri()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50): run_tri()
        torch.cuda.synchronize()
        print(f"Persistent Triton SpatialCortex FWD (B=64, NB=32, BF16): {(time.perf_counter()-t0)/50*1000:.2f} ms (was 29.71 ms!)")
