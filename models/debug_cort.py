import sys, torch, torch.nn.functional as F
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from nicefish_g2_5 import ParallelBlockCortex
from triton_cortex import _cortex_fwd_kernel

dev = torch.device("cuda")
torch.manual_seed(1409); torch.set_float32_matmul_precision("highest")
c = ParallelBlockCortex().to(dev).eval()
B, NB = 2, 1
inp = torch.randn(B, NB, 16, 64, device=dev)
rst = torch.zeros(B, NB, device=dev, dtype=torch.bool)
h0 = torch.randn(B, 64, 64, device=dev)
F0 = torch.randn(B, 64, 16, 16, device=dev)
p, d_ij, B_ij, tau_ij, I_ij, _ = c.precompute_geometry()
geom = (-F.softplus(c.s_dist).view(1,4,1,1)*d_ij.view(1,1,64,64)+B_ij.view(1,1,64,64)).squeeze(0).contiguous()
g_route, g_lat = F.softplus(c.gamma_route), F.softplus(c.gamma_lat)

# Check with F0=0 vs F0!=0 and h0=0 vs h0!=0
for name, hh, ff in [("zero_init", torch.zeros_like(h0), torch.zeros_like(F0)), ("h0_only", h0, torch.zeros_like(F0)), ("full", h0, F0)]:
    with torch.no_grad():
        o_ref, h_ref, F_ref = c._scan_impl(inp, rst, hh.clone(), ff.clone(), tau_ij, geom.unsqueeze(0), I_ij, g_route, g_lat)
    outs_R = torch.empty((B, NB, 1024), device=dev); h_fin = torch.empty_like(h0); F_fin = torch.empty_like(F0)
    h_hist = torch.empty((B, NB, 64, 64), device=dev); F_hist = torch.empty((B, NB, 64, 16, 16), device=dev)
    ht_hist = torch.empty((B, NB, 2, 64, 64), device=dev); scratch = torch.empty((B, 6, 64, 64), device=dev)
    _cortex_fwd_kernel[(B,)](
        inp.contiguous(), rst.to(torch.int8).contiguous(), hh.contiguous(), ff.contiguous(),
        tau_ij.contiguous(), geom, I_ij.contiguous(), g_route, g_lat, c.col_norm.weight.contiguous(),
        c.q_proj.weight.contiguous(), c.k_proj.weight.contiguous(), c.v_drive_proj.weight.contiguous(), c.v_nmda_proj.weight.contiguous(),
        c.w_nmda.weight.contiguous(), c.w_nmda.bias.contiguous(), c.gate_proj.weight[:,:64].contiguous(), c.gate_proj.weight[:,64:].contiguous(), c.gate_proj.bias.contiguous(),
        c.fq_proj.weight.contiguous(), c.f_out_proj.weight.contiguous(), c.fk_proj.weight.contiguous(), c.fv_proj.weight.contiguous(),
        c.fa_proj.weight.squeeze(0).contiguous(), c.fa_proj.bias.squeeze(0), c.fb_proj.weight.squeeze(0).contiguous(), c.fb_proj.bias.squeeze(0),
        outs_R, h_fin, F_fin, h_hist, F_hist, ht_hist, scratch, B, NB=NB, IS_BF16=False, PREC="ieee", num_warps=4, num_stages=1,
    )
    print(name, "outs:", (outs_R-o_ref).abs().max().item(), "h:", (h_fin-h_ref).abs().max().item(), "F:", (F_fin-F_ref).abs().max().item())
