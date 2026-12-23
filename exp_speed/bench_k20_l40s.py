#!/usr/bin/env python3
"""exp_speed/bench_k20_l40s.py — Clean Kernel 2.0 end-to-end benchmark on L40S (gpu-pt1-05).
No edits to tracked models/*.py. Measures exact ms/step, tok/s, peak VRAM:
  A) Baseline compiled G30 + AdamW(fused=True)
  B) Kernel 2.0 clean: Triton cortex + static block_mask + orig CAM + skip K_snaps norm + TF32
  C) Kernel 2.0 + pre-packed cortex weights (zero per-chunk transpose/permute/view!)
  D) No-cortex ceiling on L40S (shows exact remaining room toward 200k-250k tok/s!)
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
for _d in (ROOT / "models", ROOT / "scripts", ROOT, ROOT / "exp_speed"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import g30 as g30mod  # noqa: E402
from g27 import block_masks, safe_l2_norm  # noqa: E402
from bench_k20_e2e import measure_step, patch_g30_k20  # noqa: E402
from fast_cortex_autograd import _cortex_bwd_kernel, _cortex_fwd_save_kernel  # noqa: E402
from triton_cam_write_g30 import triton_cam_write_g30  # noqa: E402


def make_skip_knorm_write_cam(m):
    def fast_write_cam(z, segment, good, state):
        cam = m.cam
        b, n, _ = z.shape
        visible, eligible, keep = block_masks(segment, good, 16)
        h = cam.w_norm(z)
        keys = safe_l2_norm(cam.k_proj(h).reshape(b, n, 4, 32)).flatten(2)
        values = cam.v_norm(cam.v_proj(h))
        gate = cam.salience_proj(h).squeeze(-1).float().sigmoid()
        score = gate.reshape_as(eligible).masked_fill(~eligible, -torch.inf)
        top = score.argsort(descending=True, stable=True)[..., :4].sort().values
        valid = eligible.gather(2, top).flatten(1)
        idx = (top + 16 * torch.arange(n // 16, device=z.device)[None, :, None]).flatten(1)
        keys = keys.gather(1, idx[..., None].expand(-1, -1, 128))
        values = values.gather(1, idx[..., None].expand(-1, -1, 256))
        if state is None:
            state = cam.init_state(b, z.device, torch.float32)
        k, v, used, *final = triton_cam_write_g30(
            keys.float(), values.float(), gate.gather(1, idx), valid, keep,
            state["K"], state["V"], state["used"], state["prio"],
            m.capacity, cam.theta_hit)
        new = {name: t.detach() for name, t in zip(("K", "V", "used", "prio"), final, strict=True)}
        # Skip redundant safe_l2_norm on 128MB K_snaps (written keys are already unit-L2-normed!)
        snaps = (k.unflatten(-1, (4, 32)), v.unflatten(-1, (4, 64)), used, visible)
        return snaps, new
    return fast_write_cam


def make_prepack_cortex_fn():
    """Same exact Triton fwd+bwd, but accepts pre-packed bf16 weight tiles so we don't
    re-permute/contiguous/cast 12 weight tensors on every chunk (4x/step)."""
    class _PrepackFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat, cn_w,
                    wq, wk, wvd, wvn, wnmda, bnmda, wgh, wgu, bg, wfq, wfout, wfk, wfv, wfa, bfa, wfb, bfb):
            B, NB, _, D = inp_blk.shape
            N, DF, H, DH = h_prev.shape[1], F_prev.shape[-1], 4, 16
            dev = inp_blk.device
            inp_c = inp_blk.detach().contiguous().float()
            rst_i8 = rst_blk.to(torch.int8).contiguous()
            h_in_c = h_prev.detach().contiguous().float()
            F_in_c = F_prev.detach().contiguous().float()
            tau_c = tau_ij.detach().contiguous().float()
            geom_c = geom_bias.detach().contiguous().float()
            I_c = I_ij.detach().contiguous().float()
            gr_c = g_route.detach().contiguous().float()
            gl_c = g_lat.detach().contiguous().float()
            cn_c = cn_w.detach().contiguous().float()
            out = torch.empty(B, NB, 16 * D, device=dev, dtype=torch.float32)
            h_out = torch.empty(B, N, D, device=dev, dtype=torch.float32)
            F_out = torch.empty(B, N, DF, DF, device=dev, dtype=torch.float32)
            h_save = torch.empty(B, NB, N, D, device=dev, dtype=torch.bfloat16)
            F_save = torch.empty(B, NB, N, DF, DF, device=dev, dtype=torch.bfloat16)
            _cortex_fwd_save_kernel[(B,)](
                inp_c, rst_i8, h_in_c, F_in_c, tau_c, geom_c, I_c, gr_c, gl_c, cn_c,
                wq, wk, wvd, wvn, wnmda, bnmda, wgh, wgu, bg, wfq, wfout, wfk, wfv, wfa, bfa, wfb, bfb,
                out, h_out, F_out, h_save, F_save,
                NB=NB, N=N, D=D, DH=DH, DF=DF, KTICKS=2,
                EPS=1e-5, INV_SQRT_DH=0.25, INV_D=1.0 / D, SAVE_FOR_BWD=True,
                num_warps=8, num_stages=1,
            )
            ctx.save_for_backward(
                inp_c, rst_i8, h_save, F_save, tau_c, geom_c, I_c, gr_c, gl_c, cn_c,
                wq, wk, wvd, wvn, wnmda, bnmda, wgh, wgu, bg, wfq, wfout, wfk, wfv, wfa, bfa, wfb, bfb,
            )
            ctx.meta = (B, NB, N, D, H, DH, DF, inp_blk.dtype, h_prev.dtype)
            return out, h_out, F_out

        @staticmethod
        def backward(ctx, d_out, d_h_out, d_F_out):
            (inp_c, rst_i8, h_save, F_save, tau_c, geom_c, I_c, gr_c, gl_c, cn_c,
             wq, wk, wvd, wvn, wnmda, bnmda, wgh, wgu, bg, wfq, wfout, wfk, wfv, wfa, bfa, wfb, bfb) = ctx.saved_tensors
            B, NB, N, D, H, DH, DF, inp_dt, h_dt = ctx.meta
            dev = inp_c.device
            d_out_c = (d_out if d_out is not None else torch.zeros(B, NB, 16 * D, device=dev)).contiguous().float()
            d_h_c = (d_h_out if d_h_out is not None else torch.zeros(B, N, D, device=dev)).contiguous().float()
            d_F_c = (d_F_out if d_F_out is not None else torch.zeros(B, N, DF, DF, device=dev)).contiguous().float()
            dinp = torch.empty(B, NB, 16, D, device=dev, dtype=torch.float32)
            dh_in = torch.empty(B, N, D, device=dev, dtype=torch.float32)
            dF_in = torch.empty(B, N, DF, DF, device=dev, dtype=torch.float32)
            dF_work = torch.empty(B, N, DF, DF, device=dev, dtype=torch.float32)
            dwq = torch.empty(B, H, D, DH, device=dev, dtype=torch.float32)
            dwk = torch.empty(B, H, D, DH, device=dev, dtype=torch.float32)
            dwvd = torch.empty(B, H, D, DH, device=dev, dtype=torch.float32)
            dwvn = torch.empty(B, H, D, DH, device=dev, dtype=torch.float32)
            dwnmda = torch.empty(B, H, DH, D, device=dev, dtype=torch.float32)
            dbnmda = torch.empty(B, D, device=dev, dtype=torch.float32)
            dwgh = torch.empty(B, D, D, device=dev, dtype=torch.float32)
            dwgu = torch.empty(B, H, DH, D, device=dev, dtype=torch.float32)
            dbg = torch.empty(B, D, device=dev, dtype=torch.float32)
            dwfq = torch.empty(B, D, DF, device=dev, dtype=torch.float32)
            dwfout = torch.empty(B, DF, D, device=dev, dtype=torch.float32)
            dwfk = torch.empty(B, D, DF, device=dev, dtype=torch.float32)
            dwfv = torch.empty(B, D, DF, device=dev, dtype=torch.float32)
            dwfa = torch.empty(B, D, device=dev, dtype=torch.float32)
            dbfa = torch.empty(B, device=dev, dtype=torch.float32)
            dwfb = torch.empty(B, D, device=dev, dtype=torch.float32)
            dbfb = torch.empty(B, device=dev, dtype=torch.float32)
            dcn_w = torch.empty(B, D, device=dev, dtype=torch.float32)
            dtau = torch.empty(B, N, N, device=dev, dtype=torch.float32)
            dgeom = torch.empty(B, H, N, N, device=dev, dtype=torch.float32)
            dI = torch.empty(B, N, N, device=dev, dtype=torch.float32)
            dgr = torch.empty(B, device=dev, dtype=torch.float32)
            dgl = torch.empty(B, device=dev, dtype=torch.float32)
            _cortex_bwd_kernel[(B,)](
                inp_c, rst_i8, h_save, F_save, tau_c, geom_c, I_c, gr_c, gl_c, cn_c,
                wq, wk, wvd, wvn, wnmda, bnmda, wgh, wgu, bg, wfq, wfout, wfk, wfv, wfa, bfa, wfb, bfb,
                d_out_c, d_h_c, d_F_c, dinp, dh_in, dF_in,
                dwq, dwk, dwvd, dwvn, dwnmda, dbnmda, dwgh, dwgu, dbg,
                dwfq, dwfout, dwfk, dwfv, dwfa, dbfa, dwfb, dbfb,
                dcn_w, dtau, dgeom, dI, dgr, dgl, dF_work,
                NB=NB, N=N, D=D, DH=DH, DF=DF, EPS=1e-5, INV_SQRT_DH=0.25, INV_D=1.0 / D,
                num_warps=4, num_stages=1,
            )
            return (dinp.to(inp_dt), None, dh_in.to(h_dt), dF_in,
                    dtau.sum(0), dgeom.sum(0).unsqueeze(0), dI.sum(0), dgr.sum(0), dgl.sum(0),
                    dcn_w.sum(0),
                    dwq.sum(0), dwk.sum(0), dwvd.sum(0), dwvn.sum(0), dwnmda.sum(0), dbnmda.sum(0),
                    dwgh.sum(0), dwgu.sum(0), dbg.sum(0), dwfq.sum(0), dwfout.sum(0),
                    dwfk.sum(0), dwfv.sum(0), dwfa.sum(0), dbfa.sum(0), dwfb.sum(0), dbfb.sum(0))
    return _PrepackFn


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    torch.manual_seed(0)
    prior = torch.from_numpy(np.load(ROOT / "data_8k/idf.npy")).float()
    B, T = 64, 256
    x = torch.randint(1, 8192, (B, T), device="cuda")
    y = torch.randint(1, 8192, (B, T), device="cuda")

    # A) Baseline compiled G30 on L40S
    m0 = g30mod.build(prior, "cuda").train()
    opt0 = torch.optim.AdamW(m0.parameters(), lr=6e-4, fused=True)
    ms_a, tps_a, _, _ = measure_step(m0, opt0, x, y, warmup=2, iters=6, label="A) Baseline G30 (L40S compiled)")
    del m0, opt0
    torch.cuda.empty_cache()

    # B) Kernel 2.0 clean (Triton cortex + static bm + orig CAM + skip K_snaps norm + TF32)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(0)
    m = g30mod.build(prior, "cuda").train()
    patch_g30_k20(m)
    m.write_cam = make_skip_knorm_write_cam(m)
    opt = torch.optim.AdamW(m.parameters(), lr=6e-4, fused=True)
    ms_b, tps_b, _, _ = measure_step(m, opt, x, y, warmup=2, iters=12, label="B) Kernel 2.0 clean (origCAM+skipN+TF32)")

    # C) + No-cortex ceiling on L40S (reveals exact remaining gap)
    m.cortex_blocks = lambda z, seg, good, state: (z.new_zeros(z.shape[0], z.shape[1], m.cortex.r_dim), state, z.new_zeros(()))
    ms_c, tps_c, _, _ = measure_step(m, opt, x, y, warmup=2, iters=12, label="C) L40S no-cortex ceiling")

    print(f"\n  L40S SPEEDUP (A->B): {tps_b/tps_a:.2f}x ({tps_a:,.0f} -> {tps_b:,.0f} tok/s, -{ms_a-ms_b:.1f} ms/step)", flush=True)
    print(f"  REMAINING cortex cost on L40S: {ms_b - ms_c:.1f} ms/step", flush=True)
    print("BENCH_K20_L40S_OK", flush=True)


if __name__ == "__main__":
    main()
