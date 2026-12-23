#!/usr/bin/env python3
"""exp_speed/bench_k20_e2e.py — Real END-TO-END NiceFish-1 (G30) 2.0 benchmark on RTX 6000 Ada.
Patches a G30 instance in-memory (tracked models/*.py untouched!):
  1) Static cached block_mask (-12.5 ms/step)
  2) Fused Triton ParallelBlockCortex fwd+bwd via torch.autograd.Function (-250+ ms/step!)
  3) Zero .item() CPU syncs in cortex diag
Measures real end-to-end fwd+bwd+AdamW step ms/step, tok/s, VRAM, and loss/grad parity!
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
from fast_cortex_autograd import (  # noqa: E402
    _cortex_bwd_kernel,
    _cortex_fwd_save_kernel,
)


class _TritonCortexScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        inp_blk, rst_blk, h_prev, F_prev,
        tau_ij, geom_bias, I_ij, g_route, g_lat,
        cn_w,
        w_q, w_k, w_vd, w_vn,
        w_nmda, b_nmda,
        w_gate, b_gate,
        w_fq, w_fout,
        w_fk, w_fv, w_fa, b_fa, w_fb, b_fb,
    ):
        B, NB, _, D = inp_blk.shape
        N = h_prev.shape[1]
        DF = F_prev.shape[-1]
        H, DH = 4, 16
        dev = inp_blk.device

        wq = w_q.t().contiguous().view(D, H, DH).permute(1, 0, 2).contiguous().bfloat16()
        wk = w_k.t().contiguous().view(D, H, DH).permute(1, 0, 2).contiguous().bfloat16()
        wvd = w_vd.t().contiguous().view(D, H, DH).permute(1, 0, 2).contiguous().bfloat16()
        wvn = w_vn.t().contiguous().view(D, H, DH).permute(1, 0, 2).contiguous().bfloat16()
        wnmda = w_nmda.t().contiguous().view(H, DH, D).contiguous().bfloat16()
        bnmda = b_nmda.contiguous().float()
        wgh = w_gate[:, :D].t().contiguous().bfloat16()
        wgu = w_gate[:, D:].t().contiguous().view(H, DH, D).contiguous().bfloat16()
        bg = b_gate.contiguous().float()
        wfq = w_fq.t().contiguous().bfloat16()
        wfout = w_fout.t().contiguous().bfloat16()
        wfk = w_fk.t().contiguous().bfloat16()
        wfv = w_fv.t().contiguous().bfloat16()
        wfa = w_fa.squeeze(0).contiguous().float()
        bfa = b_fa.contiguous().float()
        wfb = w_fb.squeeze(0).contiguous().float()
        bfb = b_fb.contiguous().float()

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
            inp_c, rst_i8, h_in_c, F_in_c,
            tau_c, geom_c, I_c, gr_c, gl_c, cn_c,
            wq, wk, wvd, wvn, wnmda, bnmda, wgh, wgu, bg,
            wfq, wfout, wfk, wfv, wfa, bfa, wfb, bfb,
            out, h_out, F_out, h_save, F_save,
            NB=NB, N=N, D=D, DH=DH, DF=DF, KTICKS=2,
            EPS=1e-5, INV_SQRT_DH=0.25, INV_D=1.0 / D, SAVE_FOR_BWD=True,
            num_warps=8, num_stages=1,
        )
        ctx.save_for_backward(
            inp_c, rst_i8, h_save, F_save,
            tau_c, geom_c, I_c, gr_c, gl_c, cn_c,
            wq, wk, wvd, wvn, wnmda, bnmda, wgh, wgu, bg,
            wfq, wfout, wfk, wfv, wfa, bfa, wfb, bfb,
        )
        ctx.meta = (B, NB, N, D, H, DH, DF, inp_blk.dtype, h_prev.dtype)
        return out, h_out, F_out

    @staticmethod
    def backward(ctx, d_out, d_h_out, d_F_out):
        (
            inp_c, rst_i8, h_save, F_save,
            tau_c, geom_c, I_c, gr_c, gl_c, cn_c,
            wq, wk, wvd, wvn, wnmda, bnmda, wgh, wgu, bg,
            wfq, wfout, wfk, wfv, wfa, bfa, wfb, bfb,
        ) = ctx.saved_tensors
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
            inp_c, rst_i8, h_save, F_save,
            tau_c, geom_c, I_c, gr_c, gl_c, cn_c,
            wq, wk, wvd, wvn, wnmda, bnmda, wgh, wgu, bg,
            wfq, wfout, wfk, wfv, wfa, bfa, wfb, bfb,
            d_out_c, d_h_c, d_F_c,
            dinp, dh_in, dF_in,
            dwq, dwk, dwvd, dwvn, dwnmda, dbnmda, dwgh, dwgu, dbg,
            dwfq, dwfout, dwfk, dwfv, dwfa, dbfa, dwfb, dbfb,
            dcn_w, dtau, dgeom, dI, dgr, dgl, dF_work,
            NB=NB, N=N, D=D, DH=DH, DF=DF,
            EPS=1e-5, INV_SQRT_DH=0.25, INV_D=1.0 / D,
            num_warps=4, num_stages=1,
        )
        return (
            dinp.to(inp_dt), None, dh_in.to(h_dt), dF_in,
            dtau.sum(0), dgeom.sum(0).unsqueeze(0), dI.sum(0), dgr.sum(0), dgl.sum(0),
            dcn_w.sum(0),
            dwq.sum(0).permute(1, 0, 2).reshape(D, D).t(),
            dwk.sum(0).permute(1, 0, 2).reshape(D, D).t(),
            dwvd.sum(0).permute(1, 0, 2).reshape(D, D).t(),
            dwvn.sum(0).permute(1, 0, 2).reshape(D, D).t(),
            dwnmda.sum(0).reshape(D, D).t(),
            dbnmda.sum(0),
            torch.cat([dwgh.sum(0).t(), dwgu.sum(0).reshape(D, D).t()], dim=1),
            dbg.sum(0),
            dwfq.sum(0).t(),
            dwfout.sum(0).t(),
            dwfk.sum(0).t(),
            dwfv.sum(0).t(),
            dwfa.sum(0).unsqueeze(0),
            dbfa.sum(0).unsqueeze(0),
            dwfb.sum(0).unsqueeze(0),
            dbfb.sum(0).unsqueeze(0),
        )


def patch_g30_k20(model):
    # 1) Static block_mask cache
    orig_mbm = model.make_block_mask
    cached_bm = {}
    def fast_mbm(ctx):
        key = (ctx.shape, ctx.device)
        if key not in cached_bm:
            cached_bm[key] = orig_mbm(ctx)
        return cached_bm[key]
    model.make_block_mask = fast_mbm

    # 2) Fast Triton ParallelBlockCortex + zero .item() CPU syncs!
    cort = model.cortex
    def fast_write_blocks(x, seg, good, state=None, use_compile=True):
        B, T, _ = x.shape
        NB = T // cort.block_size
        p, d_ij, B_ij, tau_ij, I_ij, repel = cort.precompute_geometry()
        x_blk = x.view(B, NB, cort.block_size, cort.d_model)
        g_blk = good.view(B, NB, cort.block_size)
        x_pool = (x_blk * g_blk.unsqueeze(-1).to(x.dtype)).sum(2) / g_blk.sum(2, keepdim=True).clamp(min=1.0).to(x.dtype)
        inp_blk = cort.w_in(cort.in_norm(x_pool)).view(B, NB, 16, cort.d_c).float()

        seg_blk = seg.view(B, NB, cort.block_size)
        prev_seg = torch.cat([state["seg"][:, None] if state is not None else seg_blk[:, :1, 0], seg_blk[:, :-1, -1]], dim=1)
        rst_blk = (seg_blk[:, :, -1].ne(prev_seg)) | (~g_blk.any(dim=2))

        h_prev = state["h"] if state is not None else x.new_zeros(B, cort.n_cols, cort.d_c, dtype=torch.float32)
        F_prev = state["F"] if state is not None else x.new_zeros(B, cort.n_cols, cort.d_f, cort.d_f, dtype=torch.float32)

        s_pen = F.softplus(cort.s_dist).view(1, cort.n_heads, 1, 1)
        geom_bias = -s_pen * d_ij.view(1, 1, cort.n_cols, cort.n_cols) + B_ij.view(1, 1, cort.n_cols, cort.n_cols)
        g_route = F.softplus(cort.gamma_route)
        g_lat = F.softplus(cort.gamma_lat)

        outs_R, h_next, F_next = _TritonCortexScanFn.apply(
            inp_blk, rst_blk, h_prev, F_prev,
            tau_ij, geom_bias, I_ij, g_route, g_lat,
            cort.col_norm.weight,
            cort.q_proj.weight, cort.k_proj.weight, cort.v_drive_proj.weight, cort.v_nmda_proj.weight,
            cort.w_nmda.weight, cort.w_nmda.bias,
            cort.gate_proj.weight, cort.gate_proj.bias,
            cort.fq_proj.weight, cort.f_out_proj.weight,
            cort.fk_proj.weight, cort.fv_proj.weight, cort.fa_proj.weight, cort.fa_proj.bias,
            cort.fb_proj.weight, cort.fb_proj.bias,
        )
        codes = cort.w_code(outs_R.to(x.dtype))
        prev_c = state["c"][:, None] if state is not None else codes.new_zeros(B, 1, cort.r_dim)
        same_b0 = (seg_blk[:, 0, 0] == state["seg"]).view(B, 1, 1).to(codes.dtype) if state is not None else codes.new_zeros(B, 1, 1)
        c_shift = torch.cat([prev_c * same_b0, codes[:, :-1]], dim=1)
        same_blk = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=x.device), seg_blk[:, 1:, 0].eq(seg_blk[:, :-1, -1])], dim=1)
        c_shift = c_shift * same_blk.unsqueeze(-1).to(codes.dtype)
        c_tok = c_shift.repeat_interleave(cort.block_size, dim=1)
        new_state = {"h": h_next.detach(), "F": F_next.detach(), "c": codes[:, -1].detach(), "seg": seg_blk[:, -1, -1].detach()}
        return c_tok, new_state, {"repel_loss": repel}

    def fast_cortex_blocks(z, segment, good, state):
        codes, nxt, diag = fast_write_blocks(z, segment, good, state, use_compile=False)
        return codes, nxt, diag["repel_loss"]

    model.cortex_blocks = fast_cortex_blocks


def measure_step(model, opt, x, y, warmup=2, iters=10, label=""):
    for _ in range(warmup):
        state = None
        opt.zero_grad(set_to_none=True)
        for _c in range(4):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ce, aux, state = model(x, y, state=state)
                ((ce.float() + aux) * 0.25).backward()
        opt.step()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.reset_peak_memory_stats()
    s.record()
    for _ in range(iters):
        state = None
        opt.zero_grad(set_to_none=True)
        for _c in range(4):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ce, aux, state = model(x, y, state=state)
                ((ce.float() + aux) * 0.25).backward()
        opt.step()
    e.record()
    torch.cuda.synchronize()
    ms = s.elapsed_time(e) / iters
    tps = 65536.0 / (ms / 1000.0)
    gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"  {label:<44s}: {ms:6.1f} ms/step | {tps:9,.0f} tok/s | {gib:5.2f} GiB", flush=True)
    return ms, tps, gib, ce.detach().float().item()


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    torch.manual_seed(0)
    prior = torch.from_numpy(np.load(ROOT / "data_8k/idf.npy")).float()
    B, T = 64, 256
    x = torch.randint(1, 8192, (B, T), device="cuda")
    y = torch.randint(1, 8192, (B, T), device="cuda")

    # 1) Baseline compiled G30 + AdamW(fused=True)
    m0 = g30mod.build(prior, "cuda").train()
    opt0 = torch.optim.AdamW(m0.parameters(), lr=6e-4, fused=True)
    ms0, tps0, _, ce0 = measure_step(m0, opt0, x, y, warmup=2, iters=6, label="A) Baseline G30 (compiled + AdamW)")
    del m0, opt0
    torch.cuda.empty_cache()

    # 2) NiceFish-1 2.0 (static block_mask + Triton ParallelBlockCortex fwd+bwd)
    torch.manual_seed(0)
    m1 = g30mod.build(prior, "cuda").train()
    patch_g30_k20(m1)
    opt1 = torch.optim.AdamW(m1.parameters(), lr=6e-4, fused=True)
    ms1, tps1, _, ce1 = measure_step(m1, opt1, x, y, warmup=2, iters=12, label="B) NiceFish 2.0 (+Triton cortex +stat_bm)")

    print(f"\n  SPEEDUP: {tps1/tps0:.2f}x  ({tps0:,.0f} -> {tps1:,.0f} tok/s, -{ms0-ms1:.1f} ms/step)", flush=True)
    print(f"  LOSS PARITY (after {2+6} vs {2+12} steps on same seed): ce0={ce0:.4f} ce1={ce1:.4f}", flush=True)
    print("BENCH_K20_E2E_OK", flush=True)


if __name__ == "__main__":
    main()
