"""Fused Triton Cross-Entropy (BF16/FP32 logits -> FP32 loss, zero [N, V] FP32 materialization)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _ce_fwd_kernel(
    Logits_ptr, Targets_ptr, Loss_ptr, Lse_ptr,
    N, V: tl.constexpr, BLOCK_V: tl.constexpr,
):
    r = tl.program_id(0)
    if r >= N:
        return
    t = tl.load(Targets_ptr + r)
    if t == -100:
        tl.store(Loss_ptr + r, 0.0)
        tl.store(Lse_ptr + r, 0.0)
        return

    offs = tl.arange(0, BLOCK_V)
    mask = offs < V
    x = tl.load(Logits_ptr + r * V + offs, mask=mask, other=-float("inf")).to(tl.float32)
    m = tl.max(x, axis=0)
    lse = m + tl.log(tl.sum(tl.exp(x - m), axis=0))
    xt = tl.load(Logits_ptr + r * V + t).to(tl.float32)
    tl.store(Loss_ptr + r, lse - xt)
    tl.store(Lse_ptr + r, lse)


@triton.jit
def _ce_bwd_kernel(
    Logits_ptr, Targets_ptr, Lse_ptr, DLoss_ptr, DLogits_ptr,
    N, V: tl.constexpr, scale, BLOCK_V: tl.constexpr,
):
    r = tl.program_id(0)
    if r >= N:
        return
    t = tl.load(Targets_ptr + r)
    offs = tl.arange(0, BLOCK_V)
    mask = offs < V
    if t == -100:
        tl.store(DLogits_ptr + r * V + offs, tl.zeros((BLOCK_V,), dtype=tl.float32), mask=mask)
        return

    x = tl.load(Logits_ptr + r * V + offs, mask=mask, other=-float("inf")).to(tl.float32)
    lse = tl.load(Lse_ptr + r).to(tl.float32)
    dl = tl.load(DLoss_ptr).to(tl.float32) * scale
    p = tl.exp(x - lse)
    dx = (p - tl.where(offs == t, 1.0, 0.0)) * dl
    tl.store(DLogits_ptr + r * V + offs, dx, mask=mask)


class _TritonCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets, scale: float):
        orig_shape = logits.shape
        V = orig_shape[-1]
        x = logits.contiguous().view(-1, V)
        y = targets.contiguous().view(-1)
        N = x.size(0)
        losses = torch.empty((N,), device=x.device, dtype=torch.float32)
        lse = torch.empty((N,), device=x.device, dtype=torch.float32)
        BLOCK_V = triton.next_power_of_2(V)
        _ce_fwd_kernel[(N,)](x, y, losses, lse, N, V=V, BLOCK_V=BLOCK_V, num_warps=8)
        ctx.save_for_backward(x, y, lse)
        ctx.scale = float(scale)
        ctx.orig_shape = orig_shape
        return losses.sum() * ctx.scale

    @staticmethod
    def backward(ctx, d_out):
        x, y, lse = ctx.saved_tensors
        N, V = x.shape
        dx = torch.empty_like(x)
        BLOCK_V = triton.next_power_of_2(V)
        _ce_bwd_kernel[(N,)](x, y, lse, d_out, dx, N, V=V, scale=ctx.scale, BLOCK_V=BLOCK_V, num_warps=8)
        return dx.view(ctx.orig_shape), None, None


def triton_cross_entropy(logits, targets, scale: float = 1.0):
    return _TritonCE.apply(logits, targets, scale)
