"""100%-exact backbone optimizations for nicefish-g2.5_b:
1. precompute_canon_masks / fast_canon_filter: 1D causal lag masks replacing [B, T, T] mask diagonals.
2. fused_lm_head_ce: chunked RMSNorm + LM head + Triton CE without materializing full [N, V] logits/d_logits.
"""
import torch
import torch.nn.functional as F
import triton

from triton_ce import _ce_bwd_kernel, _ce_fwd_kernel


def precompute_canon_masks(
    seg: torch.Tensor,
    good: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute 1D causal lag masks (c1, c2, c3) of shape [B, T - lag, 1] (bool).

    Mathematically identical to mask.diagonal(-lag, 1, 2).unsqueeze(-1) for all
    SWA windows W >= 16, since lag in {1, 2, 3} is strictly off-diagonal and
    strictly within the window band.
    """
    return (
        ((seg[:, 1:] == seg[:, :-1]) & good[:, :-1]).unsqueeze(-1),
        ((seg[:, 2:] == seg[:, :-2]) & good[:, :-2]).unsqueeze(-1),
        ((seg[:, 3:] == seg[:, :-3]) & good[:, :-3]).unsqueeze(-1),
    )


def fast_canon_filter(
    canon_w: torch.Tensor,
    raw: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    c3: torch.Tensor,
) -> torch.Tensor:
    """Exact 4-tap causal depthwise Canon filter using precomputed 1D lag masks.

    Args:
        canon_w: Depthwise Conv1d weight of shape [C, 1, 4].
        raw: Input activations of shape [B, T, C].
        c1, c2, c3: Precomputed bool lag masks of shape [B, T - 1, 1], [B, T - 2, 1], [B, T - 3, 1].
    """
    taps = canon_w[:, 0, :].to(raw.dtype)
    delta = raw * taps[:, 3]
    delta = delta + F.pad(raw[:, :-1] * taps[:, 2] * c1, (0, 0, 1, 0))
    delta = delta + F.pad(raw[:, :-2] * taps[:, 1] * c2, (0, 0, 2, 0))
    delta = delta + F.pad(raw[:, :-3] * taps[:, 0] * c3, (0, 0, 3, 0))
    return raw + delta


class _FusedLMHeadCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h_final: torch.Tensor,
        norm_w: torch.Tensor,
        embed_w: torch.Tensor,
        targets: torch.Tensor,
        scale: float,
        chunk_size: int,
        lin_dtype: torch.dtype,
    ) -> torch.Tensor:
        D = h_final.size(-1)
        V = embed_w.size(0)
        h_2d = h_final.reshape(-1, D)
        y_1d = targets.reshape(-1)
        N = h_2d.size(0)

        w_lin = embed_w if embed_w.dtype == lin_dtype else embed_w.to(lin_dtype)
        norm_w_f = norm_w.float()
        lse_all = torch.empty((N,), device=h_2d.device, dtype=torch.float32)
        loss_acc = torch.zeros((), device=h_2d.device, dtype=torch.float32)

        if N > 0:
            losses_buf = torch.empty((min(chunk_size, N),), device=h_2d.device, dtype=torch.float32)
            BLOCK_V = triton.next_power_of_2(V)
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                M = end - start
                h_c = h_2d[start:end]
                y_c = y_1d[start:end].contiguous()
                x_c = F.rms_norm(h_c.float(), (D,), norm_w_f, eps=1e-5).to(lin_dtype)
                logits_c = F.linear(x_c, w_lin).contiguous()
                losses_c = losses_buf[:M]
                lse_c = lse_all[start:end]
                _ce_fwd_kernel[(M,)](logits_c, y_c, losses_c, lse_c, M, V=V, BLOCK_V=BLOCK_V, num_warps=8)
                loss_acc = loss_acc + losses_c.sum()

        ctx.save_for_backward(h_final, norm_w, embed_w, targets, lse_all)
        ctx.scale = float(scale)
        ctx.chunk_size = int(chunk_size)
        ctx.lin_dtype = lin_dtype
        return loss_acc * ctx.scale

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        h_final, norm_w, embed_w, targets, lse_all = ctx.saved_tensors
        orig_shape = h_final.shape
        D = orig_shape[-1]
        V = embed_w.size(0)
        h_2d = h_final.reshape(-1, D)
        y_1d = targets.reshape(-1)
        N = h_2d.size(0)

        lin_dtype = ctx.lin_dtype
        chunk_size = ctx.chunk_size
        w_lin = embed_w if embed_w.dtype == lin_dtype else embed_w.to(lin_dtype)
        norm_w_f = norm_w.float()
        d_out_c = d_out.contiguous()

        need_h, need_nw, need_ew = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        d_h_2d = torch.empty_like(h_2d) if need_h else None
        d_norm_w = torch.zeros_like(norm_w, dtype=torch.float32) if need_nw else None
        d_embed_w = torch.zeros_like(embed_w, dtype=torch.float32) if need_ew else None

        if N > 0:
            BLOCK_V = triton.next_power_of_2(V)
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                M = end - start
                h_c = h_2d[start:end]
                y_c = y_1d[start:end].contiguous()
                lse_c = lse_all[start:end]

                # Recompute RMSNorm + LM head for this chunk only.
                h_c_f = h_c.float()
                inv_rms = torch.rsqrt(h_c_f.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
                h_hat = h_c_f * inv_rms
                x_c = (h_hat * norm_w_f).to(lin_dtype)
                logits_c = F.linear(x_c, w_lin).contiguous()

                # In-place CE backward: each program loads its full row before storing.
                _ce_bwd_kernel[(M,)](
                    logits_c, y_c, lse_c, d_out_c, logits_c,
                    M, V=V, scale=ctx.scale, BLOCK_V=BLOCK_V, num_warps=8,
                )
                d_logits_c = logits_c

                if need_ew:
                    d_embed_w.add_(torch.matmul(d_logits_c.t(), x_c))

                if need_h or need_nw:
                    dy_f = torch.matmul(d_logits_c, w_lin).float()
                    if need_nw:
                        d_norm_w.add_((dy_f * h_hat).sum(dim=0))
                    if need_h:
                        g = dy_f * norm_w_f
                        d_h_c = inv_rms * (g - h_hat * (g * h_hat).mean(dim=-1, keepdim=True))
                        d_h_2d[start:end] = d_h_c.to(h_2d.dtype)

        return (
            d_h_2d.view(orig_shape) if need_h else None,
            d_norm_w.to(norm_w.dtype) if need_nw else None,
            d_embed_w.to(embed_w.dtype) if need_ew else None,
            None,
            None,
            None,
            None,
        )


def fused_lm_head_ce(
    h_final: torch.Tensor,
    norm_w: torch.Tensor,
    embed_w: torch.Tensor,
    targets: torch.Tensor,
    scale: float = 1.0,
    chunk_size: int = 2048,
) -> torch.Tensor:
    """Chunked RMSNorm(eps=1e-5) + LM head + Triton Cross-Entropy.

    Never materializes the full [N, V] logits or d_logits tensors in HBM; peak
    logit memory is bounded by [chunk_size, V] (16 MB for 2048 x 4096 BF16).

    Args:
        h_final: Final hidden states of shape [..., D] (e.g. [B, T, 512]).
        norm_w: Final RMSNorm weight of shape [D].
        embed_w: Tied LM head / embedding weight of shape [V, D].
        targets: Target token IDs of shape [...] matching h_final.shape[:-1] (ignore_index=-100).
        scale: Scalar loss multiplier (e.g. 1.0 / targets.numel()).
        chunk_size: Token chunk size along the flattened N dimension (default 2048).
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    D = h_final.size(-1)
    if norm_w.numel() != D or embed_w.size(1) != D:
        raise ValueError(
            f"Dimension mismatch: h_final[..., {D}], norm_w {tuple(norm_w.shape)}, embed_w {tuple(embed_w.shape)}"
        )
    if h_final.numel() // D != targets.numel():
        raise ValueError(
            f"Token count mismatch: h_final has {h_final.numel() // D} tokens, targets has {targets.numel()}"
        )

    if h_final.is_cuda and torch.is_autocast_enabled("cuda"):
        lin_dtype = torch.get_autocast_dtype("cuda")
    else:
        lin_dtype = h_final.dtype

    return _FusedLMHeadCE.apply(h_final, norm_w, embed_w, targets, float(scale), int(chunk_size), lin_dtype)
