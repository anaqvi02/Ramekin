"""Fused Triton 4-Stream Mix + Mean (Exact Fwd + Bwd, single pass over streams)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _stream_mix_fwd_kernel(
    Skip_ptr, Post_ptr, Delta_ptr, StreamsNext_ptr, MeanNext_ptr,
    N, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    n = tl.program_id(0)
    if n >= N:
        return

    idx4 = tl.arange(0, 4)
    post = tl.load(Post_ptr + n * 4 + idx4).to(tl.float32)

    for d0 in tl.static_range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        stream_offs = n * (4 * D) + idx4[:, None] * D + offs_d[None, :]
        tok_offs = n * D + offs_d

        skip = tl.load(Skip_ptr + stream_offs, mask=mask_d[None, :], other=0.0).to(tl.float32)
        delta = tl.load(Delta_ptr + tok_offs, mask=mask_d, other=0.0).to(tl.float32)

        streams_next = skip + post[:, None] * delta[None, :]
        mean_next = 0.25 * tl.sum(streams_next, axis=0)

        tl.store(StreamsNext_ptr + stream_offs, streams_next, mask=mask_d[None, :])
        tl.store(MeanNext_ptr + tok_offs, mean_next, mask=mask_d)


@triton.jit
def _stream_mix_bwd_kernel(
    Post_ptr, Delta_ptr, DStreams_ptr, DMean_ptr,
    DSkip_ptr, DPost_ptr, DDelta_ptr,
    N, D: tl.constexpr, BLOCK_D: tl.constexpr,
    HAS_D_STREAMS: tl.constexpr, HAS_D_MEAN: tl.constexpr,
):
    n = tl.program_id(0)
    if n >= N:
        return

    idx4 = tl.arange(0, 4)
    post = tl.load(Post_ptr + n * 4 + idx4).to(tl.float32)
    dpost = tl.zeros((4,), dtype=tl.float32)

    for d0 in tl.static_range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        stream_offs = n * (4 * D) + idx4[:, None] * D + offs_d[None, :]
        tok_offs = n * D + offs_d

        delta = tl.load(Delta_ptr + tok_offs, mask=mask_d, other=0.0).to(tl.float32)

        if HAS_D_STREAMS and HAS_D_MEAN:
            d_streams = tl.load(DStreams_ptr + stream_offs, mask=mask_d[None, :], other=0.0).to(tl.float32)
            d_mean = tl.load(DMean_ptr + tok_offs, mask=mask_d, other=0.0).to(tl.float32)
            d_tot = d_streams + 0.25 * d_mean[None, :]
        elif HAS_D_STREAMS:
            d_tot = tl.load(DStreams_ptr + stream_offs, mask=mask_d[None, :], other=0.0).to(tl.float32)
        else:
            d_mean = tl.load(DMean_ptr + tok_offs, mask=mask_d, other=0.0).to(tl.float32)
            d_tot = tl.broadcast_to(0.25 * d_mean[None, :], (4, BLOCK_D))

        tl.store(DSkip_ptr + stream_offs, d_tot, mask=mask_d[None, :])
        dpost += tl.sum(d_tot * delta[None, :], axis=1)
        d_delta = tl.sum(d_tot * post[:, None], axis=0)
        tl.store(DDelta_ptr + tok_offs, d_delta, mask=mask_d)

    tl.store(DPost_ptr + n * 4 + idx4, dpost)


class _TritonStreamMixAndMean(torch.autograd.Function):
    @staticmethod
    def forward(ctx, skip, post, delta):
        if skip.ndim != 4 or skip.shape[2] != 4:
            raise ValueError(f"Expected skip shape (B, T, 4, D), got {tuple(skip.shape)}")
        B, T, _, D = skip.shape
        if post.shape != (B, T, 4, 1):
            raise ValueError(f"Expected post shape {(B, T, 4, 1)}, got {tuple(post.shape)}")
        if delta.shape != (B, T, D):
            raise ValueError(f"Expected delta shape {(B, T, D)}, got {tuple(delta.shape)}")

        N = B * T
        skip_flat = skip.contiguous().view(N, 4, D)
        post_flat = post.contiguous().view(N, 4)
        delta_flat = delta.contiguous().view(N, D)

        streams_next = torch.empty((N, 4, D), device=skip.device, dtype=torch.float32)
        mean_next = torch.empty((N, D), device=skip.device, dtype=torch.float32)

        if N > 0:
            _stream_mix_fwd_kernel[(N,)](
                skip_flat, post_flat, delta_flat, streams_next, mean_next,
                N, D=D, BLOCK_D=512, num_warps=8, num_stages=1,
            )

        ctx.save_for_backward(post_flat, delta_flat)
        ctx.meta = (B, T, D, skip.dtype, post.dtype, delta.dtype)
        return streams_next.view(B, T, 4, D), mean_next.view(B, T, D)

    @staticmethod
    def backward(ctx, d_streams_next, d_mean_next):
        if d_streams_next is None and d_mean_next is None:
            return None, None, None

        post_flat, delta_flat = ctx.saved_tensors
        B, T, D, skip_dtype, post_dtype, delta_dtype = ctx.meta
        N = B * T

        has_d_streams = d_streams_next is not None
        has_d_mean = d_mean_next is not None
        # Dummy pointers are never dereferenced when the corresponding constexpr flag is False.
        d_streams_flat = d_streams_next.contiguous().view(N, 4, D) if has_d_streams else post_flat
        d_mean_flat = d_mean_next.contiguous().view(N, D) if has_d_mean else delta_flat

        d_skip = torch.empty((N, 4, D), device=post_flat.device, dtype=skip_dtype)
        d_post = torch.empty((N, 4, 1), device=post_flat.device, dtype=post_dtype)
        d_delta = torch.empty((N, D), device=post_flat.device, dtype=delta_dtype)

        if N > 0:
            _stream_mix_bwd_kernel[(N,)](
                post_flat, delta_flat, d_streams_flat, d_mean_flat,
                d_skip, d_post, d_delta,
                N, D=D, BLOCK_D=512, num_warps=8, num_stages=1,
                HAS_D_STREAMS=has_d_streams, HAS_D_MEAN=has_d_mean,
            )

        return d_skip.view(B, T, 4, D), d_post.view(B, T, 4, 1), d_delta.view(B, T, D)


def triton_stream_mix_and_mean(skip, post, delta):
    """Compute (skip + post * delta.unsqueeze(2), streams_next.mean(2).float()) in one pass."""
    return _TritonStreamMixAndMean.apply(skip, post, delta)
