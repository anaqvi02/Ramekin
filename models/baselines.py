"""25M matched baselines (seed 1409): AR++, Mamba-2 / SSD, Gated DeltaNet.

Packing: the batch is a flat token stream split into documents at every EOS (id 0).
EOS is consumed and predicts the next token, but passes no context to anything after it:
attention is culled at the document boundary, short-conv taps are masked, recurrent
states are zeroed. All three models share this rule, so losses are comparable.

Both recurrences are executed on a padded, chunk-aligned copy of each packed stream with one
batch row per document (split into PAGES documents per batch row when there are more documents
than rows). zarr writes every document zeroes into its own batch slot, so EOS resets, chunk
alignment and the per-document state reset are all exact by construction rather than masked.
The recurrence kernels are arena-local plain PyTorch (see `ssd.py`, `deltanet.py`); no FLA.

Cached inference, logits(x, state): state carries only each row's final document.
"""
import sys

import torch
from torch import nn
from torch.nn import functional as F

# FLA lives in the arena-local lib dir, which job.sh does not put on PYTHONPATH.
sys.path.insert(0, __file__.rsplit('/', 2)[0] + '/.baseline_lib')
from fla.ops.simple_gla import chunk_simple_gla   # noqa: E402
from torch.nn.attention.flex_attention import create_block_mask, flex_attention  # noqa: E402
from triton_ce import triton_cross_entropy       # noqa: E402
from deltanet import chunk_gated_delta           # noqa: E402

D, V, CHUNK, TAPS = 512, 8192, 64, 4
PAGES = 8  # documents per recurrence batch row (chunk-aligned, so any multiple works)


class Norm(nn.Module):
    """Explicit FP32 RMSNorm; torch.nn.RMSNorm is swapped for FLA's fused version on import."""
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # Normalise in fp32 for stability, then come back to the CALLER's dtype. Returning the
        # weight's dtype instead silently promoted flows to fp32 mid-model, which then collided with
        # autocast's bf16 attention (q vs v dtype) and with fp32 weights downstream.
        out = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6))
        return (out * self.weight.float()).to(x.dtype)


class Documents:
    """Document layout of a packed batch (one document per EOS-delimited span)."""
    def __init__(self, x, past):
        b, t = x.shape
        self.t, dev = t, x.device
        reset = x == 0
        self.keep = ~reset[:, 0]  # row 0 continues the row's cached final document
        starts = reset.clone()
        starts[:, 0] = True
        self.cu = F.pad(starts.flatten().nonzero().flatten().int(), (0, 1), value=x.numel())
        self.first = F.pad(starts.sum(1).cumsum(0), (1, 0))  # first document of each row
        i = torch.arange(t, device=dev)
        pos = i - torch.where(reset, i, -past[:, None]).cummax(1).values
        self.pos = pos                                    # position within the document, [b, T]
        self.lengths = pos[:, -1] + 1                     # length of each row's final document
        self.docs = self.cu[1:] - self.cu[:-1]            # true length of every document, [n_docs]
        # Index (in the flattened stream) where each token's document starts. `cu` is ordered by row,
        # but the stream is flattened row-major, so map the per-row counter back through `pos`.
        g = torch.arange(b * t, device=dev).reshape(b, t)
        # Distance back to the row's first token is a plain row-major counter; add the document
        # start and subtract where that document starts in the row, so a negative `pos` is no issue.
        self.start = (g + torch.repeat_interleave(self.cu[:-1], self.docs).view(b, t) - pos).flatten()
        phase = pos.reshape(-1, 1, 1).float() * 100000. ** (-torch.arange(32, device=dev)/32.)
        self.cos, self.sin = phase.cos().bfloat16(), phase.sin().bfloat16()

    def rotate(self, x):
        a, b = x.chunk(2, -1)
        return torch.cat((a*self.cos - b*self.sin, a*self.sin + b*self.cos), -1)

    def causal(self, x, w, starts=None):
        """Depthwise causal conv along the token axis of the packed [total, C] stream:
            out[t] = sum_j w[:, j] * x[t - j]
        A document's first token must not see the tokens before it, so history from before
        `starts[t]` is zeroed: for each tap j, positions with t - j < starts[t] contribute
        nothing. With starts=None (one document) that is just zero padding at the very front.
        """
        assert x.dim() == 2, x.shape
        t, k = x.shape[0], w.shape[1]
        xp = F.pad(x, (0, 0, k - 1, 0))                    # k-1 zero tokens in front
        idx = torch.arange(t, device=x.device)
        out = 0
        for j in range(k):
            src = idx - j                                  # source position of this tap
            tap = xp[j:j + t]
            if starts is not None:
                # A tap is valid only if it lands inside the token's own document.
                tap = tap * (src >= starts)[:, None]
            out = out + w[:, j].unsqueeze(0) * tap
        return out

    def page(self, tokens, lens, fill, pages=PAGES):
        """[total, ...] packed tokens -> [rows, pages*width, ...], zero-filled and chunk-aligned,
        `pages` documents per row, so a row is exactly `pages` slots of width W."""
        rows = (len(lens) + pages - 1) // pages
        width = (max(lens) + CHUNK - 1) // CHUNK * CHUNK
        out = tokens.new_full((rows, pages*width) + tokens.shape[1:], fill)
        s = 0
        for n, L in enumerate(lens):  # `lens` is a Python list, so this is a plain loop
            out[n // pages, (n % pages) * width:(n % pages) * width + L] = tokens[s:s + L]
            s += L
        return out

    def repage(self, rows, lens, pages=PAGES):
        """[rows, pages*width, ...] -> [total, ...]: the inverse, with padding dropped."""
        width = rows.size(1) // pages
        return torch.cat([rows[n // pages, (n % pages) * width:(n % pages) * width + L]
                          for n, L in enumerate(lens)])


class Flash(torch.autograd.Function):
    """Packed varlen FA2 with a left window (SDPA exposes neither)."""
    @staticmethod
    def forward(ctx, q, k, v, cu_q, cu_k, tq, tk, left):
        out, lse, seed, offset, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu_q, cu_k, tq, tk, 0., True, False, window_size_left=left, window_size_right=0)
        ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k, seed, offset)
        ctx.args = tq, tk, left
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, out, lse, cu_q, cu_k, seed, offset = ctx.saved_tensors
        tq, tk, left = ctx.args
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad.contiguous(), q, k, v, out, lse, cu_q, cu_k, tq, tk, 0., True, seed, offset,
            window_size_left=left, window_size_right=0)
        return dq, dk, dv, None, None, None, None, None


def window(q, k, v, seg, left):
    """Sliding causal window, exact across documents: key j is visible to query i only when
    0 <= i - j <= left and `seg[b, i] == seg[b, j]` (`seg` is the document id, [B, T]).

    `q, k, v` are [B, H, T, 64]. flex_attention MUST be wrapped in `torch.compile`: eager flex
    dispatches to `sdpa_dense`, which materialises the whole [B, H, T, T] score matrix (16 GiB of
    fp32 at B=8, T=8192) and OOM'd both smokes, whereas the compiled Triton kernel consumes the
    block mask directly and stays under 1 GiB. It is used instead of flash's own varlen entry
    point because that one returns a NaN key-gradient whenever `window_size_left != -1`.
    """
    b, h, t, _ = q.shape

    def mask(bi, hi, qi, ki):                                      # vectorised over q and k
        return (qi >= ki) & (qi - ki <= left) & (seg[bi, qi] == seg[bi, ki])
    bm = create_block_mask(mask, B=b, H=None, Q_LEN=t, KV_LEN=t, device=q.device)
    return _window(q, k, v, bm)


@torch.compile(dynamic=False)
def _window(q, k, v, bm):
    """flex_attention behind torch.compile -- this is what selects the fused Triton kernel."""
    return flex_attention(q, k, v, block_mask=bm)


class Attention(nn.Module):
    """Causal attention: left=-1 is global, otherwise a window of `left` previous keys."""
    def __init__(self, left):
        super().__init__()
        self.left = left
        self.qkv = nn.Linear(D, 3*D, bias=False)
        self.qn, self.kn = Norm(CHUNK), Norm(CHUNK)
        self.out = nn.Linear(D, D, bias=False)

    def forward(self, x, ids, d, prev, cache):
        # Every windowed layer goes through `window()` (compiled flex_attention), training and
        # cached eval alike: the flash varlen path below is wrong (1.5 absolute) AND NaN-grads the
        # window, so it is only safe for `ar`, whose attention is global and needs no window.
        if self.left >= 0:
            return self.sliding(x, ids), None
        q, k, v = self.qkv(x).reshape(-1, 3, 8, CHUNK).unbind(1)
        # FlashAttention needs q, k and v to share one dtype, and the projection's dtype follows
        # whatever `x` was (bf16 under autocast, fp32 outside it). Convert all three to match.
        tgt = q.dtype
        q, k, v = d.rotate(self.qn(q).to(tgt)), d.rotate(self.kn(k).to(tgt)), v.to(tgt)
        ck, rows = d.cu, [d.t, d.t]
        if prev is not None:
            # Prefix each row's first segment with its cached tail (whole final document if short).
            pk, pv, valid = prev
            p = pk.size(1)
            n = valid * d.keep
            mask = torch.arange(p, device=x.device) >= p - n[:, None]
            mask = F.pad(mask, (0, d.t), value=True).flatten().nonzero().flatten()
            def prepend(old, new):
                return torch.cat((old, new.view(len(n), d.t, 8, CHUNK)), 1).flatten(0, 1)[mask]
            k, v = prepend(pk, k), prepend(pv, v)
            extra = torch.zeros_like(ck)
            extra[d.first[:-1] + 1] = n.int()
            ck = ck + extra.cumsum(0, dtype=torch.int32)
            rows[0] += p
            rows[1] += p
        size = rows[0] if self.left < 0 else self.left
        rows[1] = min(size, rows[1])
        y = Flash.apply(q, k, v, d.cu, ck, rows[0], rows[1], self.left)
        state = None
        if cache:
            # Last min(window, length) keys/values of each row's final document.
            idx = ck[d.first[1:]].long()[:, None] - torch.arange(size, 0, -1, device=x.device)
            state = k[idx.clamp_min(0)], v[idx.clamp_min(0)], d.lengths.clamp_max(size)
        return self.out(y.view_as(x)), state


    def sliding(self, x, ids):
        """Windowed causal attention for a packed [B,T,D] tensor, with exact document isolation.

        Each row is the packed stream, so EOS tokens (id 0) can sit anywhere in it and a document
        may be shorter than the window. `seg = cumsum(ids == 0)` is the document id of each token,
        so `window()` keeps key j only for query i in the same document and within `left` tokens.
        """
        b, t, _ = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, 8, CHUNK).permute(2, 0, 3, 1, 4).unbind(0)
        y = window(self.qn(q), self.kn(k), v, (ids == 0).long().cumsum(1), self.left)
        return self.out(y.permute(0, 2, 1, 3).reshape(b, t, D))


class Recurrent(nn.Module):
    """Mamba-2 SSD (delta=False) or Gated DeltaNet (delta=True): in-proj, short conv,
    gated recurrent mix, gated output norm, out-proj.

    SSD is true Mamba-2 multi-head: 16 heads of B (512), x (32) and C (512) each, a state of
    16x32 per head, one dt per head, `skip` re-scaling x, head-wise RMSNorm on the output.
    GDN is 8 heads of 64 with a v-head q/k L2 normalisation.
    """
    def __init__(self, delta):
        super().__init__()
        self.delta = delta
        self.h = h = 8 if delta else 16
        c = self.channels = 3*D  # conv width: q,k,v (GDN) or B,x,C (SSD)
        self.conv = nn.Parameter(torch.empty(c, TAPS).uniform_(-.5, .5))
        self.proj = nn.Linear(D, c + D + (2 * h if delta else h), bias=False)  # + z, + dt (and beta for GDN)
        self.log_a = nn.Parameter(torch.empty(h).uniform_(1, 16).log())
        dt = torch.empty(h).uniform_(-6.908, -2.303).exp()
        self.dt_bias = nn.Parameter(dt.expm1().log())
        self.skip = None if delta else nn.Parameter(torch.ones(h))
        self.norm = Norm(D // h if delta else 32)  # wide SSD head needs a 32-wide normaliser
        self.out = nn.Linear(D, D, bias=False)

    def forward(self, x, ids, d, prev, cache):
        """Strictly batch-first: x is [B, T, D] and every layer works directly on [B, T, ...].
        Documents are delimited only by EOS (token 0): the short conv never taps across one, and the
        recurrence decays to exactly 0 at one. No paging, no cu_seqlens, no gather."""
        B, TT, _ = x.shape
        conv_prev, rec_prev = prev if prev is not None else (None, None)
        # x is a hidden state [B,T,D], so "is this token an EOS" comes from the ids: a token is one
        # iff its whole embedding row is zero. Collapse the feature axis before anything else.
        eos = ids == 0                                            # [B, T], token 0 is EOS
        seg = eos.long().cumsum(1)                                # document id of each token
        proj = self.proj(x)                                       # [B, T, 3D + D + h]
        # Short conv over the first `channels` features, tap j = x[t - j], masked at document starts.
        mixed, conv_state = self.conv_causal(F.silu(proj[..., :self.channels]),
                                             seg, conv_prev, cache)
        u = torch.cat((mixed, proj[..., self.channels:]), -1)
        src, z, gates = u.split([self.channels, D, 2 * self.h if self.delta else self.h], -1)
        dt = F.softplus(gates[..., :self.h].float() + self.dt_bias)   # [B,T,h]
        g = -self.log_a.exp() * dt                                    # per-token log decay, <= 0
        # An EOS token starts a new document, so its own decay is -inf, but the value must stay
        # finite and small: FLA forms exp(+cumulative decay) inside a 64-token chunk, so the sum
        # over one chunk has to keep |G| well under 88 or exp() overflows FP32 (max 3.4e38).
        #   * EOS decay is -15, not -1e4 (at -1e4 the backward's exp overflowed to inf and
        #     0 * inf became a NaN gradient);
        #   * non-EOS decay is floored at -1.1/token: the worst 64-token chunk is 64 * -1.1 = -70.4,
        #     plus -15 for an EOS token gives -85.4, so exp(+85.4) = 8e36 still fits FP32. A floor of
        #     -1.1 is exp(-1.1) = 0.33 per token, i.e. an effective memory under 3 tokens, so it never
        #     binds for a model that wants long context; it only stops runaway decay from NaN-ing.
        g = torch.where(eos[..., None], torch.full_like(g, -15.0), g.clamp_min(-1.1))
        beta = gates[..., self.h:].float().sigmoid() if self.delta else None
        if self.delta:
            # [B,T,H,64] -> [B,H,T,64], the heads-first layout the chunked GDN kernel works in.
            q, k, v = (p.reshape(B, TT, self.h, 64).transpose(1, 2) for p in src.split([D, D, D], -1))
            l2 = lambda t: (t.float() / t.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)).to(t.dtype)
            y, rec = chunk_gated_delta(l2(q), l2(k), v, g.transpose(1, 2), beta.transpose(1, 2),
                                      output_final_state=cache, initial_state=rec_prev, seg=seg)
            y = y.transpose(1, 2).contiguous()                    # back to [B,T,H,64]
        else:
            bb, xx, cc = (p.reshape(B, TT, self.h, D // self.h) for p in src.split([D, D, D], -1))
            # chunk_simple_gla is exactly the Mamba-2 SSD recurrence: A is scalar per head, so
            # g = dt*A is one log-decay per head and token. Batch-first [B,T,H,K] with no cu_seqlens;
            # the EOS decay above is what resets the state between documents.
            y, rec = chunk_simple_gla(q=cc, k=bb, v=xx * dt[..., None], g=g, scale=1.0,
                                      output_final_state=cache,
                                      initial_state=rec_prev)
            y = y + self.skip[None, None, :, None] * xx            # D*residual on the un-dt'd x
        y = self.norm(y) * F.silu(z.reshape(B, TT, self.h, -1))    # [B,T,H,hd]
        return self.out(y.reshape(B, TT, D)), ((conv_state, rec) if cache else None)

    def conv_causal(self, x, seg, prev, cache):
        """Depthwise causal conv of width TAPS along time on [B, T, C]:
            out[b,t] = sum_j w[:, j] * x[b, t-j]
        Tap j is dropped unless t-j is in the same document as t (`seg[t] == seg[t-j]`), so nothing
        crosses an EOS. The first TAPS-1 inputs of the call come from the cache when there is one."""
        B, TT, C = x.shape
        k = TAPS
        # The k-1 inputs before this call: the cached tail when there is one, else zeros. `seg_prev`
        # says which document each of those cached tokens belonged to (-1 = "no history").
        if prev is None:
            # No history: the k-1 tokens before this call belong to document -1, which no real
            # document ever has, so every tap into them is dropped by the (seg == src) test.
            hist = x.new_zeros(B, k - 1, C)
            sprev = torch.full((B, k - 1), -1, dtype=seg.dtype, device=seg.device)
        else:
            hist, snew = prev[0], prev[1]
            # Cached ids were numbered from the previous call, so rebase them onto this one. The
            # cached call's last token and this call's first are the same document iff the first is
            # not itself a reset, i.e. seg starts at 0; otherwise everything cached is older (-1).
            base = torch.where(seg[:, :1] == 0, snew[:, -1:], snew[:, -1:] - 1)
            sprev = snew - base
        xf = torch.cat((hist, x), 1)                               # [B, (k-1) + T, C]
        sf = torch.cat((sprev, seg), 1)                            # [B, (k-1) + T]
        out = 0
        for j in range(k):
            tap = xf[:, k - 1 - j:k - 1 - j + TT]                  # x[t - j]
            src = sf[:, k - 1 - j:k - 1 - j + TT]                  # its document id
            out = out + self.conv[:, j].unsqueeze(0) * tap * (seg == src)[..., None]
        # Always cache exactly k-1 tokens, even when this call is shorter (a 1-token decode step
        # right after a fresh prompt): pad in front with "no history" so the next call's taps line up.
        if not cache:
            return out, None
        tail_x, tail_s = x[:, -(k - 1):], seg[:, -(k - 1):]
        pad = k - 1 - tail_x.size(1)
        if pad > 0:
            tail_x = F.pad(tail_x, (0, 0, pad, 0))
            tail_s = F.pad(tail_s, (pad, 0), value=-1)
        return out, (tail_x, tail_s)


class Block(nn.Module):
    def __init__(self, name, layer):
        super().__init__()
        # Tuned hidden width, chosen per model so total parameters sit at 25M.
        ff = {'ar': 1568, 'mamba': 1448, 'delta': 1449}[name]
        self.pre = Norm(D)
        self.mix = (Attention(-1 if name == 'ar' else 127) if name == 'ar' or layer in (2, 5)
                    else Recurrent(name == 'delta'))
        self.post = Norm(D)
        self.up = nn.Linear(D, 2*ff, bias=False)
        self.down = nn.Linear(ff, D, bias=False)

    def forward(self, x, ids, docs, prev, cache):
        y, state = self.mix(self.pre(x), ids, docs, prev, cache)
        x = x + y
        a, b = self.up(self.post(x)).chunk(2, -1)
        return x + self.down(F.silu(a)*b), state


class Baseline(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.embed = nn.Embedding(V, D)
        nn.init.normal_(self.embed.weight, std=.02)
        self.layers = nn.ModuleList(Block(name, i) for i in range(6))
        self.norm = Norm(D)

    @torch.autocast('cuda', dtype=torch.bfloat16)
    def _run(self, x, state, cache):
        past, states = state if state is not None else (x.new_zeros(x.size(0), dtype=torch.long), [None]*6)
        docs = Documents(x, past)
        h = self.embed(x)
        new = []
        for layer, prev in zip(self.layers, states, strict=True):
            h, s = layer(h, x, docs, prev, cache)
            new.append(s)
        return F.linear(self.norm(h), self.embed.weight), (docs.lengths, new)

    @torch.no_grad()
    def logits(self, x, state=None):
        """(BF16 logits [B,T,V], state) for next-token prediction; state=None is a fresh prompt."""
        return self._run(x, state, True)

    def forward(self, x, labels, state=None):
        logits, _ = self._run(x, state, False)
        loss = triton_cross_entropy(logits, labels) / labels.ne(-100).sum().clamp_min(1)
        return loss, loss.new_zeros(()), None


def build(name, device):
    if name not in ('ar', 'mamba', 'delta'):
        raise ValueError(f'unknown baseline {name!r}')
    return Baseline(name).to(device)

if __name__ == '__main__':
    for n in ('ar', 'mamba', 'delta'):
        m = build(n, 'cpu')
        print(n, sum(p.numel() for p in m.parameters() if p.requires_grad), flush=True)
