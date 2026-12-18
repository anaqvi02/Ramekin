"""conv_causal vs a per-token reference that respects document boundaries."""
import sys
import torch

sys.path.insert(0, 'models')
import baselines as B

torch.manual_seed(0)
m = B.build('mamba', 'cpu')
rec = next(mod for mod in m.modules() if isinstance(mod, B.Recurrent))
k = B.TAPS
B_, TT, C = 2, 40, B.D * 3      # depthwise conv: one weight per channel of the 3D-wide mix
x = torch.randn(B_, TT, C)


def reference(x, seg):
    """out[b,t] = sum_j w[:,j] x[b,t-j], only when seg[t-j] == seg[t] and t-j >= 0."""
    out = torch.zeros_like(x)
    w = rec.conv                                          # [C, k]
    for b in range(B_):
        for t in range(TT):
            acc = torch.zeros(C)
            for j in range(k):
                s = t - j
                if s >= 0 and seg[b, s] == seg[b, t]:
                    acc = acc + w[:, j] * x[b, s]
            out[b, t] = acc
    return out


for name, seg in [
    ('one doc', torch.zeros(B_, TT, dtype=torch.long)),
    ('two docs', torch.cat((torch.zeros(B_, 15, dtype=torch.long),
                            torch.ones(B_, TT - 15, dtype=torch.long)), 1)),
    ('many docs', torch.arange(TT).div(7, rounding_mode='floor').expand(B_, TT).contiguous()),
]:
    got, _ = rec.conv_causal(x, seg, None, False)
    want = reference(x, seg)
    err = (got - want).abs().max().item()
    print(f'{name:10s} max err {err:.2e} {"ok" if err < 1e-6 else "FAIL"}')

# Cached tail must reproduce the same values as a full pass.
seg = torch.arange(TT).div(9, rounding_mode='floor').expand(B_, TT).contiguous()
full, _ = rec.conv_causal(x, seg, None, False)
cut = 17
head, cache = rec.conv_causal(x[:, :cut], seg[:, :cut], None, True)
tail, _ = rec.conv_causal(x[:, cut:], seg[:, cut:], cache, False)
tail_ok = (tail - full[:, cut:]).abs().max().item() < 1e-4
head_ok = (head - full[:, :cut]).abs().max().item() < 1e-6
print(f'cached tail max err {(tail - full[:, cut:]).abs().max().item():.2e} '
      f'{"ok" if tail_ok and head_ok else "FAIL"}')
