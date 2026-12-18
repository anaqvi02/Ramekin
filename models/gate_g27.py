"""Synthetic correctness, leakage and timing checks. No optimizer or training data."""
import sys
import statistics
import time
import torch
from g27 import build


def tokens(b, n, low=1, high=8192):
    return torch.randint(low, high, (b, n), device='cuda')


@torch.no_grad()
def compare(oracle, fast, b, n, dtype, label):
    seg = torch.arange(n, device='cuda') // 5
    x = tokens(b, n).masked_fill(seg.eq(n // 10), 0)
    y = tokens(b, n).masked_fill(seg.eq(n // 3), -100)
    state = rstate = None
    for step in range(3):
        if step:
            x = x.roll(-7, 1).masked_fill(seg.eq(9), 0)
            y = y.roll(-7, 1).masked_fill(seg.eq(13), -100)
        oracle.eager, fast.eager = True, False
        ref = oracle(x, y, rstate)
        got = fast(x, y, state)
        rstate, state = ref[2], got[2]
        print(label, step, 'ce', round(ref[0].item(), 6), round(got[0].item(), 6),
              'rel', abs(ref[0]-got[0]).item()/ref[0].item(), 'aux rel', abs(ref[1]-got[1]).item()/ref[1].item())
        compare.last = (abs(ref[0]-got[0]).item()/ref[0].item(), max((rstate[g][k]-state[g][k]).abs().max().item() for g in state for k in state[g]))
        assert compare.last[0] < 2e-2


def parity(m):
    x, y = tokens(4, 32), tokens(4, 32)
    x[0, 11] = 0
    y[:, 7] = -100
    torch.backends.cuda.matmul.allow_tf32 = False
    def run(eager):
        m.eager = eager
        m.zero_grad(set_to_none=True)
        ce, aux, state = m(x, y)
        assert all(not t.requires_grad for group in state.values() for t in group.values())
        (ce + aux).backward()
        print('eager', eager, 'ce', ce.item(), 'aux', aux.item())
        return ce.item() + aux.item(), {k: p.grad for k, p in m.named_parameters()}, state
    ref, rg, rs = run(True)
    fast, fg, fs = run(False)
    tiny = torch.stack([g.norm() for g in rg.values()]) < 1e-7
    missing = [k for k, g in fg.items() if g is None or not g.count_nonzero()]
    print('missing/zero gradients', missing)
    norm = torch.stack([g.norm() for g in rg.values()])
    diff = torch.stack([(rg[k]-fg[k]).norm() for k in rg])
    raw, rel = diff.masked_fill(tiny, 0), diff / norm.masked_fill(tiny, 1)
    order = rel.argsort(descending=True)
    names = list(rg)
    print('loss_abs', abs(ref-fast), 'global', (diff.norm()/norm.norm()).item(), 'max rel',
          [(names[i], round(rel[i].item(), 6)) for i in order[:5]])
    print('per param rel<=5e-4', bool(rel.max() <= 5e-4), 'max raw err', raw.max().item())
    assert abs(ref-fast) <= 1e-4 and (diff.norm()/norm.norm()).item() <= 1e-4 and rel.max() <= 5e-4
    for group in rs:
        for name in rs[group]:
            torch.testing.assert_close(fs[group][name].float(), rs[group][name].float(), atol=1e-4, rtol=1e-2)


@torch.no_grad()
def leak(m):
    b, n = 8, 256
    position = torch.arange(n, device='cuda')
    before = tokens(b, n)
    _, state = m.logits(tokens(b, 17))
    for offset in (0, 15, 16, 127, 255):
        x = before.masked_fill(position.eq(offset), 0)
        real, end = m.logits(x, state)
        other = before.masked_fill(position.eq(offset), 0).masked_fill(position.lt(offset), 3)
        zero, zero_end = m.logits(other, state)
        torch.testing.assert_close(real[:, position >= offset], zero[:, position >= offset], atol=2e-3, rtol=2e-3)
        print('PASS EOS', offset, 'state max diff',
              max((end[g][k]-zero_end[g][k]).abs().max().item() for g in end for k in end[g]))
    assert m(x, torch.full((b, n), -100, device='cuda'), state)[0] == 0


def speed(m):
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    torch.cuda.reset_peak_memory_stats()
    state, ms = None, []
    for step in range(6):
        x = tokens(64, 257)
        torch.cuda.synchronize()
        start = time.perf_counter()
        m.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=dtype):
            ce, aux, state = m(x[:, :-1], x[:, 1:], state)
        (ce + aux).backward()
        torch.cuda.synchronize()
        ms.append((time.perf_counter()-start)*1000)
        assert torch.isfinite(ce + aux), (ce, aux)
    print(dtype, 'B64 C256 fwd+bwd ms', [round(v) for v in ms], 'tok/s', round(16384000/statistics.median(ms[2:])),
          'peak GiB', round(torch.cuda.max_memory_allocated()/2**30, 2))
    assert torch.stack([p.grad.norm() for p in m.parameters()]).isfinite().all()


if __name__ == '__main__' and len(sys.argv) > 1:
    torch.manual_seed(1409)
    m = build(torch.randn(8192), 'cuda')
    leak(m)
    fast = build(torch.randn(8192), 'cuda')
    fast.load_state_dict(m.state_dict())
    compare(m, fast, 4, 256, torch.bfloat16, 'B4 C256')
    sys.exit()
if __name__ == '__main__':
    torch.manual_seed(1409)
    m = build(torch.randn(8192), 'cuda')
    print(torch.cuda.get_device_name(), 'params', sum(p.numel() for p in m.parameters()), m.embed.weight.dtype,
          {n: sum(p.numel() for p in mod.parameters()) for n, mod in m.named_children()})
    parity(m)
    m.eager = False
    fast = build(torch.randn(8192), 'cuda')
    fast.load_state_dict(m.state_dict())
    del m, fast
    torch.cuda.empty_cache()
    speed(build(torch.randn(8192), 'cuda'))
