import torch
from gate_g27 import build, leak, tokens

@torch.no_grad()
def causal(m):
    first = tokens(2, 1)
    for offset in (0, 1, 15, 16, 17, 31, 32, 63, 64, 100, 127, 128, 129, 200, 240, 255):
        x = tokens(2, 256)
        a = m.logits(x, m.logits(first, None)[1])[0]
        future = x.clone()
        future[:, offset + 1:] = tokens(2, 255 - offset)
        b = m.logits(future, m.logits(first, None)[1])[0]
        torch.testing.assert_close(a[:, :offset + 1], b[:, :offset + 1], atol=0, rtol=0)
        print('PASS causal through', offset)

if __name__ == '__main__':
    torch.manual_seed(1409)
    m = build(torch.randn(8192), 'cuda')
    leak(m)
    causal(m)
    print('PASS long-context isolation and causality')
