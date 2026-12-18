"""One active write, then an idle block exposing the write to snapshot gradients."""
import torch

from triton_cam_write import triton_cam_write


def eager_cam_write(keys, vals, gates, valid, keep, K_init, V_init, used_init, prio_init,
                    m_cap, theta_hit, theta_novel):
    B, S, _ = keys.shape
    M = K_init.size(1)
    slots = torch.arange(M, device=keys.device)
    K, V = K_init.detach().float(), V_init.detach().float()
    used, prio = used_init.detach().float(), prio_init.detach().float()
    snapshots = []

    def normalize(x):
        return x / (x.square().sum(-1, keepdim=True) + 1e-8).sqrt()

    for start in range(0, S, 4):
        snapshots.append((K.to(K_init.dtype), V.to(V_init.dtype), used))
        retain = keep.reshape(B, -1)[:, start // 4, None].bool()
        K = K.masked_fill(~retain[..., None], 0.)
        V = V.masked_fill(~retain[..., None], 0.)
        used = used.masked_fill(~retain, 0.)
        prio = prio.masked_fill(~retain, 0.) * 0.999
        for i in range(start, start + 4):
            k, v = keys[:, i].float(), vals[:, i].float()
            p = gates.reshape(B, S)[:, i, None].float()
            live = valid.reshape(B, S)[:, i, None].float()
            occupied = (used >= 0.5) & (slots < m_cap)
            sim = (normalize(K.view(B, M, 4, 32)) * normalize(k.reshape(B, 1, 4, 32))).sum(-1)
            lexical = sim[..., :2].mean(-1).masked_fill(~occupied, -1e4)
            hit = torch.sigmoid(16 * (lexical.max(1, keepdim=True).values - theta_hit))
            routing = hit * (lexical * 50).softmax(1)
            with torch.no_grad():
                scores = sim.masked_fill(~occupied[..., None], -1e4)
                weights = (scores / 0.07).softmax(1) * occupied.any(1)[:, None, None]
                prediction = (weights[..., None] * V.view(B, M, 4, 64)).sum(1).flatten(1)
            err = (v - prediction).norm(dim=1, keepdim=True) / (v.norm(dim=1, keepdim=True) + 1e-6)
            novelty = torch.sigmoid(12 * (err - theta_novel))
            minimum, index = prio.masked_fill(slots >= m_cap, 1e4).min(1, keepdim=True)
            admit = (1 - hit) * torch.sigmoid(20 * (p - minimum - 0.1)) * novelty
            admission = admit * (slots == index)
            alpha = ((0.85 * novelty * routing + admission).clamp_max(1) * live)[..., None]
            K = (1 - alpha) * K + alpha * k[:, None]
            V = (1 - alpha) * V + alpha * v[:, None]
            selection = (routing + admission).detach().clamp_max(1) * live
            used = (used + (selection > 0.1)).clamp_max(1)
            prio = torch.maximum(prio, selection * p.detach())
    stacked = tuple(torch.stack(group, 1) for group in zip(*snapshots))
    return (*stacked, K.detach().to(K_init.dtype), V.detach().to(V_init.dtype), used, prio)


def test_g27_cam_write():
    torch.manual_seed(27)
    dev = 'cuda'
    keys = torch.zeros(1, 8, 128, device=dev)
    keys.view(1, 8, 4, 32)[..., 0] = 1
    keys.requires_grad_()
    vals = torch.randn(1, 8, 256, device=dev, requires_grad=True)
    gates = torch.full((1, 8), 0.35, device=dev, requires_grad=True)
    novel = torch.tensor(1.2, device=dev, requires_grad=True)
    valid = torch.arange(8, device=dev)[None] == 0
    keep = torch.ones(1, 2, device=dev)

    # Lexical heads narrowly prefer slot zero, other heads favor slot one.
    K = torch.zeros(1, 64, 4, 32, device=dev)
    cos = torch.tensor([[0.62, 0.58, -1., -1.], [0.55, 0.61, 1., 1.]], device=dev)
    K[0, :2, :, 0] = cos
    K[0, :2, :, 1] = (1 - cos.square()).sqrt()
    V = torch.randn(1, 64, 256, device=dev)
    used = (torch.arange(64, device=dev)[None] < 2).float()
    prio = torch.full_like(used, 0.8)
    prio[0, 0] = 0.01
    prio[0, 2] = 0.005
    args = (keys, vals, gates, valid, keep, K.flatten(2), V, used, prio,
            torch.tensor(64, device=dev), 0.6, novel)
    actual = triton_cam_write(*args)
    expected = eager_cam_write(*args)
    for result, target in zip(actual, expected):
        torch.testing.assert_close(result, target, atol=3e-6, rtol=1e-5)
    inputs = keys, vals, gates, novel
    upstream = tuple(torch.randn_like(x) for x in expected[:2])
    got = torch.autograd.grad(actual[:2], inputs, upstream)
    want = torch.autograd.grad(expected[:2], inputs, upstream)
    for result, target in zip(got, want):
        torch.testing.assert_close(result, target, atol=3e-4, rtol=3e-4)


if __name__ == '__main__':
    test_g27_cam_write()
    print('g27 CAM write parity passed')
