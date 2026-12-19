"""Contiguous four-chunk BPTT. The caller owns evaluation and persistence."""
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils._pytree import tree_leaves

TRAIN = Path(__file__).resolve().parents[2] / 'data_8k/train.bin'
GLOBAL = 32 * 2048


def _optimizer(model, recipe, official):
    weights = {id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Linear)}
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        cam = name.startswith('cam.')
        peak = 6e-4 if official or cam else 2e-4
        if 'tau' in recipe and name == 'cam.log_tau':
            peak *= 2
        decay = id(p) in weights and p.shape != (8192, 512) and (official or not cam)
        groups.setdefault((peak, .1 if decay else 0.), []).append(p)
    specs = [dict(params=params, peak=peak, weight_decay=wd)
             for (peak, wd), params in groups.items()]
    return torch.optim.AdamW(specs, betas=(.9, .95), fused=True)


def _batch(raw, offset, count, device):
    rows = math.ceil(count / 2048)
    ids = torch.from_numpy(raw[offset:offset + rows * 2048 + 1].astype(np.int64))
    x = ids[:-1].view(rows, 2048)
    y = ids[1:].clone().view_as(x)
    y.view(-1)[count:] = -100
    assert torch.equal(x[:, 1024], y[:, 1023]) and (y[:, 1023] >= 0).all()
    assert (y != -100).sum() == count and ids.max() < 8192
    return x.to(device), y.to(device)


def _micro(model, x, y, count, probe):
    state = None
    carries = []
    loss_all = 0.
    for t in range(0, 2048, 512):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits, _, state = model.compute(x[:, t:t+512].contiguous(), state)
            loss_all = loss_all + torch.nn.functional.cross_entropy(
                logits.float().flatten(0, 1), y[:, t:t+512].reshape(-1), reduction='sum') / count
        if probe:
            size = sum(v.numel() * v.element_size() for v in tree_leaves(state)
                       if torch.is_tensor(v)) / len(x)
            print(f'chunk={t//512} flat_state_bytes_per_lane={size}', flush=True)
            if size > 2_500_000:
                raise RuntimeError('state exceeds 2.5 MB')
            if t < 1536:
                for key in ('K', 'V'):
                    carry = state['cam'][key]
                    carry.retain_grad()
                    carries.append(carry)
    loss_all.backward()
    if probe:
        norms = [v.grad.norm().item() if v.grad is not None else 0 for v in carries]
        print('carry_grad_norms_KV', norms, flush=True)
        if not all(math.isfinite(n) and n > 0 for n in norms):
            raise RuntimeError('invalid cross-chunk gradient')
    return loss_all.detach()


def train(model, recipe, retry, official, smoke=False):
    steps, warm, anneal = (7630, 380, 6867) if official else (1526, 50, 1297)
    budget = 500_000_000 if official else steps * GLOBAL
    micro = 8 if retry else 16
    device = next(model.parameters()).device
    torch.manual_seed(1409)
    rng = random.Random(1409)
    raw = np.memmap(TRAIN, dtype='<u2', mode='r')
    opt = _optimizer(model, recipe, official)
    for group in opt.param_groups:
        print('params', sum(p.numel() for p in group['params']), group['peak'],
              group['weight_decay'], {p.dtype for p in group['params']}, flush=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    seen = previous = 0
    high = False
    for step in range(1, (3 if smoke else steps) + 1):
        model.train()
        prob = .4 * min(1., (steps-step)/(steps-anneal))
        model.short = 'swax' in recipe and rng.random() < prob
        factor = step/warm if step <= warm else .55 + .45 * math.cos(
            math.pi * (step-warm)/(steps-warm))
        for group in opt.param_groups:
            group['lr'] = group['peak'] * factor if official or step <= warm else 2e-5 + (group['peak'] - 2e-5) * (factor - .1) / .9
        count = min(GLOBAL, budget-seen)
        x, y = _batch(raw, seen, count, device)
        if step == 1:
            print(f'CONTIGUOUS_2048_ASSERT=PASS micro_B={micro} accum={32//micro}', flush=True)
        opt.zero_grad(set_to_none=True)
        loss = 0.
        for i in range(0, len(x), micro):
            loss = loss + _micro(model, x[i:i+micro], y[i:i+micro], count, step == 1 and i == 0)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True).item()
        if not math.isfinite(loss.item()) or (high and norm > 50):
            raise FloatingPointError(f'{step=} {loss=} {norm=}')
        high = norm > 50
        if step == 1:
            missing = [k for k,p in model.named_parameters() if p.requires_grad and p.grad is None]
            if missing:
                raise RuntimeError(f'missing gradients: {missing}')
            print('CAM gradients', {k:p.grad.norm().item() for k,p in model.cam.named_parameters()
                                    if p.requires_grad}, flush=True)
        opt.step()
        seen += count
        checkpoint = step == steps or (not official and step == 763) or (smoke and step == 3)
        if step <= 3 or step % 50 == 0 or checkpoint:
            torch.cuda.synchronize()
            now = time.perf_counter()
            print(f'{step=} {seen=} loss={loss.item():.6f} {norm=} {factor=} {model.short=} '
                  f'tps={(seen-previous)/(now-start):.1f} peak_bytes={torch.cuda.max_memory_allocated()}', flush=True)
            previous, start = seen, now
        if checkpoint:
            if step == steps:
                assert seen == budget
            model.short = False
            opt.zero_grad(set_to_none=True)
            yield step, opt
            torch.cuda.synchronize()
            start = time.perf_counter()
