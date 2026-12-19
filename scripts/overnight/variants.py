"""Checkpoint-compatible G30 ladder; caller owns TBPTT boundaries and short-window schedule."""
import math
import sys
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
for directory in (HERE, HERE.parent, HERE.parents[1] / 'models'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from g27 import block_masks, safe_l2_norm
from g28 import ATTN_HIST, MLP_HIST
from g30 import G30, WINDOWS
from cam_write_arm1 import triton_cam_write_g30
from variant_writer import triton_cam_write_g30 as overwrite_writer
from variant_reader import _TritonCAMReadG30


def build(recipe):
    return Variant(frozenset(recipe))


class Variant(G30):
    def __init__(self, recipe):
        super().__init__()
        self.short = False
        self.reader_hook = None
        self.recipe = recipe
        cam = self.cam
        if 'conv' in recipe:
            cam.filters = nn.ModuleDict()
            for name in ('key', 'query0', 'query1'):
                conv = nn.Conv1d(128, 128, 4, groups=128)
                nn.init.zeros_(conv.weight)
                nn.init.zeros_(conv.bias)
                cam.filters[name] = conv
        if 'gate' in recipe:
            cam.extra_gate = nn.ModuleList([nn.Linear(512, 1) for _ in range(2)])
            for gate in cam.extra_gate:
                nn.init.zeros_(gate.weight)
                nn.init.constant_(gate.bias, 2.)
        if 'tau' in recipe:
            cam.log_tau = nn.Parameter(torch.full((2, 4), math.log(.07)))
        self.register_buffer('fixed_tau', torch.full((4,), .07), persistent=False)

    def make_block_mask(self, ids, clamp_w16=False):
        if not (self.training and self.short and 'swax' in self.recipe):
            return super().make_block_mask(ids, clamp_w16)
        from torch.nn.attention.flex_attention import create_block_mask
        seg = ids.eq(self.eos).cumsum(1)
        n = ids.size(1)

        def allowed(b, h, q, k):
            same = seg[b, q] == seg[b, k]
            return (q == k) | ((q > k) & (q - k < 32) & same & (ids[b, k] > 0))

        mask = create_block_mask(allowed, B=ids.size(0), H=None, Q_LEN=n, KV_LEN=n, device=ids.device)
        return mask, mask

    def _filter_cam(self, x, name, context):
        if 'conv' not in self.recipe:
            return x
        extend, seg, valid = context
        full = extend(name, x, 3)
        # Mask each lag independently: a single EOS invalidates every earlier tap.
        n = full.size(1)
        windows = seg[:, -n:].unfold(1, 4, 1)
        allowed = windows.eq(windows[..., -1:]) & valid[:, -n:].unfold(1, 4, 1)
        conv = self.cam.filters[name]
        taps = full.unfold(1, 4, 1) * allowed.unsqueeze(2)
        delta = (taps * conv.weight[:, 0].to(x.dtype)).sum(-1) + conv.bias.to(x.dtype)
        return x + delta

    def write_cam(self, z, segment, good, state, context):
        writer = overwrite_writer if "priority" in self.recipe else triton_cam_write_g30
        cam = self.cam
        b, n, _ = z.shape
        visible, eligible, keep = block_masks(segment, good, 16)
        h = cam.w_norm(z)
        keys = safe_l2_norm(self._filter_cam(cam.k_proj(h), 'key', context).reshape(b, n, 4, 32)).flatten(2)
        values = cam.v_norm(cam.v_proj(h))
        gate = cam.salience_proj(h).squeeze(-1).float().sigmoid()
        score = gate.reshape_as(eligible).masked_fill(~eligible, -torch.inf)
        top = score.argsort(descending=True, stable=True)[..., :4].sort().values
        valid = eligible.gather(2, top).flatten(1)
        idx = (top + 16 * torch.arange(n // 16, device=z.device)[None, :, None]).flatten(1)
        keys = keys.gather(1, idx[..., None].expand(-1, -1, 128))
        values = values.gather(1, idx[..., None].expand(-1, -1, 256))
        if state is None:
            state = cam.init_state(b, z.device, torch.float32)
        k, v, used, *final = writer(
            keys.float(), values.float(), gate.gather(1, idx), valid, keep,
            state['K'], state['V'], state['used'], state['prio'],
            self.capacity, cam.theta_hit)
        new = dict(K=final[0], V=final[1], used=final[2].detach(), prio=final[3].detach())
        snaps = (safe_l2_norm(k.unflatten(-1, (4, 32))), v.unflatten(-1, (4, 64)), used, visible)
        return snaps, new

    def read_cam(self, z, snaps, j, context):
        cam = self.cam
        b, n, _ = z.shape
        rn = cam.r_norms[j](z)
        qh = safe_l2_norm(self._filter_cam(cam.q_projs[j](rn), f'query{j}', context).reshape(b, n // 16, 16, 4, 32))
        tau = cam.log_tau[j].exp().clamp(.025, .15) if 'tau' in self.recipe else self.fixed_tau
        y = _TritonCAMReadG30.apply(qh, *snaps, tau, self.reader_hook, j).reshape(b, n, 256)
        gate = cam.g_read[j](rn).sigmoid().to(y.dtype)
        if 'gate' in self.recipe:
            gate = gate * cam.extra_gate[j](rn).sigmoid().to(y.dtype)
        return cam.out_projs[j](y) * gate * cam.read_scales[j]

    def turbo(self, ids, segment, good, emb, state):
        from fast_backbone import precompute_canon_masks
        from nicefish_g25b_turbo_v6a import _mlp_block_v6, _route_with_mean, _swa_block_v6
        from triton_mix_and_mhc import triton_mix_and_mhc

        b, n = ids.shape
        history = state['local'] if state else None
        local = {}

        def extend(name, current, hist_len):
            prefix = history[name] if history is not None else current.new_zeros(b, hist_len, *current.shape[2:])
            full = torch.cat((prefix, current), 1)
            local[name] = full[:, -hist_len:].detach().clone()
            return full

        context = extend('ids', ids, ATTN_HIST)
        length = context.size(1)
        seg = context.eq(0).cumsum(1)
        valid = context.gt(0)
        canon_attn = precompute_canon_masks(seg, valid)
        masks = self.make_block_mask(context)
        if not hasattr(self, 'swa_kernel'):
            self.swa_kernel = torch.compile(_swa_block_v6)
            self.mlp_kernel = torch.compile(_mlp_block_v6)

        mlp_len = min(length, n + MLP_HIST)
        canon_mlp = precompute_canon_masks(seg[:, -mlp_len:], valid[:, -mlp_len:])

        mean = emb.float()
        skip, a, post = _route_with_mean(emb.unsqueeze(2).expand(-1, -1, 4, -1), mean, self.layers[0].routes[0])
        kv = None

        def mix(skip, post, delta, mean, proj):
            with torch.autocast('cuda', enabled=False):
                logits = proj(mean)
            return triton_mix_and_mhc(skip, post, delta, logits)

        for i, layer in enumerate(self.layers):
            mask = masks[int(WINDOWS[i] == 128)]
            delta, k, v = self.swa_kernel(
                extend(f'attn{i}', a, ATTN_HIST), *canon_attn, mask, self.cos[:length], self.sin[:length],
                layer.an.weight, layer.canon_a.weight, layer.qkv.weight, layer.canon_b.weight,
                layer.qk_gain, layer.log_temp, layer.sink, layer.g1.weight, layer.g1.bias,
                layer.attn_out.weight, *(kv or (None, None)),
                self.key_logits[i - 1] if i else None, layer.vgate.weight if i else None,
                layer.vgate.bias if i else None)
            kv = k, v
            delta = delta[:, -n:].contiguous()
            if i == 2:
                codes, cortex, repel = self.cortex_blocks(a + delta, segment, good, state and state['cort'])
            if i in self.cam_layers:
                j = self.cam_layers.index(i)
                z = a + delta
                if j == 0:
                    snaps, new_cam = self.write_cam(z, segment, good, state and state['cam'], (extend, seg, valid))
                read = self.read_cam(z, snaps, j, (extend, seg, valid))
                delta = delta + self.cortex.read(codes, j) + read
            mean = mean + delta.float()
            skip, a, post = mix(skip, post, delta, mean, layer.routes[1])
            delta = self.mlp_kernel(
                layer.canon_c.weight, layer.canon_d.weight, layer.fn.weight, layer.up.weight,
                layer.down.weight, extend(f'mlp{i}', a, MLP_HIST), *canon_mlp)[:, -n:].contiguous()
            mean = mean + delta.float()
            if i + 1 < len(self.layers):
                skip, a, post = mix(skip, post, delta, mean, self.layers[i + 1].routes[0])
        return mean, repel, dict(cort=cortex, cam=new_cam, local=local)
