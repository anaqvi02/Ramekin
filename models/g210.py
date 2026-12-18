"""G3.0: Clean first-principles CAM (asymmetric contextual Q/K, softmax1 sink, unit-RMS V, per-token read gate) + G2.8 local continuity + SpatialCortex."""
import torch
from torch import nn
from torch.nn import functional as F

from g27 import block_masks, safe_l2_norm
from g28 import ATTN_HIST, MLP_HIST
from nicefish_g2_5 import NicefishG2_5Base, WINDOWS


class CleanCAM(nn.Module):
    def __init__(self, d_model=512, n_slots=256, d_k=128, d_v=256, n_heads=4, theta_hit=0.65):
        super().__init__()
        self.n_slots, self.d_k, self.d_v, self.n_heads = n_slots, d_k, d_v, n_heads
        self.theta_hit = theta_hit

        self.w_norm = nn.RMSNorm(d_model)
        self.k_proj = nn.Linear(d_model, d_k, bias=False)
        self.v_proj = nn.Linear(d_model, d_v, bias=False)
        self.v_norm = nn.RMSNorm(d_v)
        self.salience_proj = nn.Linear(d_model, 1)
        nn.init.zeros_(self.salience_proj.bias)

        self.r_norms = nn.ModuleList([nn.RMSNorm(d_model) for _ in range(2)])
        self.q_projs = nn.ModuleList([nn.Linear(d_model, d_k, bias=False) for _ in range(2)])
        self.out_projs = nn.ModuleList([nn.Linear(d_v, d_model, bias=False) for _ in range(2)])
        for p in self.out_projs:
            nn.init.normal_(p.weight, std=0.02 / (12 ** 0.5))
        self.g_read = nn.ModuleList([nn.Linear(d_model, 1) for _ in range(2)])
        for g in self.g_read:
            nn.init.normal_(g.weight, std=0.01)
            nn.init.constant_(g.bias, -2.0)

    def init_state(self, b, device, dtype):
        return {
            'K': torch.zeros(b, self.n_slots, self.d_k, device=device, dtype=dtype),
            'V': torch.zeros(b, self.n_slots, self.d_v, device=device, dtype=dtype),
            'used': torch.zeros(b, self.n_slots, device=device, dtype=torch.float32),
            'prio': torch.zeros(b, self.n_slots, device=device, dtype=torch.float32),
        }


class G210(NicefishG2_5Base):
    def __init__(self, idf=None, eager=False):
        # d_ff=1368 keeps total trainable params at 25,074,862 (within 25M +/- 125k arena budget).
        super().__init__(d_ff=1368, idf_prior=None, use_compile=False)
        self.cam = CleanCAM(d_model=512, n_slots=256, d_k=128, d_v=256, n_heads=4, theta_hit=0.65)
        self.eager = eager
        self.pad, self.eos = -1, 0
        self.embed = nn.Embedding(8192, 512)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.register_buffer('capacity', torch.tensor([256]), persistent=False)

    def cortex_blocks(self, z, segment, good, state):
        c = self.cortex
        b, n, _ = z.shape
        visible, eligible, keep = block_masks(segment, good, 8)
        pool = (z.unflatten(1, (-1, 8)) * eligible[..., None]).sum(2)
        pool = pool / eligible.sum(2, keepdim=True).clamp_min(1)
        inputs = c.w_in(c.in_norm(pool)).reshape(b, n // 8, 16, 64).float()
        _, dist, bias, tau, lateral, repel = c.precompute_geometry()
        geom = bias[None, None] - F.softplus(c.s_dist)[None, :, None, None] * dist
        h = state['h'] if state else z.new_zeros(b, 64, 64)
        fast = state['F'] if state else z.new_zeros(b, 64, 16, 16)
        g_route, g_lat = F.softplus(c.gamma_route), F.softplus(c.gamma_lat)
        if not self.eager and not hasattr(self, 'scan_kernel'):
            self.scan_kernel = torch.compile(c._scan_impl)
        fn = c._scan_impl if self.eager else self.scan_kernel
        outs = []
        for s in range(0, n // 8, 32):
            o, h, fast = fn(inputs[:, s:s + 32], ~keep[:, s:s + 32], h, fast,
                            tau, geom, lateral, g_route, g_lat)
            outs.append(o)
        out = torch.cat(outs, 1) if len(outs) > 1 else outs[0]
        codes = c.w_code(out)
        first = state['c'][:, None] if state else codes.new_zeros(b, 1, 256)
        shifted = torch.cat([first, codes[:, :-1]], 1)
        tokens = (shifted[:, :, None] * visible[..., None]).flatten(1, 2)
        return tokens, dict(h=h.detach(), F=fast.detach(), c=codes[:, -1].detach().clone()), repel

    def write_cam(self, z, segment, good, state):
        from triton_cam_write_g30 import triton_cam_write_g30
        cam = self.cam
        b, n, _ = z.shape
        visible, eligible, keep = block_masks(segment, good, 16)
        h = cam.w_norm(z)
        keys = safe_l2_norm(cam.k_proj(h).reshape(b, n, 4, 32)).flatten(2)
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
        k, v, used, *final = triton_cam_write_g30(
            keys.float(), values.float(), gate.gather(1, idx), valid, keep,
            state['K'], state['V'], state['used'], state['prio'],
            self.capacity, cam.theta_hit)
        new = {name: t.detach() for name, t in zip(('K', 'V', 'used', 'prio'), final, strict=True)}
        snaps = (safe_l2_norm(k.unflatten(-1, (4, 32))), v.unflatten(-1, (4, 64)), used, visible)
        return snaps, new

    def read_cam(self, z, snaps, j):
        from triton_cam_read_g30 import triton_cam_read_g30
        cam = self.cam
        b, n, _ = z.shape
        rn = cam.r_norms[j](z)
        qh = safe_l2_norm(cam.q_projs[j](rn).reshape(b, n // 16, 16, 4, 32))
        y = triton_cam_read_g30(qh, *snaps).reshape(b, n, 256)
        gate = cam.g_read[j](rn).sigmoid().to(y.dtype)
        return cam.out_projs[j](y) * gate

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
                    snaps, new_cam = self.write_cam(z, segment, good, state and state['cam'])
                read = self.read_cam(z, snaps, j)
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

    def compute(self, x, state=None):
        b, t = x.shape
        if not 1 <= t <= 2048:
            raise ValueError('chunk length must be in [1,2048]')
        ids = F.pad(x, (0, -t % 16), value=self.pad)
        segment = ids.eq(self.eos).cumsum(1)
        good = ids.gt(0)
        ids = ids.clamp_min(0)
        emb = self.embed(ids)
        mean, aux, new = self.turbo(ids, segment, good, emb, state)
        return F.linear(self.norm(mean[:, :t]), self.embed.weight), aux, new

    def logits(self, x, state=None):
        if x.ndim != 2 or not x.size(1):
            raise ValueError('Expected nonempty [batch, time] input')
        pending = state.get('pending') if state else None
        if pending is not None:
            state = state['committed']
        outputs = []
        while x.size(1):
            start = 0 if pending is None else pending.size(1)
            part, x = x[:, :256 - start], x[:, 256 - start:]
            tokens = part if pending is None else torch.cat((pending, part), 1)
            pending = None
            end = tokens.size(1)
            logits, _, new = self.compute(F.pad(tokens, (0, 256 - end)), state)
            outputs.append(logits[:, start:end])
            state = new if end == 256 else dict(committed=state, pending=tokens.clone())
        return torch.cat(outputs, 1) if len(outputs) > 1 else outputs[0], state

    def forward(self, x, labels, state=None):
        if labels.shape != x.shape:
            raise ValueError('labels must match inputs, already shifted by one')
        logits, aux, new = self.compute(x, state)
        from triton_ce import triton_cross_entropy
        total = triton_cross_entropy(logits, labels)
        return total / labels.ne(-100).sum().clamp_min(1), aux, new


def build(idf, device):
    return G210(idf, eager=torch.device(device).type != 'cuda').to(device)
