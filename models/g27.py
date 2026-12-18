"""G2.7: tied 8k LM with detached inter-chunk CAM and SpatialCortex."""
import torch
from torch import nn
from torch.nn import functional as F

from nicefish_g2_5 import NicefishG2_5Base, WINDOWS, safe_l2_norm


def block_masks(segment, good, width):
    # Incoming memory belongs to segment zero. A snapshot can only be read
    # before the first EOS; only the trailing document may survive a write.
    seg = segment.unflatten(1, (-1, width))
    prev = F.pad(seg[:, :-1, -1], (1, 0))
    visible = seg.eq(prev.unsqueeze(-1))
    eligible = seg.eq(seg[:, :, -1:]) & good.reshape_as(seg)
    return visible, eligible, visible[:, :, -1]


def eager_read(q, k, v, used, visible):
    sim = torch.einsum('bnshd,bnmhd->bnshm', q, k)
    sim = sim.masked_fill(used[:, :, None, None, :] < .5, -torch.inf)
    idx = sim.argsort(descending=True, stable=True)[..., :4]
    scores = sim.gather(-1, idx)
    prob = (scores.nan_to_num(neginf=-1e4) / .07).softmax(-1) * scores.isfinite()
    weights = torch.zeros_like(sim).scatter(-1, idx, prob)
    return torch.einsum('bnshm,bnmhd->bnshd', weights, v) * visible[..., None, None]


class G27(NicefishG2_5Base):
    def __init__(self, idf, eager=False):
        if idf.shape != (8192,):
            raise ValueError('idf must have 8192 entries')
        super().__init__(d_ff=1376, idf_prior=idf, use_compile=False)
        self.eager = eager
        self.pad, self.eos = -1, 0
        self.embed = nn.Embedding(8192, 512)
        nn.init.normal_(self.embed.weight, std=.02)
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
        args = (inputs, ~keep, h, fast, tau, geom, lateral,
                F.softplus(c.gamma_route), F.softplus(c.gamma_lat))
        if self.eager:
            out, h, fast = c._scan_impl(*args)
        else:
            if not hasattr(self, 'scan_kernel'):
                self.scan_kernel = torch.compile(c._scan_impl)
            out, h, fast = self.scan_kernel(*args)
        codes = c.w_code(out)
        first = state['c'][:, None] if state else codes.new_zeros(b, 1, 256)
        shifted = torch.cat([first, codes[:, :-1]], 1)
        tokens = (shifted[:, :, None] * visible[..., None]).flatten(1, 2)
        return tokens, dict(h=h.detach(), F=fast.detach(), c=codes[:, -1].detach().clone()), repel

    def write_cam(self, z, emb, ids, allowed, segment, good, state, key=None, entropy=None):
        cam = self.cam
        b, n = ids.shape
        visible, eligible, keep = block_masks(segment, good, 16)
        h = cam.w_norm(z)
        if key is None:
            keys = cam.compute_write_key(h, emb, ids, allowed)
        else:
            ctx = safe_l2_norm(cam.k_ctx_proj(h).reshape(b, n, 2, 32))
            keys = torch.cat((key, ctx), 2).flatten(2)
        values = cam.v_proj(h)
        gate = cam.salience_proj(h).squeeze(-1).float().sigmoid()
        if entropy is None:
            entropy = cam.idf_prior[ids] + cam.s_ent_net(emb).squeeze(-1).float()
        score = (gate + entropy).reshape_as(eligible).masked_fill(~eligible, -torch.inf)
        top = score.argsort(descending=True, stable=True)[..., :4].sort().values
        valid = eligible.gather(2, top).flatten(1)
        idx = (top + 16 * torch.arange(n // 16, device=z.device)[None, :, None]).flatten(1)
        keys = keys.gather(1, idx[..., None].expand(-1, -1, 128))
        values = values.gather(1, idx[..., None].expand(-1, -1, 256))
        if state is None:
            state = cam.init_state(b, z.device, torch.float32)
        if self.eager:
            from test_g27_cam_write import eager_cam_write as write
        else:
            from triton_cam_write import triton_cam_write as write
        k, v, used, *final = write(keys.float(), values.float(), gate.gather(1, idx), valid, keep,
                                  state['K'], state['V'], state['used'], state['prio'],
                                  self.capacity, cam.theta_hit, cam.theta_novel)
        new = {name: t.detach() for name, t in zip(('K', 'V', 'used', 'prio'), final, strict=True)}
        snaps = (safe_l2_norm(k.unflatten(-1, (4, 32))), v.unflatten(-1, (4, 64)), used, visible)
        budget = .05 * F.relu((gate * good).sum() / good.sum().clamp_min(1) - .008).square()
        return snaps, new, budget

    def turbo(self, ids, segment, good, emb, state):
        from fast_backbone import precompute_canon_masks
        from nicefish_g25b_turbo_v6a import _mlp_block_v6, _route_with_mean, _swa_block_v6
        from nicefish_g25b_turbo_v7 import _cam_read_v7
        from triton_lexpool import triton_lex_pool
        from triton_mix_and_mhc import triton_mix_and_mhc

        b, n = ids.shape
        canon = precompute_canon_masks(segment, good)
        use_flex = n >= 128 and torch.cuda.get_device_capability()[0] >= 8
        if use_flex:
            masks = self.make_block_mask(ids)
            if not hasattr(self, 'swa_kernel'):
                self.swa_kernel = torch.compile(_swa_block_v6)
                self.mlp_kernel = torch.compile(_mlp_block_v6)
        else:
            allowed = (segment[:, :, None].eq(segment[:, None, :]) & good[:, None, :]) | self.diag[:n, :n]
            masks = (allowed & self.band_64[:n, :n], allowed & self.band_128[:n, :n])
        cam = self.cam
        entropy = cam.idf_prior[ids] + cam.s_ent_net(emb).squeeze(-1).float()
        def lexical(start):
            pooled = triton_lex_pool(emb, entropy, segment, good, start, 5 - start)
            return safe_l2_norm(cam.w_lex(pooled).reshape(b, n, 2, 32))
        query = lexical(0)
        key = lexical(1)
        mean = emb.float()
        skip, a, post = _route_with_mean(emb.unsqueeze(2).expand(-1, -1, 4, -1), mean, self.layers[0].routes[0])
        kv = None
        def mix(skip, post, delta, mean, proj):
            with torch.autocast('cuda', enabled=False):
                logits = proj(mean)
            return triton_mix_and_mhc(skip, post, delta, logits)
        for i, layer in enumerate(self.layers):
            mask = masks[int(WINDOWS[i] == 128)]
            if use_flex:
                delta, k, v = self.swa_kernel(
                    a, *canon, mask, self.cos[:n], self.sin[:n], layer.an.weight, layer.canon_a.weight,
                    layer.qkv.weight, layer.canon_b.weight, layer.qk_gain, layer.log_temp, layer.sink,
                    layer.g1.weight, layer.g1.bias, layer.attn_out.weight, *(kv or (None, None)),
                    self.key_logits[i - 1] if i else None, layer.vgate.weight if i else None,
                    layer.vgate.bias if i else None)
                kv = k, v
            else:
                delta, kv = self._swa(layer, a, mask, kv, i)
            if i == 2:
                codes, cortex, repel = self.cortex_blocks(a + delta, segment, good, state and state['cort'])
            if i in self.cam_layers:
                j = self.cam_layers.index(i)
                z = a + delta
                if j == 0:
                    snaps, new_cam, budget = self.write_cam(z, emb, ids, None, segment, good,
                                                            state and state['cam'], key, entropy)
                read = _cam_read_v7(z, query, *snaps, cam.r_norms[j].weight, cam.q_ctx_projs[j].weight,
                                    cam.out_projs[j].weight, cam.r_gates[j])
                delta = delta + self.cortex.read(codes, j) + read
            mean = mean + delta.float()
            skip, a, post = mix(skip, post, delta, mean, layer.routes[1])
            mlp = self.mlp_kernel if use_flex else _mlp_block_v6
            delta = mlp(layer.canon_c.weight, layer.canon_d.weight, layer.fn.weight, layer.up.weight,
                        layer.down.weight, a, *canon)
            mean = mean + delta.float()
            if i + 1 < len(self.layers):
                skip, a, post = mix(skip, post, delta, mean, self.layers[i + 1].routes[0])
        return mean, repel + budget, dict(cort=cortex, cam=new_cam)

    def compute(self, x, state):
        b, t = x.shape
        if not 1 <= t <= 2048:
            raise ValueError('chunk length must be in [1,2048]')
        ids = F.pad(x, (0, -t % 16), value=self.pad)
        n = ids.size(1)
        segment = ids.eq(self.eos).cumsum(1)
        good = ids.gt(0)
        ids = ids.clamp_min(0)
        emb = self.embed(ids)
        if not self.eager:
            mean, aux, new = self.turbo(ids, segment, good, emb, state)
            return F.linear(self.norm(mean[:, :t]), self.embed.weight), aux, new
        allowed = (segment[:, :, None].eq(segment[:, None, :]) & good[:, None, :]) | self.diag[:n, :n]
        streams = emb.unsqueeze(2).expand(-1, -1, 4, -1)
        kv = None
        route, read = self._route, eager_read
        for i, layer in enumerate(self.layers):
            band = self.band_64 if WINDOWS[i] == 64 else self.band_128
            mask = allowed & band[:n, :n]
            skip, a, post = route(streams, layer.routes[0])
            delta, kv = self._swa(layer, a, mask, kv, i)
            if i == 2:
                codes, cortex, repel = self.cortex_blocks(a + delta, segment, good, state and state['cort'])
            if i in self.cam_layers:
                j = self.cam_layers.index(i)
                z = a + delta
                if j == 0:
                    snaps, cam, budget = self.write_cam(z, emb, ids, allowed, segment, good, state and state['cam'])
                q = self.cam.compute_read_query(z, emb, ids, j, allowed).float().reshape(b, -1, 16, 4, 32)
                y = read(q, *snaps).reshape(b, n, 256)
                delta = delta + self.cortex.read(codes, j) + self.cam.out_projs[j](y) * self.cam.r_gates[j].sigmoid()
            streams = skip + post * delta.unsqueeze(2)
            skip, a, post = route(streams, layer.routes[1])
            gate, value = layer.up(self._filter(layer.canon_c, layer.fn(a), mask)).chunk(2, -1)
            mlp = layer.down(self._filter(layer.canon_d, F.silu(gate) * value, mask))
            streams = skip + post * mlp.unsqueeze(2)
        logits = F.linear(self.norm(streams[:, :t].mean(2)), self.embed.weight)
        return logits, repel + budget, dict(cort=cortex, cam=cam)

    def logits(self, x, state=None):
        logits, _, new = self.compute(x, state)
        return logits, new

    def forward(self, x, labels, state=None):
        if labels.shape != x.shape:
            raise ValueError('labels must match inputs, already shifted by one')
        logits, aux, new = self.compute(x, state)
        if self.eager:
            total = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), reduction='sum')
        else:
            from triton_ce import triton_cross_entropy
            total = triton_cross_entropy(logits, labels)
        return total / labels.ne(-100).sum().clamp_min(1), aux, new


def build(idf, device):
    return G27(idf, eager=torch.device(device).type != 'cuda').to(device)
