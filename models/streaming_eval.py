"""Fixed batch aligned inference: s = Stream(model.eval()); s.capture(ids)  # optional
logits = s.step(ids)  # [B,16] -> [B,16,4096]; repeat in order, s.reset() to restart.
Keep weights, device and precision fixed. Capture warms up then resets the stream.
"""
import math
import torch
import torch.nn.functional as F

HEADS = 8
KV = 8
DH = 64
WINDOWS = (64, 64, 64, 64, 128, 128)
def rotate(x, cos, sin):
    a, b = x.float().chunk(2, -1)
    c, s = cos.float()[None, None, :, :], sin.float()[None, None, :, :]
    return torch.cat([a * c - b * s, b * c + a * s], -1).to(x.dtype)


def reference_softmax1(q, k, v, mask, sink):
    b, h, n, dh = q.shape
    sc = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(dh)
    sc = sc.masked_fill(~mask[:, None], -1e4)
    sc_with_sink = torch.cat([sc, sink.float().expand(b, h, n, 1)], dim=-1)
    p = F.softmax(sc_with_sink, dim=-1)[..., :-1]
    return (p @ v.float()).to(q.dtype)


def write_sequence(self, x, x_emb, ids, state=None, segments=None, seg_mask=None):
    B, T, _ = x.shape
    assert T % self.block_size == 0
    if state is None:
        state = self.init_state(B, x.device, x.dtype)

    h = self.w_norm(x)
    k = self.compute_write_key(F.pad(h, (0, 0, 4, 0)), x_emb, ids, seg_mask=seg_mask)[:, 4:]
    v = self.v_proj(h)
    salience = torch.sigmoid(self.salience_proj(h)).squeeze(-1)

    n_blocks = T // self.block_size
    sal_blocks = salience.view(B, n_blocks, self.block_size)
    if segments is None:
        segments = torch.zeros((B, T), device=x.device, dtype=torch.long)
    seg = segments.reshape_as(sal_blocks)
    prev = torch.cat([state.get("segment", segments[:, 0])[:, None], seg[:, :-1, -1]], 1)
    visible = seg == prev.unsqueeze(-1)
    keep = seg[:, :, -1] == prev
    eligible = seg == seg[:, :, -1:]
    sal_blocks = sal_blocks.masked_fill(~eligible, -1.0)
    _, top_idx = torch.topk(sal_blocks, self.top_k, dim=-1)
    top_idx, _ = torch.sort(top_idx, dim=-1)

    valid = eligible.gather(2, top_idx)
    idx = (top_idx + torch.arange(n_blocks, device=x.device)[None, :, None] * self.block_size).flatten(1)

    def select(a):
        return a.gather(1, idx.unsqueeze(-1).expand(-1, -1, a.size(-1))).unbind(1)

    keys, values = select(k), select(v)
    gates = select(salience.unsqueeze(-1))
    K, V = state["K"], state["V"]
    used, prio = state["used"], state["prio"]
    slots = torch.arange(self.n_slots, device=x.device)
    m_cap = torch.randint(16, 65, (1, 1), device=x.device) if self.training else self.n_slots
    cap_mask = slots.unsqueeze(0) < m_cap

    assert n_blocks == 1


    for b in range(n_blocks):

        retain = keep[:, b, None]
        K = K.masked_fill(~retain[:, :, None], 0)
        V = V.masked_fill(~retain[:, :, None], 0)
        used = used.masked_fill(~retain, 0)
        prio = prio.masked_fill(~retain, 0.0)

        for j in range(self.top_k):
            i = b * self.top_k + j
            kt, vt, pt = keys[i], values[i], gates[i]
            live = valid[:, b, j, None]
            sim_h = self._mh_cosine_per_head(kt, K)  # [B, M, H]
            sim = sim_h.mean(dim=-1)  # [B, M]
            occ_cap = (used >= 0.5) & cap_mask
            sim_occ = sim.masked_fill(~occ_cap, -1e4)
            s_star, _ = sim_occ.max(dim=-1, keepdim=True)
            phi_hit = torch.sigmoid(16.0 * (s_star - self.theta_hit))
            w_hit = F.softmax(sim_occ * 50.0, dim=-1)

            prio_occ = prio.masked_fill(~cap_mask, 1e4)
            m_min = prio_occ.argmin(dim=-1, keepdim=True)
            p_min = prio_occ.gather(1, m_min)
            phi_admit = (1.0 - phi_hit) * torch.sigmoid(20.0 * (pt.float() - p_min - 0.10))

            # Reconstruction-error dedup write gate (per-head pre-write read)
            has_occ = (occ_cap.sum(dim=-1, keepdim=True) > 0).float()  # [B, 1]
            sim_h_occ = sim_h.masked_fill(~occ_cap.unsqueeze(-1), -1e4)  # [B, M, H]
            w_pre_h = F.softmax(sim_h_occ / 0.07, dim=1) * has_occ.unsqueeze(-1)  # [B, M, H]
            V_h = V.float().view(B, self.n_slots, self.n_heads, self.dv_head)
            v_pre = torch.einsum("bmh,bmhv->bhv", w_pre_h.detach(), V_h.detach()).reshape(B, self.d_v)
            err_t = (vt.float() - v_pre).norm(dim=-1, keepdim=True) / (vt.float().norm(dim=-1, keepdim=True) + 1e-6)
            phi_admit = phi_admit * torch.sigmoid(12.0 * (err_t - self.theta_novel))

            w_admit = (slots == m_min).to(w_hit.dtype)
            w_write = torch.clamp(phi_hit * w_hit * 0.85 + phi_admit * w_admit, max=1.0) * live
            alpha = w_write.unsqueeze(-1).to(K.dtype)
            V = (1.0 - alpha) * V + alpha * vt.unsqueeze(1)
            K = (1.0 - alpha) * K + alpha * kt.unsqueeze(1)
            sel = torch.clamp(phi_hit * w_hit + phi_admit * w_admit, max=1.0) * live
            used = torch.clamp(used + (sel > 0.1).float(), max=1.0)
            prio = torch.maximum(prio, sel * pt.float())


    snaps = {
        "K": state["K"].clone().unsqueeze(1),
        "V": state["V"].clone().unsqueeze(1),
        "used": state["used"].clone().unsqueeze(1),
        "visible": visible.reshape(B, T, 1),
    }
    new_state = {"segment": segments[:, -1], "K": K, "V": V, "used": used, "prio": prio}
    return snaps, new_state

def read_causal(self, x, x_emb, ids, snaps, reader_idx=0, seg_mask=None, mask_empty=True):
    """Independent per-head softmax readout over M=256 slots."""
    B, T, _ = x.shape
    n_blocks = T // self.block_size
    q = self.compute_read_query(F.pad(x, (0, 0, 4, 0)), x_emb, ids, reader_idx, seg_mask=seg_mask)[:, 4:]
    q_blk = q.view(B, n_blocks, self.block_size, self.d_k)
    sims_h = self._mh_cosine_per_head(q_blk, snaps["K"])  # [B, N, S, H, M]
    occ = snaps["used"][:, :, None, None, :] >= 0.5  # [B, N, 1, 1, M]
    logits_h = sims_h.masked_fill(~occ, -1e4) / 0.07
    attn_h = F.softmax(logits_h, dim=-1).to(snaps["V"].dtype)  # [B, N, S, H, M]
    readable = occ.any(-1) & snaps["visible"].view(B, n_blocks, self.block_size, 1)
    if mask_empty:
        attn_h = attn_h.masked_fill(~readable.unsqueeze(-1), 0)
    V_h = snaps["V"].view(B, n_blocks, self.n_slots, self.n_heads, self.dv_head)
    out = torch.einsum("bnshm,bnmhv->bnshv", attn_h, V_h).reshape(B, T, self.d_v)
    out = out.masked_fill(~snaps["visible"], 0.0)
    y = self.out_projs[reader_idx](out)
    peak = sims_h.masked_fill(~occ, -1e4).amax(-1).reshape(B, T, self.n_heads)
    peak = peak.masked_fill(~readable.reshape(B, T, 1).expand_as(peak), 0)
    return peak, y * torch.sigmoid(self.r_gates[reader_idx]).to(y.dtype)


def write_blocks(self, x, seg, good, state=None, use_compile=True):
    B, T, _ = x.shape
    NB = T // self.block_size
    p, d_ij, B_ij, tau_ij, I_ij, repel = self.precompute_geometry()
    x_blk = x.view(B, NB, self.block_size, self.d_model)
    g_blk = good.view(B, NB, self.block_size)
    x_pool = (x_blk * g_blk.unsqueeze(-1).to(x.dtype)).sum(2) / g_blk.sum(2, keepdim=True).clamp(min=1.0).to(x.dtype)
    inp_blk = self.w_in(self.in_norm(x_pool)).view(B, NB, 16, self.d_c).float()

    seg_blk = seg.view(B, NB, self.block_size)
    prev_seg = torch.cat([state["seg"][:, None] if state is not None else seg_blk[:, :1, 0], seg_blk[:, :-1, -1]], dim=1)
    rst_blk = (seg_blk[:, :, -1].ne(prev_seg)) | (~g_blk.any(dim=2))

    h_prev = state["h"] if state is not None else x.new_zeros(B, self.n_cols, self.d_c, dtype=torch.float32)
    F_prev = state["F"] if state is not None else x.new_zeros(B, self.n_cols, self.d_f, self.d_f, dtype=torch.float32)

    s_pen = F.softplus(self.s_dist).view(1, self.n_heads, 1, 1)
    geom_bias = -s_pen * d_ij.view(1, 1, self.n_cols, self.n_cols) + B_ij.view(1, 1, self.n_cols, self.n_cols)
    g_route = F.softplus(self.gamma_route)
    g_lat = F.softplus(self.gamma_lat)

    if use_compile and x.is_cuda and torch.is_grad_enabled():
        if self._compiled_scan is None:
            self._compiled_scan = torch.compile(self._scan_impl, fullgraph=True)
        fn = self._compiled_scan
    else:
        fn = self._scan_impl
    outs_R, h_next, F_next = fn(inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat)
    codes = self.w_code(outs_R.to(x.dtype))

    prev_c = state["c"][:, None] if state is not None else codes.new_zeros(B, 1, self.r_dim)
    same_b0 = (seg_blk[:, 0, 0] == state["seg"]).view(B, 1, 1).to(codes.dtype) if state is not None else codes.new_zeros(B, 1, 1)
    c_shift = torch.cat([prev_c * same_b0, codes[:, :-1]], dim=1)
    same_blk = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=x.device), seg_blk[:, 1:, 0].eq(seg_blk[:, :-1, -1])], dim=1)
    c_shift = c_shift * same_blk.unsqueeze(-1).to(codes.dtype)
    c_tok = c_shift.repeat_interleave(self.block_size, dim=1)

    new_state = {"h": h_next.detach(), "F": F_next.detach(), "c": codes[:, -1].detach(), "seg": seg_blk[:, -1, -1].detach()}
    return c_tok, new_state


class Stream:
    def __init__(self, model):
        if model.training:
            raise ValueError('Call model.eval() before streaming')
        self.m = model
        self.cache, self.bank, self.cort = {}, {}, {}
        self.graph = self.spec = None

    @torch.no_grad()
    def reset(self):
        for state in (self.cache, self.bank, self.cort):
            for tensor in state.values():
                tensor.zero_()

    @torch.no_grad()
    def capture(self, ids):
        if not ids.is_cuda or self.spec is not None:
            raise ValueError('Capture a fresh stream using CUDA inputs')
        with torch.cuda.device(ids.device):
            self.input = ids.contiguous().clone()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.step(self.input)
                self.reset()
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                self.output = self._run(self.input)
            self.graph = graph

    @torch.no_grad()
    def step(self, ids):
        spec = (ids.shape, ids.dtype, ids.device)
        if ids.ndim != 2 or ids.size(1) != 16 or ids.device != self.m.embed.weight.device:
            raise ValueError('Expected [B,16] on model device')
        if self.spec is not None and spec != self.spec:
            raise ValueError('Input shape, dtype and device must remain fixed')
        self.spec = spec
        if self.graph is None:
            return self._run(ids)
        self.input.copy_(ids)
        self.graph.replay()
        return self.output.clone()

    def _extend(self, key, x, length):
        if key not in self.cache:
            self.cache[key] = x.new_zeros(x.size(0), length, *x.shape[2:])
        tail = self.cache[key]
        full = torch.cat((tail, x), 1)
        tail.copy_(full[:, -length:])
        return full

    def _run(self, ids):
        m = self.m
        b, n = ids.shape
        if not self.bank:
            self.bank.update(m.cam.init_state(b, ids.device, m.embed.weight.dtype))
            self.bank['segment'] = ids.new_zeros(b, dtype=torch.int32)
            self.cache['offset'] = ids.new_zeros((), dtype=torch.long)
        offset = self.cache['offset']
        positions = offset + torch.arange(n, device=ids.device)
        freq = 10000 ** (-torch.arange(0, DH, 2, device=ids.device) / DH)
        angles = positions[:, None] * freq
        ix = positions.clamp_max(m.cos.size(0)-1)
        inside = (ix == positions)[:, None]
        cos = torch.where(inside, m.cos[ix], angles.cos())
        sin = torch.where(inside, m.sin[ix], angles.sin())
        seg = ids.eq(m.eos).cumsum(1, dtype=torch.int32) + self.bank['segment'][:, None]
        good = ids.ne(m.pad) & ids.ne(m.eos)
        all_seg = self._extend('seg', seg, 128)
        valid = self._extend('good', good, 128)
        allowed = all_seg[:, :, None].eq(all_seg[:, None, :]) & valid[:, None, :]
        allowed |= m.diag[:144, :144]
        tokens = self._extend('tokens', torch.where(good, ids, m.bos), 4)
        emb = m.embed(tokens)
        streams = emb[:, 4:].unsqueeze(2).expand(-1, -1, 4, -1)
        for i, layer in enumerate(m.layers):
            window = WINDOWS[i]
            band = m.band_64 if window == 64 else m.band_128
            mask = allowed & band[:144, :144]

            def filt(canon, raw):
                history = self._extend(canon, raw, 3)
                return m._filter(canon, history, mask[:, -19:, -19:])[:, 3:]

            skip, x, post = m._route(streams, layer.routes[0])
            a = filt(layer.canon_a, layer.an(x))
            z = filt(layer.canon_b, layer.qkv(a)).view(b, n, HEADS + 2 * KV, DH).transpose(1, 2)
            q, k, v = z[:, :HEADS], z[:, HEADS:HEADS + KV], z[:, HEADS + KV:]
            if i == 0:
                kv1 = (k, v)
            else:
                k = torch.lerp(k, kv1[0], m.key_logits[i - 1].sigmoid().to(k.dtype))
                v = torch.lerp(v, kv1[1], layer.vgate(a).sigmoid().transpose(1, 2).unsqueeze(-1).to(v.dtype))
            q = rotate((F.rms_norm(q.float(), (DH,), eps=1e-6) * layer.qk_gain[0]).to(q.dtype), cos, sin)
            k = rotate((F.rms_norm(k.float(), (DH,), eps=1e-6) * layer.qk_gain[1]).to(k.dtype), cos, sin)
            q = q * torch.exp(-layer.log_temp).to(q.dtype)[None, :, None, None]
            k = self._extend((i, 'k'), k.transpose(1, 2), window).transpose(1, 2)
            v = self._extend((i, 'v'), v.transpose(1, 2), window).transpose(1, 2)
            o = reference_softmax1(q, k, v, mask[:, -n:, -window-n:], layer.sink)
            o = o * layer.g1(a).sigmoid().transpose(1, 2).unsqueeze(-1).to(o.dtype)
            delta = layer.attn_out(o.transpose(1, 2).reshape(b, n, -1))
            z = x + delta
            if i == 2:
                if self.cort:
                    self.cort['seg'].copy_(torch.where(offset == 0, seg[:, 0], self.cort['seg']))
                c_tok, cort = write_blocks(m.cortex, z, seg, good, self.cort or None)
                for key, tensor in cort.items():
                    if key not in self.cort:
                        self.cort[key] = torch.empty_like(tensor)
                    self.cort[key].copy_(tensor)
            if i in m.cam_layers:
                r_idx = int(i == m.cam_layers[1])
                lexical = mask[:, -20:, -20:]
                if r_idx == 0:
                    snaps, bank = write_sequence(m.cam, z, emb, tokens, self.bank, seg, lexical)
                    for key, tensor in bank.items():
                        self.bank[key].copy_(tensor)
                peak, r_cam = read_causal(m.cam, z, emb, tokens, snaps, r_idx, lexical, mask_empty=hasattr(m, "arb"))
                cortex = m.cortex.read(c_tok, r_idx)
                if getattr(m, "arb", None) is None:
                    z = z + cortex + r_cam
                else:
                    features = torch.cat((x, r_cam, peak.to(x.dtype)), dim=-1)
                    g = m.arb[r_idx](features).sigmoid().to(delta.dtype)
                    z = x + (1 - g) * delta + g * r_cam + cortex
            streams = skip + post * (z - x).unsqueeze(2)
            skip, x, post = m._route(streams, layer.routes[1])
            a = filt(layer.canon_c, layer.fn(x))
            gate, value = layer.up(a).chunk(2, -1)
            u = filt(layer.canon_d, F.silu(gate) * value)
            streams = skip + post * layer.down(u).unsqueeze(2)
        offset.add_(n)
        return F.linear(m.norm(streams.mean(2)), m.embed.weight)
