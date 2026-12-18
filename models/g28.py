"""G2.8: G2.7 with bounded detached local history across 256-token chunks."""
import torch
from torch.nn import functional as F

from g27 import G27, WINDOWS, safe_l2_norm

# Exact receptive fields: W=128 + canon_a(3) + canon_b(3) = 133 -> 144 (mult of 16);
# canon_c(3) + canon_d(3) = 6 -> 8; lexical pool max lag 4 -> 8.
ATTN_HIST = 144
MLP_HIST = 8
LEX_HIST = 8


class G28(G27):
    def turbo(self, ids, segment, good, emb, state):
        from fast_backbone import precompute_canon_masks
        from nicefish_g25b_turbo_v6a import _mlp_block_v6, _route_with_mean, _swa_block_v6
        from nicefish_g25b_turbo_v7 import _cam_read_v7
        from triton_lexpool import triton_lex_pool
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

        cam = self.cam
        lex_len = min(length, n + LEX_HIST)
        lex_ids = context[:, -lex_len:]
        if lex_len > n:
            lex_emb = torch.cat((self.embed(lex_ids[:, :-n]).detach(), emb), 1).contiguous()
        else:
            lex_emb = emb.contiguous()
        lex_entropy = (cam.idf_prior[lex_ids] + cam.s_ent_net(lex_emb).squeeze(-1).float()).contiguous()
        lex_seg = seg[:, -lex_len:].contiguous()
        lex_valid = valid[:, -lex_len:].contiguous()

        def lexical(start):
            pooled = triton_lex_pool(lex_emb, lex_entropy, lex_seg, lex_valid, start, 5 - start)
            return safe_l2_norm(cam.w_lex(pooled[:, -n:]).reshape(b, n, 2, 32))

        query = lexical(0)
        key = lexical(1)
        entropy = lex_entropy[:, -n:].contiguous()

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
                    snaps, new_cam, budget = self.write_cam(z, emb, ids, None, segment, good,
                                                            state and state['cam'], key, entropy)
                read = _cam_read_v7(z, query, *snaps, cam.r_norms[j].weight, cam.q_ctx_projs[j].weight,
                                    cam.out_projs[j].weight, cam.r_gates[j])
                delta = delta + self.cortex.read(codes, j) + read
            mean = mean + delta.float()
            skip, a, post = mix(skip, post, delta, mean, layer.routes[1])
            delta = self.mlp_kernel(
                layer.canon_c.weight, layer.canon_d.weight, layer.fn.weight, layer.up.weight,
                layer.down.weight, extend(f'mlp{i}', a, MLP_HIST), *canon_mlp)[:, -n:].contiguous()
            mean = mean + delta.float()
            if i + 1 < len(self.layers):
                skip, a, post = mix(skip, post, delta, mean, self.layers[i + 1].routes[0])
        return mean, repel + budget, dict(cort=cortex, cam=new_cam, local=local)

    def logits(self, x, state=None):
        """Commit complete 256-token blocks; buffer partial tails without mutating state."""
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


def build(idf, device):
    return G28(idf, eager=torch.device(device).type != 'cuda').to(device)
