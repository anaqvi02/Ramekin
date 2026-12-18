"""G2.9: Balanced Nicefish — continuous local context + fixed-admission DeltaCAM + 1k BPTT chunks."""
import torch
from torch import nn
from torch.nn import functional as F

from g27 import block_masks, safe_l2_norm
from g28 import G28


class G29(G28):
    def __init__(self, idf, eager=False):
        super().__init__(idf, eager=eager)
        # 1. Prevent step-0 noise backlash from sealing CAM.
        for g in self.cam.r_gates:
            nn.init.constant_(g, -3.5)
        # 2. Keep novelty threshold fixed at 0.35 so the bank cannot self-seal.
        with torch.no_grad():
            self.cam.theta_novel.fill_(0.35)
        self.cam.theta_novel.requires_grad_(False)
        # 3. Give salience_proj real dynamic range (sigmoid(-1.5) ≈ 0.182).
        nn.init.constant_(self.cam.salience_proj.bias, -1.5)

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
        # Chain 32-block slices without detaching so BPTT spans the full 1024-token chunk
        # while torch.compile only unrolls a 32-step graph.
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
            from triton_cam_write_g29 import triton_cam_write as write
        k, v, used, *final = write(keys.float(), values.float(), gate.gather(1, idx), valid, keep,
                                   state['K'], state['V'], state['used'], state['prio'],
                                   self.capacity, cam.theta_hit, cam.theta_novel)
        new = {name: t.detach() for name, t in zip(('K', 'V', 'used', 'prio'), final, strict=True)}
        snaps = (safe_l2_norm(k.unflatten(-1, (4, 32))), v.unflatten(-1, (4, 64)), used, visible)
        budget = .01 * F.relu((gate * good).sum() / good.sum().clamp_min(1) - .15).square()
        return snaps, new, budget


def build(idf, device):
    return G29(idf, eager=torch.device(device).type != 'cuda').to(device)
