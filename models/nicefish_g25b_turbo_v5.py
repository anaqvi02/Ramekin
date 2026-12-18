"""nicefish-g2.5_b Turbo V5: Persistent Triton DeltaCAM Writer (M=64 for T=256, M=256 for 8k) + V4."""
import torch
import torch.nn.functional as F

from nicefish_g25b_turbo_v4 import build_turbo_v4
from triton_cam_write import triton_cam_write


def build_turbo_v5(idf_prior, dev, compile_parts=True, flex=True, force_m256=False):
    m = build_turbo_v4(idf_prior, dev, compile_parts=compile_parts, flex=flex)
    m._m256_buf = torch.tensor([256], device=dev, dtype=torch.long)
    cam = m.cam

    def persistent_write_sequence(x, x_emb, ids, state=None, segments=None, seg_mask=None):
        B, T, _ = x.shape
        M_eff = 64 if (cam.training and state is None and not force_m256) else cam.n_slots
        if state is None:
            K_init = torch.zeros(B, M_eff, cam.d_k, device=x.device, dtype=x.dtype)
            V_init = torch.zeros(B, M_eff, cam.d_v, device=x.device, dtype=x.dtype)
            used_init = torch.zeros(B, M_eff, device=x.device, dtype=torch.float32)
            prio_init = torch.zeros(B, M_eff, device=x.device, dtype=torch.float32)
            seg_init = segments[:, 0] if segments is not None else torch.zeros(B, device=x.device, dtype=torch.long)
        else:
            K_init, V_init, used_init, prio_init, seg_init = (
                state["K"], state["V"], state["used"], state["prio"], state["segment"]
            )

        h = cam.w_norm(x)
        k = cam.compute_write_key(h, x_emb, ids, seg_mask=seg_mask)
        v = cam.v_proj(h)
        salience = torch.sigmoid(cam.salience_proj(h)).squeeze(-1)

        n_blocks = T // cam.block_size
        sal_blocks = salience.view(B, n_blocks, cam.block_size)
        if segments is None:
            segments = torch.zeros((B, T), device=x.device, dtype=torch.long)
        seg = segments.reshape_as(sal_blocks)
        prev = torch.cat([seg_init[:, None], seg[:, :-1, -1]], 1)
        visible = seg == prev.unsqueeze(-1)
        keep = seg[:, :, -1] == prev
        eligible = seg == seg[:, :, -1:]
        sal_blocks = sal_blocks.masked_fill(~eligible, -1.0)
        _, top_idx = torch.topk(sal_blocks, cam.top_k, dim=-1)
        top_idx, _ = torch.sort(top_idx, dim=-1)

        valid = eligible.gather(2, top_idx).flatten(1)
        idx = (top_idx + torch.arange(n_blocks, device=x.device)[None, :, None] * cam.block_size).flatten(1)
        keys = k.gather(1, idx.unsqueeze(-1).expand(-1, -1, k.size(-1)))
        vals = v.gather(1, idx.unsqueeze(-1).expand(-1, -1, v.size(-1)))
        gates = salience.gather(1, idx)

        m_cap = m._m_cap_buf.view(1) if (cam.training and not force_m256) else m._m256_buf
        K_snaps, V_snaps, used_snaps, K_fin, V_fin, used_fin, prio_fin = triton_cam_write(
            keys, vals, gates, valid, keep,
            K_init, V_init, used_init, prio_init,
            m_cap, cam.theta_hit, cam.theta_novel,
        )

        snaps = {"K": K_snaps, "V": V_snaps, "used": used_snaps, "visible": visible.reshape(B, T, 1)}
        new_state = {"segment": segments[:, -1], "K": K_fin, "V": V_fin, "used": used_fin, "prio": prio_fin}
        budget_loss = 0.05 * F.relu(salience.float().mean() - 0.008).square()
        stats = {"diffuse_loss": budget_loss / 0.1}
        if m.log_stats:
            stats.update(
                active_slots=float(used_fin.sum(dim=-1).mean().detach().item()),
                p_write=float(salience.detach().mean().item()),
                cam_occ=float((used_fin.sum(dim=-1) / cam.n_slots).mean().detach().item()),
            )
        return snaps, new_state, stats

    cam.write_sequence = persistent_write_sequence
    return m
