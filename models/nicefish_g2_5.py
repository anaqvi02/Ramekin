"""nicefish-g2.5 Wave 3:
- g2.5_a: Tied H=2+2 per-head Content-Salience (IDF-seeded s_ent + shared W_lex) + Reconstruction-Error Dedup Write Gate
- g2.5_b: g2.5_a + Stochastic SWA Window Clamping (W=16 on 20% of training steps)
- g2.5_c: g2.5_b + Aux DeltaCAM-only CE loss (0.1 * CE(norm(r_cam_L5), y))
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

D = 512
HEADS = 8
KV = 8
DH = 64
WINDOWS = (64, 64, 64, 64, 128, 128)
CAP = 20_191_744


def safe_l2_norm(x, dim=-1, eps=1e-8):
    return x / torch.sqrt((x.float() ** 2).sum(dim=dim, keepdim=True) + eps).to(x.dtype)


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


class DeltaCAMG25(nn.Module):
    """Tied H=2+2 Content-Salience DeltaCAM (2 shared IDF-seeded lexical heads + 2 contextual heads, independent per-head softmax readout, dedup write gate)."""

    def __init__(self, d_model=512, n_slots=256, d_k=128, d_v=256, n_heads=4, block_size=16, top_k=4, theta_hit=0.65, idf_prior=None):
        super().__init__()
        self.n_slots, self.d_k, self.d_v = n_slots, d_k, d_v
        self.n_heads = n_heads
        self.d_head = d_k // n_heads  # 32
        self.dv_head = d_v // n_heads  # 64
        self.block_size, self.top_k = block_size, top_k
        self.theta_hit = theta_hit

        if idf_prior is None:
            idf_prior = torch.zeros(4096, dtype=torch.float32)
        self.register_buffer("idf_prior", idf_prior.float(), persistent=True)

        # Shared content-salience scorer & shared lexical projection (heads 0..1 = 64 dims)
        self.s_ent_net = nn.Linear(d_model, 1)
        nn.init.zeros_(self.s_ent_net.weight)
        nn.init.zeros_(self.s_ent_net.bias)
        self.w_lex = nn.Linear(d_model, 2 * self.d_head, bias=False)
        nn.init.normal_(self.w_lex.weight, std=0.02)

        # Contextual heads 2..3 (64 dims)
        self.w_norm = nn.RMSNorm(d_model)
        self.k_ctx_proj = nn.Linear(d_model, 2 * self.d_head, bias=False)
        self.v_proj = nn.Linear(d_model, d_v, bias=False)
        self.salience_proj = nn.Linear(d_model, 1)
        nn.init.constant_(self.salience_proj.bias, -4.5)

        # Reconstruction-error dedup write gate
        self.theta_novel = nn.Parameter(torch.tensor(0.35))

        # Per-reader contextual queries & output projections
        self.r_norms = nn.ModuleList([nn.RMSNorm(d_model) for _ in range(2)])
        self.q_ctx_projs = nn.ModuleList([nn.Linear(d_model, 2 * self.d_head, bias=False) for _ in range(2)])
        self.out_projs = nn.ModuleList([nn.Linear(d_v, d_model, bias=False) for _ in range(2)])
        self.r_gates = nn.ParameterList([nn.Parameter(torch.full((1,), 0.5)) for _ in range(2)])

    def init_state(self, B, device, dtype):
        return {
            "K": torch.zeros(B, self.n_slots, self.d_k, device=device, dtype=dtype),
            "V": torch.zeros(B, self.n_slots, self.d_v, device=device, dtype=dtype),
            "used": torch.zeros(B, self.n_slots, device=device, dtype=torch.float32),
            "prio": torch.zeros(B, self.n_slots, device=device, dtype=torch.float32),
        }

    def _pool_lexical(self, x_emb, ids, seg_mask, lags):
        """Causal content-salience weighted pooling of x_emb over specified lags."""
        B, T, D_ = x_emb.shape
        s_tok = self.idf_prior[ids] + self.s_ent_net(x_emb).squeeze(-1).float()  # [B, T]
        x_lags, s_lags, m_lags = [], [], []
        for l in lags:
            if l == 0:
                x_lags.append(x_emb)
                s_lags.append(s_tok)
                m_lags.append(torch.ones(B, T, dtype=torch.bool, device=x_emb.device))
            else:
                xl = F.pad(x_emb[:, :-l], (0, 0, l, 0)) if T > l else torch.zeros_like(x_emb)
                sl = F.pad(s_tok[:, :-l], (l, 0)) if T > l else torch.zeros_like(s_tok)
                if seg_mask is not None and T > l:
                    ml = F.pad(seg_mask.diagonal(-l, 1, 2), (l, 0), value=False)
                elif T > l:
                    ml = torch.ones(B, T, dtype=torch.bool, device=x_emb.device)
                    ml[:, :l] = False
                else:
                    ml = torch.zeros(B, T, dtype=torch.bool, device=x_emb.device)
                x_lags.append(xl)
                s_lags.append(sl)
                m_lags.append(ml)
        X_win = torch.stack(x_lags, dim=2)  # [B, T, L, D]
        S_win = torch.stack(s_lags, dim=2)  # [B, T, L]
        M_win = torch.stack(m_lags, dim=2)  # [B, T, L]
        has_any = M_win.any(dim=-1, keepdim=True)
        S_masked = S_win.masked_fill(~M_win, -1e4)
        w = F.softmax(S_masked, dim=-1) * M_win.float()
        w = torch.where(has_any, w, torch.zeros_like(w))
        pooled = (w.unsqueeze(-1).to(x_emb.dtype) * X_win).sum(dim=2)  # [B, T, D]
        lex_h = self.w_lex(pooled).view(B, T, 2, self.d_head)
        return safe_l2_norm(lex_h, dim=-1, eps=1e-8)

    def compute_write_key(self, h, x_emb, ids, seg_mask=None):
        B, T, _ = h.shape
        k_lex = self._pool_lexical(x_emb, ids, seg_mask, lags=(1, 2, 3, 4))  # [B, T, 2, 32]
        k_ctx = safe_l2_norm(self.k_ctx_proj(h).view(B, T, 2, self.d_head), dim=-1, eps=1e-8)
        return torch.cat([k_lex, k_ctx], dim=2).reshape(B, T, self.d_k)

    def compute_read_query(self, x, x_emb, ids, reader_idx, seg_mask=None):
        B, T, _ = x.shape
        q_lex = self._pool_lexical(x_emb, ids, seg_mask, lags=(0, 1, 2, 3, 4))  # [B, T, 2, 32]
        q_ctx = safe_l2_norm(self.q_ctx_projs[reader_idx](self.r_norms[reader_idx](x)).view(B, T, 2, self.d_head), dim=-1, eps=1e-8)
        return torch.cat([q_lex, q_ctx], dim=2).reshape(B, T, self.d_k)

    def _mh_cosine_per_head(self, q_flat, K_flat):
        """Returns per-head cosine similarity: [..., H] or [B, N, S, H, M]."""
        qh = safe_l2_norm(q_flat.float().view(*q_flat.shape[:-1], self.n_heads, self.d_head), dim=-1, eps=1e-8)
        Kh = safe_l2_norm(K_flat.float().view(*K_flat.shape[:-1], self.n_heads, self.d_head), dim=-1, eps=1e-8)
        if qh.ndim == 3:
            return torch.einsum("bhd,bmhd->bmh", qh, Kh)  # [B, M, H]
        return torch.einsum("bnshd,bnmhd->bnshm", qh, Kh)  # [B, N, S, H, M]

    @torch.compiler.disable
    def write_sequence(self, x, x_emb, ids, state=None, segments=None, seg_mask=None):
        B, T, _ = x.shape
        assert T % self.block_size == 0
        if state is None:
            state = self.init_state(B, x.device, x.dtype)

        h = self.w_norm(x)
        k = self.compute_write_key(h, x_emb, ids, seg_mask=seg_mask)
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

        K_snaps, V_snaps, used_snaps = [], [], []
        hit_rates = []

        for b in range(n_blocks):
            K_snaps.append(K)
            V_snaps.append(V)
            used_snaps.append(used)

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
                hit_rates.append((phi_hit * live).sum())

        snaps = {
            "K": torch.stack(K_snaps, dim=1),
            "V": torch.stack(V_snaps, dim=1),
            "used": torch.stack(used_snaps, dim=1),
            "visible": visible.reshape(B, T, 1),
        }
        new_state = {"segment": segments[:, -1], "K": K, "V": V, "used": used, "prio": prio}
        count = valid.sum().float().clamp(min=1.0)
        budget_loss = 0.05 * F.relu(salience.float().mean() - 0.008).square()
        stats = {
            "diffuse_loss": budget_loss / 0.1,
            "match_rate": float((torch.stack(hit_rates).sum() / count).detach().item()),
            "active_slots": float(used.sum(dim=-1).mean().detach().item()),
            "p_write": float(salience.detach().mean().item()),
            "cam_occ": float((used.sum(dim=-1) / self.n_slots).mean().detach().item()),
        }
        return snaps, new_state, stats

    def read_causal(self, x, x_emb, ids, snaps, reader_idx=0, seg_mask=None):
        """Independent per-head softmax readout over M=256 slots."""
        B, T, _ = x.shape
        n_blocks = T // self.block_size
        q = self.compute_read_query(x, x_emb, ids, reader_idx, seg_mask=seg_mask)
        q_blk = q.view(B, n_blocks, self.block_size, self.d_k)
        sims_h = self._mh_cosine_per_head(q_blk, snaps["K"])  # [B, N, S, H, M]
        occ = snaps["used"][:, :, None, None, :] >= 0.5  # [B, N, 1, 1, M]
        logits_h = sims_h.masked_fill(~occ, -1e4) / 0.07
        attn_h = F.softmax(logits_h, dim=-1).to(snaps["V"].dtype)  # [B, N, S, H, M]
        V_h = snaps["V"].view(B, n_blocks, self.n_slots, self.n_heads, self.dv_head)
        out = torch.einsum("bnshm,bnmhv->bnshv", attn_h, V_h).reshape(B, T, self.d_v)
        out = out.masked_fill(~snaps["visible"], 0.0)
        y = self.out_projs[reader_idx](out)
        return y * torch.sigmoid(self.r_gates[reader_idx]).to(y.dtype)


class ParallelBlockCortex(nn.Module):
    """6D Spatial-Brain sidecar running at BLOCK=8, K=2 ticks."""

    def __init__(self, d_model=512, n_cols=64, d_c=64, n_heads=4, d_f=16, block_size=8, k_ticks=2):
        super().__init__()
        self.d_model = d_model
        self.n_cols = n_cols
        self.d_c = d_c
        self.n_heads = n_heads
        self.d_h = d_c // n_heads
        self.d_f = d_f
        self.block_size = block_size
        self.k_ticks = k_ticks
        self.r_dim = d_model // 2

        ix = torch.arange(n_cols)
        q6 = (((ix[:, None] >> torch.arange(6)) & 1).float() * 2.0 - 1.0) * 0.85
        self.register_buffer("pos_init", q6, persistent=False)
        self.pos_raw = nn.Parameter(q6.clone())
        self.R_squash = 2.0
        self.repel_mu = 1e-4
        self.repel_sigma2 = 0.25

        self.B_u = nn.Parameter(torch.randn(n_cols, 8) * 0.02)
        self.B_v = nn.Parameter(torch.randn(n_cols, 8) * 0.02)
        self.B_sparse = nn.Parameter(torch.zeros(n_cols, n_cols))
        self.register_buffer("off_diag", ~torch.eye(n_cols, dtype=torch.bool), persistent=False)

        self.s_dist = nn.Parameter(torch.zeros(n_heads))
        self.delay_alpha = nn.Parameter(torch.tensor(2.0))
        self.delay_r = nn.Parameter(torch.tensor(2.2))
        self.delay_beta = nn.Parameter(torch.tensor(1.0))
        self.shunt_kappa = nn.Parameter(torch.tensor(1.0))
        self.gamma_route = nn.Parameter(torch.tensor(-1.5))
        self.gamma_lat = nn.Parameter(torch.tensor(-1.5))

        self.in_norm = nn.RMSNorm(d_model, eps=1e-5)
        self.w_in = nn.Linear(d_model, 16 * d_c, bias=False)
        self.w_code = nn.Linear(16 * d_c, self.r_dim, bias=False)
        nn.init.normal_(self.w_in.weight, std=0.02)
        nn.init.normal_(self.w_code.weight, std=0.02)

        self.r_norms = nn.ModuleList([nn.RMSNorm(self.r_dim, eps=1e-5) for _ in range(2)])
        self.r_projs = nn.ModuleList([nn.Linear(self.r_dim, d_model, bias=False) for _ in range(2)])
        self.r_gammas = nn.ParameterList([nn.Parameter(torch.full((1,), 0.05)) for _ in range(2)])
        for p_ in self.r_projs:
            nn.init.normal_(p_.weight, std=0.02 / math.sqrt(12))

        self.col_norm = nn.RMSNorm(d_c, eps=1e-5)
        self.q_proj = nn.Linear(d_c, d_c, bias=False)
        self.k_proj = nn.Linear(d_c, d_c, bias=False)
        self.v_drive_proj = nn.Linear(d_c, d_c, bias=False)
        self.v_nmda_proj = nn.Linear(d_c, d_c, bias=False)
        self.w_nmda = nn.Linear(d_c, d_c)
        self.gate_proj = nn.Linear(2 * d_c, d_c)
        nn.init.constant_(self.gate_proj.bias, 0.5)

        self.fk_proj = nn.Linear(d_c, d_f, bias=False)
        self.fv_proj = nn.Linear(d_c, d_f, bias=False)
        self.fq_proj = nn.Linear(d_c, d_f, bias=False)
        self.fa_proj = nn.Linear(d_c, 1)
        self.fb_proj = nn.Linear(d_c, 1)
        nn.init.constant_(self.fa_proj.bias, 2.0)
        nn.init.constant_(self.fb_proj.bias, -1.0)
        self.f_out_proj = nn.Linear(d_f, d_c, bias=False)
        self._compiled_scan = None

    def precompute_geometry(self):
        r2 = (self.pos_raw ** 2).sum(dim=-1, keepdim=True)
        p = self.pos_raw / torch.sqrt(1.0 + r2 / (self.R_squash ** 2))
        diff = p.unsqueeze(1) - p.unsqueeze(0)
        d_ij = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6) * self.off_diag.float()
        B_ij = (self.B_u @ self.B_v.t() + self.B_sparse) * self.off_diag.float()
        tau_tok = torch.sigmoid(self.delay_alpha * (d_ij - self.delay_r) - self.delay_beta * B_ij)
        tau_ij = tau_tok.pow(4.0)
        lat_logits = (-F.softplus(self.shunt_kappa) * d_ij).masked_fill(~self.off_diag, -1e4)
        I_ij = F.softmax(lat_logits, dim=-1) * self.off_diag.float()
        repel = self.repel_mu * (torch.exp(-(d_ij ** 2) / self.repel_sigma2) * self.off_diag.float()).sum() / (self.n_cols * (self.n_cols - 1))
        return p, d_ij, B_ij, tau_ij, I_ij, repel

    def _scan_impl(self, inp_blk, rst_blk, h_prev, F_prev, tau_ij, geom_bias, I_ij, g_route, g_lat):
        B, NB, _, _ = inp_blk.shape
        N, H, dh = self.n_cols, self.n_heads, self.d_h
        proj_dtype = torch.bfloat16 if torch.is_autocast_enabled("cuda") else self.k_proj.weight.dtype
        tau_4d = tau_ij.view(1, 1, N, N).to(proj_dtype)
        one_m_tau = 1.0 - tau_4d
        geom_bf = geom_bias.to(proj_dtype)
        I_exp = I_ij.unsqueeze(0).expand(B, -1, -1)

        outs_R = []
        for b in range(NB):
            rst = rst_blk[:, b, None, None]
            h_prev = h_prev.masked_fill(rst, 0.0)
            F_prev = F_prev.masked_fill(rst.unsqueeze(-1), 0.0)
            h_cur = torch.cat([h_prev[:, :16] + inp_blk[:, b], h_prev[:, 16:]], dim=1)
            hn_prev = self.col_norm(h_prev).to(proj_dtype)
            k_prev = self.k_proj(hn_prev).view(B, N, H, dh)
            vd_prev = self.v_drive_proj(hn_prev).view(B, N, H, dh)
            vn_prev = self.v_nmda_proj(hn_prev).view(B, N, H, dh)
            qf = safe_l2_norm(self.fq_proj(hn_prev))
            f_msg = self.f_out_proj(torch.einsum("bnij,bnj->bni", F_prev, qf.float()).to(proj_dtype))
            for _ in range(self.k_ticks):
                hn_cur = self.col_norm(h_cur).to(proj_dtype)
                q = self.q_proj(hn_cur).view(B, N, H, dh).permute(0, 2, 1, 3)
                k_cur = self.k_proj(hn_cur).view(B, N, H, dh)
                vd_cur = self.v_drive_proj(hn_cur).view(B, N, H, dh)
                vn_cur = self.v_nmda_proj(hn_cur).view(B, N, H, dh)
                logits = (one_m_tau * torch.einsum("bhid,bjhd->bhij", q, k_cur) + tau_4d * torch.einsum("bhid,bjhd->bhij", q, k_prev)) / math.sqrt(dh) + geom_bf
                A = F.softmax(logits.float(), dim=-1)
                A_bar = A.mean(dim=1)
                A_fast = (A * one_m_tau.float()).to(proj_dtype)
                A_slow = (A * tau_4d.float()).to(proj_dtype)
                m_drive = (torch.einsum("bhij,bjhd->bihd", A_fast, vd_cur) + torch.einsum("bhij,bjhd->bihd", A_slow, vd_prev)).reshape(B, N, self.d_c)
                m_nmda = (torch.einsum("bhij,bjhd->bihd", A_fast, vn_cur) + torch.einsum("bhij,bjhd->bihd", A_slow, vn_prev)).reshape(B, N, self.d_c)
                m_drive = m_drive + torch.bmm(A_bar.to(proj_dtype), f_msg)
                u = m_drive.float() * torch.sigmoid(self.w_nmda(m_nmda).float())
                m_norm = torch.sqrt((m_drive.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6)
                u_norm = torch.sqrt((u ** 2).sum(dim=-1, keepdim=True) + 1e-6)
                denom = torch.sqrt(1e-6 + (u ** 2).mean(dim=-1, keepdim=True)) * (1.0 + g_route * torch.bmm(A_bar, m_norm) + g_lat * torch.bmm(I_exp, u_norm))
                u_hat = u / denom
                g = torch.sigmoid(self.gate_proj(torch.cat([h_cur.to(proj_dtype), u_hat.to(proj_dtype)], dim=-1)).float())
                h_cur = (1.0 - g) * h_cur + g * u_hat
            h_bf = h_cur.to(proj_dtype)
            kf = safe_l2_norm(self.fk_proj(h_bf)).float()
            vf = self.fv_proj(h_bf).float()
            af = torch.sigmoid(self.fa_proj(h_bf).float()).unsqueeze(-1)
            bf = torch.sigmoid(self.fb_proj(h_bf).float()).unsqueeze(-1)
            F_dec = af * F_prev
            F_cur = F_dec + bf * (vf - torch.einsum("bnij,bnj->bni", F_dec, kf)).unsqueeze(-1) * kf.unsqueeze(-2)
            h_prev, F_prev = h_cur, F_cur
            outs_R.append(h_cur[:, 48:].reshape(B, 16 * self.d_c))
        return torch.stack(outs_R, dim=1), h_prev, F_prev

    @torch.compiler.disable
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
        diag = dict(
            pos_disp=float((p.detach() - self.pos_init).norm(dim=-1).mean().item()),
            dist_std=float(d_ij.detach()[self.off_diag].std().item()),
            tau_mean=float(tau_ij.detach()[self.off_diag].mean().item()),
            repel_loss=repel,
        )
        return c_tok, new_state, diag

    def read(self, c_tok, reader_idx):
        return self.r_projs[reader_idx](self.r_norms[reader_idx](c_tok)) * self.r_gammas[reader_idx].to(c_tok.dtype)


class NicefishG2_5Base(nn.Module):
    """Wave 3 base: g2.3_c backbone + Tied H=2+2 IDF Content-Salience DeltaCAM + Dedup."""

    def __init__(self, d_ff=1056, flex=False, use_compile=True, idf_prior=None, aux_cam_loss=False):
        super().__init__()
        self.d_ff = d_ff
        self.flex_enabled = flex
        self.use_compile = use_compile
        self.aux_cam_loss = aux_cam_loss
        self.swa_layers = (0, 1, 2, 3, 4, 5)
        self.cam_layers = (3, 5)
        self.pad, self.bos, self.eos = 0, 1, 2
        self.stats = {}
        self._next_tbptt = None
        self._last_r_cam_l5 = None

        self.embed = nn.Embedding(4096, D)
        nn.init.normal_(self.embed.weight, std=0.02)
        pos = torch.arange(2048)
        ang = pos[:, None] * 10000 ** (-torch.arange(0, DH, 2) / DH)
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)
        self.register_buffer("diag", torch.eye(2048, dtype=torch.bool), persistent=False)
        lag = pos[:, None] - pos[None, :]
        self.register_buffer("band_16", (lag >= 0) & (lag < 16), persistent=False)
        self.register_buffer("band_64", (lag >= 0) & (lag < 64), persistent=False)
        self.register_buffer("band_128", (lag >= 0) & (lag < 128), persistent=False)

        self.key_logits = nn.Parameter(torch.full((5,), -2.0))

        self.layers = nn.ModuleList()
        qkv_out = (HEADS + 2 * KV) * DH
        for i in range(6):
            layer = nn.Module()
            layer.an = nn.RMSNorm(D, eps=1e-5)
            layer.fn = nn.RMSNorm(D, eps=1e-5)
            layer.routes = nn.ModuleList(nn.Linear(D, 24) for _ in range(2))
            for j, route in enumerate(layer.routes):
                nn.init.normal_(route.weight, std=0.0005)
                with torch.no_grad():
                    route.bias.zero_()
                    route.bias[:16].view(4, 4).fill_diagonal_(6.0)
                    lane = 3 if j else (1 if i == 1 else 2 if i in (2, 4) else 0)
                    route.bias[16 + lane] = route.bias[20 + lane] = 0.04
            layer.canon_a = nn.Conv1d(D, D, 4, groups=D, bias=False)
            layer.canon_c = nn.Conv1d(D, D, 4, groups=D, bias=False)
            nn.init.normal_(layer.canon_a.weight, std=0.02)
            nn.init.normal_(layer.canon_c.weight, std=0.02)
            layer.qkv = nn.Linear(D, qkv_out, bias=False)
            layer.canon_b = nn.Conv1d(qkv_out, qkv_out, 4, groups=qkv_out, bias=False)
            layer.attn_out = nn.Linear(HEADS * DH, D, bias=False)
            nn.init.normal_(layer.qkv.weight, std=0.02)
            nn.init.normal_(layer.canon_b.weight, std=0.02)
            nn.init.normal_(layer.attn_out.weight, std=0.02 / math.sqrt(12))
            layer.qk_gain = nn.Parameter(torch.ones(2, HEADS, 1, DH))
            layer.sink = nn.Parameter(torch.zeros(1, HEADS, 1, 1))
            layer.log_temp = nn.Parameter(torch.zeros(HEADS))

            layer.g1 = nn.Linear(D, HEADS)
            nn.init.zeros_(layer.g1.weight)
            nn.init.constant_(layer.g1.bias, 2.0)
            if i > 0:
                layer.vgate = nn.Linear(D, HEADS)
                nn.init.zeros_(layer.vgate.weight)
                nn.init.constant_(layer.vgate.bias, -2.0)
            layer.canon_d = nn.Conv1d(self.d_ff, self.d_ff, 4, groups=self.d_ff, bias=False)
            nn.init.zeros_(layer.canon_d.weight)

            layer.up = nn.Linear(D, 2 * self.d_ff, bias=False)
            layer.down = nn.Linear(self.d_ff, D, bias=False)
            nn.init.normal_(layer.up.weight, std=0.02)
            nn.init.normal_(layer.down.weight, std=0.02 / math.sqrt(12))
            self.layers.append(layer)

        self.cortex = ParallelBlockCortex(d_model=D)
        self.cam = DeltaCAMG25(d_model=D, n_slots=256, theta_hit=0.65, idf_prior=idf_prior)
        self.norm = nn.RMSNorm(D, eps=1e-5)

    @staticmethod
    def _filter(canon, raw, mask):
        taps = canon.weight[:, 0, :].to(raw.dtype)
        delta = raw * taps[:, 3]
        for lag in (1, 2, 3):
            allowed = mask.diagonal(-lag, 1, 2).unsqueeze(-1)
            term = raw[:, :-lag] * taps[:, 3 - lag] * allowed
            delta = delta + F.pad(term, (0, 0, lag, 0))
        return raw + delta

    def _route(self, x, proj):
        with torch.autocast(x.device.type, enabled=False):
            logits = proj(x.mean(2).float())
            res = logits[..., :16].reshape(*x.shape[:2], 4, 4).softmax(-1)
            for step in range(15):
                if step:
                    res = res / res.sum(-1, keepdim=True)
                res = res / res.sum(-2, keepdim=True)
            pre = logits[..., 16:20].softmax(-1)
            post = logits[..., 20:].softmax(-1)
            return res @ x.float(), (pre.unsqueeze(-1) * x).sum(2), 4 * post.unsqueeze(-1)

    def make_block_mask(self, ids, clamp_w16=False):
        from torch.nn.attention.flex_attention import create_block_mask
        n0 = ids.size(1)
        n = (n0 + 15) // 16 * 16
        ids = F.pad(ids, (0, n - n0))
        seg = ids.eq(self.eos).to(torch.int32).cumsum(1, dtype=torch.int32)
        good = ids.ne(self.pad) & ids.ne(self.eos)
        allowed = (seg[:, :, None].eq(seg[:, None, :]) & good[:, None, :]) | self.diag[:n, :n]
        if clamp_w16:
            m16 = allowed & self.band_16[:n, :n]
            bm16 = create_block_mask(lambda b, h, qi, ki: m16[b, qi, ki], B=ids.size(0), H=None, Q_LEN=n, KV_LEN=n, device=ids.device)
            return (bm16, bm16)
        m64 = allowed & self.band_64[:n, :n]
        m128 = allowed & self.band_128[:n, :n]
        bm64 = create_block_mask(lambda b, h, qi, ki: m64[b, qi, ki], B=ids.size(0), H=None, Q_LEN=n, KV_LEN=n, device=ids.device)
        bm128 = create_block_mask(lambda b, h, qi, ki: m128[b, qi, ki], B=ids.size(0), H=None, Q_LEN=n, KV_LEN=n, device=ids.device)
        return (bm64, bm128)

    def _swa(self, layer, x, mask, kv1, idx, block_mask=None):
        b, n, d = x.shape
        a = self._filter(layer.canon_a, layer.an(x), mask)
        z = self._filter(layer.canon_b, layer.qkv(a), mask).view(b, n, HEADS + 2 * KV, DH).transpose(1, 2)
        q, k, v = z[:, :HEADS], z[:, HEADS:HEADS + KV], z[:, HEADS + KV:]
        if idx == 0:
            kv1 = (k, v)
        else:
            k = torch.lerp(k, kv1[0], self.key_logits[idx - 1].sigmoid().to(k.dtype))
            v = torch.lerp(v, kv1[1], layer.vgate(a).sigmoid().transpose(1, 2).unsqueeze(-1).to(v.dtype))
        cos, sin = self.cos[:n].to(q.dtype), self.sin[:n].to(q.dtype)
        q = rotate((F.rms_norm(q.float(), (DH,), eps=1e-6) * layer.qk_gain[0]).to(q.dtype), cos, sin)
        k = rotate((F.rms_norm(k.float(), (DH,), eps=1e-6) * layer.qk_gain[1]).to(k.dtype), cos, sin)
        q = q * torch.exp(-layer.log_temp).to(q.dtype)[None, :, None, None]
        if self.flex_enabled:
            from torch.nn.attention.flex_attention import flex_attention, create_block_mask
            bm = block_mask if block_mask is not None else create_block_mask(
                lambda bb, hh, qi, ki: mask[bb, qi, ki], B=b, H=None, Q_LEN=n, KV_LEN=n, device=q.device)
            o, lse = flex_attention(q, k, v, block_mask=bm, return_lse=True)
            lse = lse.reshape(b, HEADS, n)
            o = o * torch.sigmoid(lse.float() - layer.sink.float().reshape(1, -1, 1)).unsqueeze(-1).to(o.dtype)
        else:
            o = reference_softmax1(q, k, v, mask, layer.sink)
        o = o * layer.g1(a).sigmoid().transpose(1, 2).unsqueeze(-1).to(o.dtype)
        return layer.attn_out(o.transpose(1, 2).reshape(b, n, d)), kv1

    def forward(self, ids, block_mask=None, tbptt_state=None, clamp_w16=False):
        n0 = ids.size(1)
        ids = F.pad(ids, (0, (-n0) % 16))
        n = ids.size(1)
        seg = ids.eq(self.eos).to(torch.int32).cumsum(1, dtype=torch.int32)
        good = ids.ne(self.pad) & ids.ne(self.eos)
        allowed = (seg[:, :, None].eq(seg[:, None, :]) & good[:, None, :]) | self.diag[:n, :n]
        tok_ids = torch.where(good, ids, self.bos)
        x_emb = self.embed(tok_ids)
        streams = x_emb.unsqueeze(2).expand(-1, -1, 4, -1)

        bm64, bm128 = block_mask if isinstance(block_mask, tuple) else (block_mask, block_mask)
        c_tok = snaps = kv1 = None
        cort_diag = {}
        new_cort = None
        cort_in_state = tbptt_state["cort"] if tbptt_state is not None else None
        self._last_r_cam_l5 = None

        for i, layer in enumerate(self.layers):
            win_band = self.band_16 if clamp_w16 else (self.band_64 if WINDOWS[i] == 64 else self.band_128)
            mask = allowed & win_band[:n, :n]
            bm_i = bm64 if (clamp_w16 or WINDOWS[i] == 64) else bm128
            skip, x, post = self._route(streams, layer.routes[0])
            delta, kv1 = self._swa(layer, x, mask, kv1, i, block_mask=bm_i)
            z = x + delta

            if i == 2:
                c_tok, new_cort, cort_diag = self.cortex.write_blocks(
                    z, seg, good, state=cort_in_state, use_compile=self.use_compile
                )
            if i in self.cam_layers:
                r_idx = int(i == self.cam_layers[1])
                if i == self.cam_layers[0]:
                    snaps, _, cam_stats = self.cam.write_sequence(z, x_emb, tok_ids, state=None, segments=seg, seg_mask=mask)
                    self.stats = dict(cam_stats, **cort_diag)
                r_cam = self.cam.read_causal(z, x_emb, tok_ids, snaps, r_idx, seg_mask=mask)
                if i == self.cam_layers[1] and self.aux_cam_loss:
                    self._last_r_cam_l5 = r_cam[:, :n0]
                z = z + self.cortex.read(c_tok, r_idx) + r_cam

            streams = skip + post * (z - x).unsqueeze(2)
            skip, x, post = self._route(streams, layer.routes[1])
            a = self._filter(layer.canon_c, layer.fn(x), mask)
            gate, value = layer.up(a).chunk(2, -1)
            u = self._filter(layer.canon_d, F.silu(gate) * value, mask)
            streams = skip + post * layer.down(u).unsqueeze(2)

        self._next_tbptt = {"cort": new_cort}
        return F.linear(self.norm(streams[:, :n0].mean(2)), self.embed.weight)


class NicefishG2_5_a(NicefishG2_5Base):
    def __init__(self, d_ff=1056, flex=False, use_compile=True, idf_prior=None):
        super().__init__(d_ff=d_ff, flex=flex, use_compile=use_compile, idf_prior=idf_prior, aux_cam_loss=False)


class NicefishG2_5_b(NicefishG2_5Base):
    def __init__(self, d_ff=1056, flex=False, use_compile=True, idf_prior=None):
        super().__init__(d_ff=d_ff, flex=flex, use_compile=use_compile, idf_prior=idf_prior, aux_cam_loss=False)


class NicefishG2_5_c(NicefishG2_5Base):
    def __init__(self, d_ff=1056, flex=False, use_compile=True, idf_prior=None):
        super().__init__(d_ff=d_ff, flex=flex, use_compile=use_compile, idf_prior=idf_prior, aux_cam_loss=True)


def max_dff_for_arm(cls):
    for d_ff in range(1280, 768, -16):
        m = cls(d_ff=d_ff)
        n = sum(p.numel() for p in m.parameters())
        if n <= CAP:
            return d_ff, n
    raise RuntimeError(f"No valid d_ff <= {CAP} for {cls.__name__}")
