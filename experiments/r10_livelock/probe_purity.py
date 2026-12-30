#!/usr/bin/env python3
"""exp_r10/probe_purity.py — Exact Triton-parity write/read purity probe.

Cleanly separates Pre-Gold Deadlock vs. Destructive Blend Accumulation by
mirroring `_cam_write_r10_fwd_kernel` in fp32 PyTorch inside `write_cam`,
asserting parity against Triton outputs (`max_k_err < 1e-3`, `max_prio_err < 1e-3`,
`max_gate_err < 1e-5`), and logging:
  - Right at gold write (`t_gold`): `p_min(t_gold)`, `sig_evict(gold)`, `pt(gold)`,
    `phi_hit(gold)`, `phi_admit(gold)`, `w_write(gold)`, `gold_slot`,
    `cos_gold_slot_after_write`, `best_cos_gold_after_write`.
  - Before `t_gold`: `n_filler_pt95_before_gold`, `n_filler_pt99_before_gold`,
    plus full-chunk `sal_logit` percentiles (gold, distractors, pure filler).
  - After `t_gold`: `gold_slot_overwrites_after`, cumulative `n_valid_writes`,
    `n_allocs`, `n_evictions`, `n_hits`, `n_blocked`.
  - Right before query (`t_query`): `p_min_at_query`, `best_cos_gold_at_query`
    (and frac >= 0.85 / >= 0.70), `cos_gold_slot_at_query`,
    `prio_gold_slot_at_query`, `best_cos_dist_at_query` (mean over N-1),
    and `dist_present_ge085_frac`.
  - Readout (`reader_hook`) at last token on final chunk: `p_sink` and attention
    mass / top-1 argmax fraction on gold slot vs distractor slots vs filler.

NEVER opens, reads, stats, or evaluates data_8k/test.bin.
"""
import argparse
import hashlib
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
for _d in (ROOT / "exp_r10", ROOT / "scripts" / "overnight",
           ROOT / "scripts" / "cam_phase6", ROOT / "models", ROOT):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from okgate import OkGate  # noqa: E402


def die(msg, code=3):
    print(msg, flush=True)
    sys.exit(code)


if "--broken" in sys.argv:
    _gate = OkGate(["canary"], name="probe_purity")
    _gate.err("canary", RuntimeError("intentional --broken self-test (expect exit 3)"))
    _gate.verify()
    die("PROBE_PURITY_DIRTY okgate did not fire on --broken", 3)

import camrec  # noqa: E402
from cam_ops_r10 import cam_write_r10_eval  # noqa: E402
from distprobe import DistFact  # noqa: E402

DATA = ROOT / "data_8k"
LENGTH = 32768
SEED_BASE = 2411

CKPTS = [
    ("v2_arm2", "exp_2b/ckpts/g30_2b_v2_arm2.pt"),
    ("step1000", "exp_r10/ckpts/r10_s1bcont_armA_step1000.pt"),
]


def md5_file(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def _reset(model):
    model.sel_logit = model.sel_elig = model.probe = None
    model._wc, model._rc = [], {}
    model._carry_h = model._carry_ok = None


def _cos_4h(K_slots, kt):
    """Exact 4-head mean cosine matching cam_ops_r10.py lines 75-81.

    K_slots: (..., M, 4, 32) or (..., 4, 32)
    kt:      (..., 4, 32)
    """
    kt_n = kt / torch.sqrt((kt * kt).sum(dim=-1, keepdim=True) + 1e-8)
    K_n = K_slots / torch.sqrt((K_slots * K_slots).sum(dim=-1, keepdim=True) + 1e-8)
    if K_slots.ndim == kt.ndim + 1:
        return 0.25 * (K_n * kt_n.unsqueeze(-3)).sum(dim=(-2, -1))
    return 0.25 * (K_n * kt_n).sum(dim=(-2, -1))


def _pct(arr):
    if not arr:
        return dict(n=0, p50=None, p95=None, p99=None, max=None)
    a = np.asarray(arr, dtype=np.float64)
    return dict(
        n=int(a.size),
        p50=round(float(np.percentile(a, 50)), 3),
        p95=round(float(np.percentile(a, 95)), 3),
        p99=round(float(np.percentile(a, 99)), 3),
        max=round(float(a.max()), 3),
    )


def _mean_opt(vals):
    clean = [float(v) for v in vals if v is not None]
    return round(sum(clean) / len(clean), 4) if clean else None


def locate_fact_positions(ids, gold, present, needle):
    """Find token positions of gold and all distractor place tokens in `ids`."""
    assert ids[needle] == gold, f"needle mismatch: ids[{needle}]={ids[needle]} != {gold}"
    dist_pos = []
    for tok_id in present:
        if tok_id == gold:
            continue
        hits = [i for i, t in enumerate(ids) if t == tok_id]
        if not hits:
            raise ValueError(f"distractor token {tok_id} not found in row")
        # Prefer occurrence preceded by "the" pattern (or last occurrence if multiple).
        dist_pos.append(hits[-1])
    return int(needle), dist_pos


def build_filler_mask(length, gold_pos, dist_pos):
    """True on pure filler tokens outside prefix, needles, and query."""
    mask = np.ones(length, dtype=bool)
    mask[:32] = False
    mask[max(0, length - 32):] = False
    for p in [gold_pos] + list(dist_pos):
        lo = max(0, p - 12)
        hi = min(length, p + 3)
        mask[lo:hi] = False
    return mask


class BatchTracker:
    def __init__(self, B, M, length, gold_pos, dist_pos_list, filler_masks, dev):
        self.B = B
        self.M = M
        self.length = length
        self.dev = dev
        self.gold_pos = [int(p) for p in gold_pos]
        self.dist_pos = [[int(p) for p in dp] for dp in dist_pos_list]
        self.filler_masks = filler_masks  # list of bool np arrays length L
        self.n_dist = len(dist_pos_list[0])
        self.chunk_start = 0

        # Cumulative write stats
        self.n_valid_writes = np.zeros(B, dtype=np.int64)
        self.n_allocs = np.zeros(B, dtype=np.int64)
        self.n_evictions = np.zeros(B, dtype=np.int64)
        self.n_hits = np.zeros(B, dtype=np.int64)
        self.n_blocked = np.zeros(B, dtype=np.int64)
        self.n_filler_pt95_before_gold = np.zeros(B, dtype=np.int64)
        self.n_filler_pt99_before_gold = np.zeros(B, dtype=np.int64)
        self.gold_slot_overwrites_after = np.zeros(B, dtype=np.int64)

        # Gold write telemetry
        self.gold_in_top4 = [False] * B
        self.gold_written_w01 = [False] * B
        self.gold_needle_any_in_top4 = [False] * B
        self.gold_needle_offsets = [[] for _ in range(B)]
        self.p_min_at_gold = [None] * B
        self.p_min_at_gold_block = [None] * B
        self.sig_evict_gold = [None] * B
        self.pt_gold = [None] * B
        self.phi_hit_gold = [None] * B
        self.phi_admit_gold = [None] * B
        self.w_write_gold = [None] * B
        self.gold_slot = [-1] * B
        self.k_gold_at_write = [None] * B
        self.cos_gold_slot_after_write = [None] * B
        self.best_cos_gold_after_write = [None] * B

        # Distractor write telemetry
        self.dist_pos_to_idx = [
            {p: k for k, p in enumerate(self.dist_pos[b])} for b in range(B)
        ]
        self.dist_in_top4 = [[False] * self.n_dist for _ in range(B)]
        self.dist_slot = [[-1] * self.n_dist for _ in range(B)]
        self.k_dist_at_write = [[None] * self.n_dist for _ in range(B)]

        # Salience logits (all eligible positions across chunks)
        self.sal_gold = []
        self.sal_dist = []
        self.sal_filler = []

        # Final bank state captured on last chunk
        self.K_final = None
        self.used_final = None
        self.prio_final = None
        self.cap_mask = None

        # Parity error tracking
        self.max_gate_err = 0.0
        self.max_k_err = 0.0
        self.max_prio_err = 0.0

        # Readout stats per layer j: list over (b)
        self.read_stats = {}  # j -> list of dicts

    def record_chunk_sal(self, logit_cpu, chunk_start, real_len):
        """Record full-chunk sal_logit for gold, distractors, and pure filler."""
        end = min(chunk_start + real_len, self.length)
        if end <= chunk_start:
            return
        n_use = end - chunk_start
        for b in range(self.B):
            row_lg = logit_cpu[b, :n_use]
            gp = self.gold_pos[b]
            if chunk_start <= gp < end:
                self.sal_gold.append(float(row_lg[gp - chunk_start]))
            for dp in self.dist_pos[b]:
                if chunk_start <= dp < end:
                    self.sal_dist.append(float(row_lg[dp - chunk_start]))
            fm = self.filler_masks[b][chunk_start:end]
            if fm.any():
                # Subsample up to 64 filler tokens per chunk per row for compact percentiles
                vals = row_lg[fm]
                if vals.size > 64:
                    step = max(1, vals.size // 64)
                    vals = vals[::step][:64]
                self.sal_filler.extend(vals.tolist())


@torch.no_grad()
def eval_cell(model, df, N, d, pd, count, batch, seed_base=SEED_BASE):
    rows = df.rows(LENGTH, count, N, d, seed_base + N * 19 + d)
    orig_write_cam = model.write_cam
    orig_triton_write = camrec.triton_cam_write_g30

    stash = {}
    tracker_holder = {"tr": None, "last_chunk": False, "real_t": 0, "pd": pd}

    def wrapped_triton_write(keys, vals, gates, valid, keep, K_init, V_init,
                             used_init, prio_init, m_cap, theta_hit):
        res = cam_write_r10_eval(
            keys, vals, gates, valid, keep, K_init, V_init,
            used_init, prio_init, m_cap, theta_hit, prio_decay=tracker_holder["pd"]
        )
        stash["args"] = (
            keys.detach(), vals.detach(), gates.detach(),
            valid.detach(), keep.detach(),
            K_init.detach(), V_init.detach(), used_init.detach(), prio_init.detach(),
            m_cap.detach(), float(theta_hit),
        )
        stash["res"] = tuple(x.detach() for x in res)
        return res

    def wrapped_write_cam(self, z, segment, good, state, context):
        out = orig_write_cam(z, segment, good, state, context)
        tr = tracker_holder["tr"]
        if tr is None:
            return out

        wc = self._wc[-1]
        logit = wc["logit"].detach().float()
        elig = wc["elig"].detach()
        n = z.size(1)
        w = self.wb
        real_t = tracker_holder["real_t"]
        chunk_start = tr.chunk_start

        # Reconstruct exact top-4 indices (camrec.py lines 435-439)
        gate = logit.sigmoid()
        score = gate.reshape_as(elig).masked_fill(~elig, -torch.inf)
        top = score.argsort(descending=True, stable=True)[..., :4].sort().values
        idx = (top + w * torch.arange(n // w, device=z.device)[None, :, None]).flatten(1)

        (keys_w, vals_w, gates_w, valid, wkeep,
         K_init, V_init, used_init, prio_init, m_cap, theta_hit) = stash["args"]
        (_Ks, _Vs, _us, K_fin, V_fin, used_fin, prio_fin) = stash["res"]

        gate_err = float((gate.gather(1, idx) - gates_w).abs().max().item())
        if gate_err > tr.max_gate_err:
            tr.max_gate_err = gate_err
        if gate_err >= 1e-5:
            raise AssertionError(f"gate parity failed: max_err={gate_err}")

        # Full-chunk salience telemetry
        tr.record_chunk_sal(logit.cpu().numpy(), chunk_start, real_t)

        # Mirror _cam_write_r10_fwd_kernel (cam_ops_r10.py lines 65-111)
        B, S_W, _ = keys_w.shape
        N_BLKS = S_W // 4
        M = K_init.size(1)
        dev = keys_w.device

        K = K_init.float().view(B, M, 4, 32).clone()
        V = V_init.float().view(B, M, 4, 64).clone()
        used = used_init.float().clone()
        prio = prio_init.float().clone()
        keys_f = keys_w.float().view(B, S_W, 4, 32)
        vals_f = vals_w.float().view(B, S_W, 4, 64)
        gates_f = gates_w.float()
        valid_f = valid.float()
        keep_b = wkeep != 0

        m_cap_int = int(m_cap.item())
        slots = torch.arange(M, device=dev)
        cap_mask = slots < m_cap_int
        cap_mask_b = cap_mask[None, :]
        idx_cpu = idx.cpu().numpy()
        valid_cpu = (valid > 0).cpu().numpy()
        gates_cpu = gates_f.cpu().numpy()
        pd_f = float(tracker_holder["pd"])

        for blk in range(N_BLKS):
            rst = ~keep_b[:, blk]
            if rst.any():
                used[rst] = 0.0
                prio[rst] = 0.0
                K[rst] = 0.0
                V[rst] = 0.0
            prio = prio * pd_f
            for j in range(4):
                ii = blk * 4 + j
                live = valid_f[:, ii]
                pt = gates_f[:, ii]
                kt = keys_f[:, ii]
                vt = vals_f[:, ii]

                occ_cap = (used >= 0.5) & cap_mask_b
                has_occ = (occ_cap.sum(dim=1) > 0).float()

                sim = _cos_4h(K, kt)  # (B, M)
                sim_occ = torch.where(occ_cap, sim, torch.full_like(sim, -1e4))
                s_star = sim_occ.max(dim=1).values
                phi_hit = torch.sigmoid(16.0 * (s_star - theta_hit)) * has_occ
                e_hit = torch.exp((sim_occ - s_star[:, None]) * 50.0)
                w_hit = (e_hit / e_hit.sum(dim=1, keepdim=True)) * has_occ[:, None]

                prio_occ = torch.where(cap_mask_b, prio, torch.full_like(prio, 1e4))
                m_min = prio_occ.argmin(dim=1)
                p_min = prio_occ.min(dim=1).values
                sig_evict = torch.sigmoid(20.0 * (pt - p_min - 0.05))
                sig_pt = torch.where(p_min > 0.0, sig_evict, torch.ones_like(sig_evict))
                phi_admit = (1.0 - phi_hit) * sig_pt

                w_admit = (slots[None, :] == m_min[:, None]).float()
                raw_w = phi_hit[:, None] * w_hit + phi_admit[:, None] * w_admit
                w_write = torch.clamp(raw_w, max=1.0) * live[:, None]

                # Telemetry BEFORE state update (only pull scalars for live rows)
                t_glob_arr = chunk_start + idx_cpu[:, ii]
                p_min_cpu = p_min.cpu().numpy()
                sig_ev_cpu = sig_evict.cpu().numpy()
                phi_h_cpu = phi_hit.cpu().numpy()
                phi_a_cpu = phi_admit.cpu().numpy()
                m_min_cpu = m_min.cpu().numpy()
                used_min_cpu = used[torch.arange(B, device=dev), m_min].cpu().numpy()
                w_max_cpu = w_write.max(dim=1).values.cpu().numpy()
                w_argmax_cpu = w_write.argmax(dim=1).cpu().numpy()
                w_min_cpu = w_write[torch.arange(B, device=dev), m_min].cpu().numpy()

                gold_hits = []
                for b in range(B):
                    if not valid_cpu[b, ii]:
                        continue
                    tg = int(t_glob_arr[b])
                    if tg >= tr.length:
                        continue
                    tr.n_valid_writes[b] += 1
                    is_hit = phi_h_cpu[b] >= 0.5
                    if is_hit:
                        tr.n_hits[b] += 1
                    if w_max_cpu[b] <= 0.1:
                        tr.n_blocked[b] += 1
                    if used_min_cpu[b] < 0.5 and w_min_cpu[b] > 0.1:
                        tr.n_allocs[b] += 1
                    elif used_min_cpu[b] >= 0.5 and phi_a_cpu[b] >= phi_h_cpu[b] and w_min_cpu[b] > 0.1:
                        tr.n_evictions[b] += 1

                    gp = tr.gold_pos[b]
                    if tg < gp and tr.filler_masks[b][tg]:
                        if gates_cpu[b, ii] >= 0.95:
                            tr.n_filler_pt95_before_gold[b] += 1
                        if gates_cpu[b, ii] >= 0.99:
                            tr.n_filler_pt99_before_gold[b] += 1

                    if tg >= gp and tr.p_min_at_gold_block[b] is None:
                        tr.p_min_at_gold_block[b] = float(p_min_cpu[b])

                    if gp - 10 <= tg <= gp + 2:
                        tr.gold_needle_any_in_top4[b] = True
                        tr.gold_needle_offsets[b].append(tg - gp)

                    if tg == gp:
                        tr.gold_in_top4[b] = True
                        tr.p_min_at_gold[b] = float(p_min_cpu[b])
                        tr.sig_evict_gold[b] = float(sig_ev_cpu[b])
                        tr.pt_gold[b] = float(gates_cpu[b, ii])
                        tr.phi_hit_gold[b] = float(phi_h_cpu[b])
                        tr.phi_admit_gold[b] = float(phi_a_cpu[b])
                        tr.w_write_gold[b] = float(w_max_cpu[b])
                        tr.k_gold_at_write[b] = kt[b].detach().clone()
                        if w_max_cpu[b] > 0.1:
                            tr.gold_written_w01[b] = True
                            tr.gold_slot[b] = int(w_argmax_cpu[b])
                        gold_hits.append(b)
                    elif tg in tr.dist_pos_to_idx[b]:
                        dk = tr.dist_pos_to_idx[b][tg]
                        tr.dist_in_top4[b][dk] = True
                        tr.k_dist_at_write[b][dk] = kt[b].detach().clone()
                        if w_max_cpu[b] > 0.1:
                            tr.dist_slot[b][dk] = int(w_argmax_cpu[b])
                    elif tg > gp and tr.gold_slot[b] >= 0:
                        if float(w_write[b, tr.gold_slot[b]].item()) > 0.1:
                            tr.gold_slot_overwrites_after[b] += 1

                # State update (exact cam_ops_r10.py lines 103-111)
                K = (1.0 - w_write[:, :, None, None]) * K + w_write[:, :, None, None] * kt[:, None, :, :]
                V = (1.0 - w_write[:, :, None, None]) * V + w_write[:, :, None, None] * vt[:, None, :, :]
                wm = (w_write > 0.1).float()
                used = torch.clamp(used + wm, max=1.0)
                prio = torch.where(w_write > 0.1, torch.maximum(prio, w_write * pt[:, None]), prio)

                # Post-write gold cosine
                for b in gold_hits:
                    kg = tr.k_gold_at_write[b]
                    gs = tr.gold_slot[b]
                    if gs >= 0:
                        tr.cos_gold_slot_after_write[b] = float(_cos_4h(K[b, gs], kg).item())
                    occ_b = (used[b] >= 0.5) & cap_mask
                    if occ_b.any():
                        all_c = _cos_4h(K[b], kg)
                        all_c = torch.where(occ_b, all_c, torch.full_like(all_c, -1.0))
                        tr.best_cos_gold_after_write[b] = float(all_c.max().item())
                    else:
                        tr.best_cos_gold_after_write[b] = -1.0

        # Parity check against Triton final bank state
        k_err = float((K.view(B, M, 128) - K_fin.float()).abs().max().item())
        prio_err = float((prio - prio_fin.float()).abs().max().item())
        if k_err > tr.max_k_err:
            tr.max_k_err = k_err
        if prio_err > tr.max_prio_err:
            tr.max_prio_err = prio_err
        if k_err >= 1e-3 or prio_err >= 1e-3:
            raise AssertionError(
                f"Triton parity FAILED: k_err={k_err:.6g}, prio_err={prio_err:.6g}"
            )

        tr.chunk_start += real_t
        if tracker_holder["last_chunk"]:
            tr.K_final = K.detach()
            tr.used_final = used.detach()
            tr.prio_final = prio.detach()
            tr.cap_mask = cap_mask.detach()
        stash.clear()
        return out

    def reader_hook(j, idx_r, p_r, vis_r):
        tr = tracker_holder["tr"]
        if tr is None or not tracker_holder["last_chunk"]:
            return
        j = int(j)
        w = model.wb
        real_t = tracker_holder["real_t"]
        t_last = real_t - 1
        nb_idx = t_last // w
        s_idx = t_last % w
        B = tr.B
        if idx_r.ndim == 5:
            # (B, NB, H, S, 4)
            idx_v, p_v = idx_r, p_r
        elif idx_r.ndim == 3:
            # (B*NB*H, S, 4)
            H = 4
            NB = idx_r.size(0) // (B * H)
            idx_v = idx_r.view(B, NB, H, idx_r.size(1), 4)
            p_v = p_r.view(B, NB, H, p_r.size(1), 4)
        else:
            raise ValueError(f"unexpected reader_hook idx shape: {tuple(idx_r.shape)}")

        idx_sl = idx_v[:, nb_idx, :, s_idx, :].detach().cpu().numpy()  # (B, H, 4)
        p_sl = p_v[:, nb_idx, :, s_idx, :].detach().float().cpu().numpy()  # (B, H, 4)
        rows_j = tr.read_stats.setdefault(j, [])
        for b in range(B):
            gs = tr.gold_slot[b]
            dset = {s for s in tr.dist_slot[b] if s >= 0}
            H = idx_sl.shape[1]
            m_gold = m_dist = m_fill = m_sink = 0.0
            t1_gold = t1_dist = t1_fill = t1_sink = 0
            for h in range(H):
                pr = p_sl[b, h]
                ix = idx_sl[b, h]
                ps = float(max(0.0, 1.0 - pr.sum()))
                m_sink += ps
                mg = md = mf = 0.0
                for k_r in range(4):
                    slot_id = int(ix[k_r])
                    wt = float(pr[k_r])
                    if gs >= 0 and slot_id == gs:
                        mg += wt
                    elif slot_id in dset:
                        md += wt
                    else:
                        mf += wt
                m_gold += mg
                m_dist += md
                m_fill += mf
                top_r = int(np.argmax(pr))
                if ps >= float(pr[top_r]):
                    t1_sink += 1
                else:
                    top_slot = int(ix[top_r])
                    if gs >= 0 and top_slot == gs:
                        t1_gold += 1
                    elif top_slot in dset:
                        t1_dist += 1
                    else:
                        t1_fill += 1
            rows_j.append(dict(
                p_sink=m_sink / H,
                m_gold=m_gold / H,
                m_dist=m_dist / H,
                m_fill=m_fill / H,
                t1_gold=t1_gold / H,
                t1_dist=t1_dist / H,
                t1_fill=t1_fill / H,
                t1_sink=t1_sink / H,
            ))

    # Install hooks cleanly and restore in finally
    camrec.triton_cam_write_g30 = wrapped_triton_write
    model.write_cam = types.MethodType(wrapped_write_cam, model)
    model.reader_hook = reader_hook

    # Accumulators across all rows in this cell
    hits = wrong = absent = 0
    max_gate_err = max_k_err = max_prio_err = 0.0
    all_rows = []
    sal_gold_all, sal_dist_all, sal_filler_all = [], [], []
    read_acc = {}  # j -> list of dicts

    try:
        for st in range(0, len(rows), batch):
            chunk = rows[st:st + batch]
            B = len(chunk)
            gold_pos_list, dist_pos_list, filler_masks = [], [], []
            for ids, gold, _places, present, needle in chunk:
                gp, dp = locate_fact_positions(ids, gold, present, needle)
                gold_pos_list.append(gp)
                dist_pos_list.append(dp)
                filler_masks.append(build_filler_mask(len(ids), gp, dp))

            tr = BatchTracker(B, model.capacity, LENGTH, gold_pos_list, dist_pos_list,
                              filler_masks, torch.device("cuda"))
            tracker_holder["tr"] = tr
            x = torch.as_tensor([r[0] for r in chunk], dtype=torch.long, device="cuda")

            t = x.size(1)
            _reset(model)
            state = None
            logits = None
            for s in range(0, t, model.CHUNK):
                xc = x[:, s:s + model.CHUNK].contiguous()
                last = s + model.CHUNK >= t
                tracker_holder["last_chunk"] = last
                tracker_holder["real_t"] = xc.size(1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out, state = model._tail(xc, 1 if last else 0, state)
                if last:
                    logits = out

            out_lg = logits[:, -1].float()
            max_gate_err = max(max_gate_err, tr.max_gate_err)
            max_k_err = max(max_k_err, tr.max_k_err)
            max_prio_err = max(max_prio_err, tr.max_prio_err)
            sal_gold_all.extend(tr.sal_gold)
            sal_dist_all.extend(tr.sal_dist)
            sal_filler_all.extend(tr.sal_filler)
            for j, lst in tr.read_stats.items():
                read_acc.setdefault(j, []).extend(lst)

            # Query-time bank purity per row
            K_f, used_f, prio_f, cap_m = tr.K_final, tr.used_final, tr.prio_final, tr.cap_mask
            for b, (_ids, gold, places, present, _needle) in enumerate(chunk):
                pl = out_lg[b][places]
                pick = int(places[int(pl.argmax())])
                if pick == gold:
                    outcome = "hit"
                    hits += 1
                elif pick in present:
                    outcome = "wrong"
                    wrong += 1
                else:
                    outcome = "absent"
                    absent += 1

                p_min_q = float(prio_f[b][cap_m].min().item())
                occ_b = (used_f[b] >= 0.5) & cap_m
                occ_cnt = int(occ_b.sum().item())

                best_cos_g_q = cos_gs_q = prio_gs_q = None
                if tr.k_gold_at_write[b] is not None:
                    kg = tr.k_gold_at_write[b]
                    if occ_b.any():
                        all_c = _cos_4h(K_f[b], kg)
                        all_c = torch.where(occ_b, all_c, torch.full_like(all_c, -1.0))
                        best_cos_g_q = float(all_c.max().item())
                    else:
                        best_cos_g_q = -1.0
                    gs = tr.gold_slot[b]
                    if gs >= 0:
                        cos_gs_q = float(_cos_4h(K_f[b, gs], kg).item())
                        prio_gs_q = float(prio_f[b, gs].item())

                dist_cos_q = []
                for dk in range(tr.n_dist):
                    kd = tr.k_dist_at_write[b][dk]
                    if kd is not None and occ_b.any():
                        all_c = _cos_4h(K_f[b], kd)
                        all_c = torch.where(occ_b, all_c, torch.full_like(all_c, -1.0))
                        dist_cos_q.append(float(all_c.max().item()))
                dist_best_mean = float(np.mean(dist_cos_q)) if dist_cos_q else None
                dist_ge085 = (float(np.mean([c >= 0.85 for c in dist_cos_q]))
                              if dist_cos_q else None)

                all_rows.append(dict(
                    outcome=outcome,
                    gold_pos=tr.gold_pos[b],
                    gold_in_top4=tr.gold_in_top4[b],
                    gold_written_w01=tr.gold_written_w01[b],
                    gold_needle_any_in_top4=tr.gold_needle_any_in_top4[b],
                    p_min_at_gold=tr.p_min_at_gold[b],
                    p_min_at_gold_block=tr.p_min_at_gold_block[b],
                    sig_evict_gold=tr.sig_evict_gold[b],
                    pt_gold=tr.pt_gold[b],
                    phi_hit_gold=tr.phi_hit_gold[b],
                    phi_admit_gold=tr.phi_admit_gold[b],
                    w_write_gold=tr.w_write_gold[b],
                    cos_gold_slot_after_write=tr.cos_gold_slot_after_write[b],
                    best_cos_gold_after_write=tr.best_cos_gold_after_write[b],
                    gold_slot_overwrites_after=int(tr.gold_slot_overwrites_after[b]),
                    p_min_at_query=p_min_q,
                    occ_at_query=occ_cnt,
                    best_cos_gold_at_query=best_cos_g_q,
                    cos_gold_slot_at_query=cos_gs_q,
                    prio_gold_slot_at_query=prio_gs_q,
                    dist_best_cos_mean_q=dist_best_mean,
                    dist_present_ge085_q=dist_ge085,
                    dist_in_top4_frac=float(np.mean(tr.dist_in_top4[b])),
                    n_valid_writes=int(tr.n_valid_writes[b]),
                    n_allocs=int(tr.n_allocs[b]),
                    n_evictions=int(tr.n_evictions[b]),
                    n_hits=int(tr.n_hits[b]),
                    n_blocked=int(tr.n_blocked[b]),
                    n_filler_pt95_before_gold=int(tr.n_filler_pt95_before_gold[b]),
                    n_filler_pt99_before_gold=int(tr.n_filler_pt99_before_gold[b]),
                ))
            _reset(model)
    finally:
        tracker_holder["tr"] = None
        model.reader_hook = None
        model.write_cam = orig_write_cam
        camrec.triton_cam_write_g30 = orig_triton_write

    n = len(rows)
    bcg_w = [r["best_cos_gold_after_write"] for r in all_rows if r["best_cos_gold_after_write"] is not None]
    bcg_q = [r["best_cos_gold_at_query"] for r in all_rows if r["best_cos_gold_at_query"] is not None]

    read_summary = {}
    for j, lst in sorted(read_acc.items()):
        read_summary[f"j{j}"] = {
            k: round(float(np.mean([x[k] for x in lst])), 4)
            for k in ("p_sink", "m_gold", "m_dist", "m_fill", "t1_gold", "t1_dist", "t1_fill", "t1_sink")
        }

    return dict(
        n=n, hits=hits, hit=round(hits / n, 4),
        wrong=round(wrong / n, 4), absent=round(absent / n, 4),
        parity=dict(
            max_gate_err=float(f"{max_gate_err:.3e}"),
            max_k_err=float(f"{max_k_err:.3e}"),
            max_prio_err=float(f"{max_prio_err:.3e}"),
        ),
        gold_in_top4_frac=round(float(np.mean([r["gold_in_top4"] for r in all_rows])), 4),
        gold_written_w01_frac=round(float(np.mean([r["gold_written_w01"] for r in all_rows])), 4),
        gold_needle_any_in_top4_frac=round(float(np.mean([r["gold_needle_any_in_top4"] for r in all_rows])), 4),
        dist_in_top4_frac=round(float(np.mean([r["dist_in_top4_frac"] for r in all_rows])), 4),
        p_min_at_gold=_mean_opt([r["p_min_at_gold"] for r in all_rows]),
        p_min_at_gold_block=_mean_opt([r["p_min_at_gold_block"] for r in all_rows]),
        sig_evict_gold=_mean_opt([r["sig_evict_gold"] for r in all_rows]),
        pt_gold=_mean_opt([r["pt_gold"] for r in all_rows]),
        phi_hit_gold=_mean_opt([r["phi_hit_gold"] for r in all_rows]),
        phi_admit_gold=_mean_opt([r["phi_admit_gold"] for r in all_rows]),
        w_write_gold=_mean_opt([r["w_write_gold"] for r in all_rows]),
        cos_gold_slot_after_write=_mean_opt([r["cos_gold_slot_after_write"] for r in all_rows]),
        best_cos_gold_after_write=_mean_opt(bcg_w),
        frac_present_ge085_after_write=round(float(np.mean([c >= 0.85 for c in bcg_w])), 4) if bcg_w else None,
        gold_slot_overwrites_after=_mean_opt([r["gold_slot_overwrites_after"] for r in all_rows]),
        p_min_at_query=_mean_opt([r["p_min_at_query"] for r in all_rows]),
        occ_at_query=_mean_opt([r["occ_at_query"] for r in all_rows]),
        best_cos_gold_at_query=_mean_opt(bcg_q),
        frac_present_ge085_at_query=round(float(np.mean([c >= 0.85 for c in bcg_q])), 4) if bcg_q else None,
        frac_present_ge070_at_query=round(float(np.mean([c >= 0.70 for c in bcg_q])), 4) if bcg_q else None,
        cos_gold_slot_at_query=_mean_opt([r["cos_gold_slot_at_query"] for r in all_rows]),
        prio_gold_slot_at_query=_mean_opt([r["prio_gold_slot_at_query"] for r in all_rows]),
        dist_best_cos_mean_q=_mean_opt([r["dist_best_cos_mean_q"] for r in all_rows]),
        dist_present_ge085_q=_mean_opt([r["dist_present_ge085_q"] for r in all_rows]),
        n_valid_writes=_mean_opt([r["n_valid_writes"] for r in all_rows]),
        n_allocs=_mean_opt([r["n_allocs"] for r in all_rows]),
        n_evictions=_mean_opt([r["n_evictions"] for r in all_rows]),
        n_hits=_mean_opt([r["n_hits"] for r in all_rows]),
        n_blocked=_mean_opt([r["n_blocked"] for r in all_rows]),
        n_filler_pt95_before_gold=_mean_opt([r["n_filler_pt95_before_gold"] for r in all_rows]),
        n_filler_pt99_before_gold=_mean_opt([r["n_filler_pt99_before_gold"] for r in all_rows]),
        sal_gold=_pct(sal_gold_all),
        sal_dist=_pct(sal_dist_all),
        sal_filler=_pct(sal_filler_all),
        readout=read_summary,
    )


def decide_verdict(res_dict):
    """Pre-registered discriminator on v2_arm2 (N=16 d=8192, pd >= 0.9995)."""
    checks = []
    for pd in ("0.9995", "0.9999"):
        key = f"v2_arm2|N=16 d=8192|pd={pd}"
        if key not in res_dict:
            continue
        r = res_dict[key]
        p_min_g = r["p_min_at_gold"]
        sig_e = r["sig_evict_gold"]
        bcg_w = r["frac_present_ge085_after_write"]
        bcg_q = r["frac_present_ge085_at_query"]
        if p_min_g is None or bcg_w is None or bcg_q is None:
            checks.append((pd, "MISSING_DATA"))
            continue
        deadlock = (p_min_g >= 0.93) and (bcg_q <= 0.15 or (sig_e is not None and sig_e <= 0.5))
        blend = (p_min_g < 0.85) and (bcg_w >= 0.80) and (bcg_q >= 0.70)
        if deadlock:
            checks.append((pd, "PRE_GOLD_DEADLOCK"))
        elif blend:
            checks.append((pd, "DESTRUCTIVE_BLEND"))
        else:
            checks.append((pd, "MIXED"))
    if checks and all(v == "PRE_GOLD_DEADLOCK" for _, v in checks):
        overall = "PRE_GOLD_DEADLOCK"
    elif checks and all(v == "DESTRUCTIVE_BLEND" for _, v in checks):
        overall = "DESTRUCTIVE_BLEND"
    else:
        overall = "MIXED"
    return dict(overall=overall, per_pd=dict(checks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pds", default="0.999,0.9995,0.9999")
    ap.add_argument("--out", default="exp_r10/results_probe_purity.json")
    a = ap.parse_args()

    pds = [float(x) for x in a.pds.split(",")]
    cells = [(16, 8192), (16, 24576)]
    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    df = DistFact(tok)

    case_keys = [f"{tag}|N={N} d={d}|pd={pd}" for tag, _ in CKPTS for (N, d) in cells for pd in pds]
    gate = OkGate(case_keys + ["parity_all"], name="probe_purity")

    results = {}
    meta_out = {}
    global_max_gate = global_max_k = global_max_prio = 0.0

    with torch.compiler.set_stance("force_eager"):
        for tag, rel in CKPTS:
            p = ROOT / rel
            if not p.exists():
                die(f"PROBE_PURITY_DIRTY missing {rel}")
            md5 = md5_file(p)
            print(f"\n=== LOAD {tag} ({rel}) md5={md5} ===", flush=True)
            model, meta = camrec.load(str(p), "cuda")
            model.CHUNK = 512
            model.eval()
            meta_out[tag] = dict(
                ckpt=rel, md5=md5,
                wb=int(model.wb),
                key_at_name=int(meta.get("key_at_name") or 0),
                theta_hit=float(model.cam.theta_hit),
                capacity=int(model.capacity),
                sal_b=round(float(model.cam.salience_proj.bias.item()), 4),
                sal_wn=round(float(model.cam.salience_proj.weight.norm().item()), 4),
            )
            print(f"  meta={meta_out[tag]}", flush=True)

            for (N, d) in cells:
                for pd in pds:
                    key = f"{tag}|N={N} d={d}|pd={pd}"
                    t0 = time.perf_counter()
                    try:
                        r = eval_cell(model, df, N, d, pd, count=a.count, batch=a.batch)
                        results[key] = r
                        global_max_gate = max(global_max_gate, r["parity"]["max_gate_err"])
                        global_max_k = max(global_max_k, r["parity"]["max_k_err"])
                        global_max_prio = max(global_max_prio, r["parity"]["max_prio_err"])
                        sec = time.perf_counter() - t0
                        print(
                            f"  {key:<34s} hit={r['hits']:>2d}/{r['n']} ({r['hit']:.3f}) "
                            f"wrg={r['wrong']:.3f} abs={r['absent']:.3f} "
                            f"top4={r['gold_in_top4_frac']:.2f} "
                            f"p_min_g={r['p_min_at_gold']} sig_e={r['sig_evict_gold']} "
                            f"w_g={r['w_write_gold']} "
                            f"pres_w={r['frac_present_ge085_after_write']} "
                            f"pres_q={r['frac_present_ge085_at_query']} "
                            f"ovw={r['gold_slot_overwrites_after']} "
                            f"blk={r['n_blocked']:.0f} "
                            f"fil95={r['n_filler_pt95_before_gold']:.0f} "
                            f"salF_p95={r['sal_filler']['p95']} salF_p99={r['sal_filler']['p99']} "
                            f"kErr={r['parity']['max_k_err']:.1e} pErr={r['parity']['max_prio_err']:.1e} "
                            f"sec={sec:.0f}",
                            flush=True,
                        )
                        gate.ok(key, r["hit"])
                    except Exception as exc:  # noqa: BLE001
                        gate.err(key, exc)
                        print(f"  {key:<34s} ERROR {type(exc).__name__}: {exc}", flush=True)
                        _reset(model)
                        torch.cuda.empty_cache()

            del model
            torch.cuda.empty_cache()

    parity_ok = (global_max_gate < 1e-5) and (global_max_k < 1e-3) and (global_max_prio < 1e-3)
    if parity_ok:
        gate.ok("parity_all", (global_max_gate, global_max_k, global_max_prio))
    else:
        gate.err("parity_all", AssertionError(
            f"parity exceeded: gate={global_max_gate} k={global_max_k} prio={global_max_prio}"
        ))

    verdict = decide_verdict(results)
    print(f"\n=== VERDICT: {verdict['overall']} {verdict['per_pd']} ===", flush=True)
    print(f"GLOBAL_PARITY max_gate={global_max_gate:.3e} max_k={global_max_k:.3e} "
          f"max_prio={global_max_prio:.3e} ok={parity_ok}", flush=True)

    payload = dict(
        meta=meta_out,
        config=dict(length=LENGTH, count=a.count, batch=a.batch, pds=pds,
                    cells=cells, seed_base=SEED_BASE),
        global_parity=dict(
            max_gate_err=global_max_gate,
            max_k_err=global_max_k,
            max_prio_err=global_max_prio,
            ok=parity_ok,
        ),
        verdict=verdict,
        results=results,
    )
    Path(a.out).write_text(json.dumps(payload, indent=2))
    gate.verify()
    print(f"PROBE_PURITY_OK out={a.out} verdict={verdict['overall']}", flush=True)


if __name__ == "__main__":
    main()
