#!/usr/bin/env python3
"""exp_r10/gate0_probe.py — Stage 0 Gate 0 Zero-Training Diagnostic Suite.

Runs all 4 Gate 0 probes without editing any tracked files:
  1. Eviction vs theta_hit Percolation Audit (s2_arm2, 200m, 250m, g30_2b_v2_arm2)
     + 200m per-fact position recall at N=16 @ 8k vs 24k.
  2. Eval-only prio_decay = 0.9999 check on g30_2b_v2_arm2 (24k & 262k).
  3. Eval-only p_sink & read-scale drift check on camreg_2b_v2_last (Track A Val-Dev).
  4. Raw g30_2b.pt (7847) module ownership check (zero CleanCAM vs zero Q6 Cortex).

NEVER opens, reads, stats, or evaluates data_8k/test.bin.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
for _d in (ROOT / "exp_r10", ROOT / "scripts" / "overnight", ROOT / "scripts" / "cam_phase6", ROOT / "models", ROOT):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import camrec  # noqa: E402
import recall  # noqa: E402
from cam_ops_r10 import cam_read_r10_eval, cam_write_r10_eval  # noqa: E402
from distprobe import DistFact  # noqa: E402
from okgate import OkGate  # noqa: E402

DATA = ROOT / "data_8k"
BINS = [(0, 256), (256, 1024), (1024, 4096), (4096, 8192), (8192, 16384), (16384, 32768)]
WANT_RECALL = ["neutral_L1024", "neutral_L4096", "neutral_L8192", "correction_L914"]


def die(msg, code=3):
    print(msg, flush=True)
    sys.exit(code)


def md5_file(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def load_val_docs(max_docs=64):
    val = np.fromfile(DATA / "val.bin", dtype="<u2")
    eos = np.flatnonzero(val == 0)
    docs = []
    for i in range(len(eos) - 1):
        a, b = int(eos[i]), int(eos[i + 1])
        if b - a - 1 >= 8192:
            docs.append(val[a:b])
        if len(docs) >= max_docs:
            break
    return docs


def load_reccam(ckpt_path, raw_g30=False):
    if raw_g30:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m = camrec.RecCam(wb=16, vocab_ptr=False, theta_admit=0.0, anchor=0, key_at_name=0)
        m.load_state_dict(ck.get("model", ck), strict=False)
        m = m.to("cuda").eval()
        m.CHUNK = 512
        return m
    m, _ = camrec.load(str(ckpt_path), "cuda")
    m = m.eval()
    m.CHUNK = 512
    return m


def sal_stats(model):
    w = model.cam.salience_proj.weight.detach().float()
    b = model.cam.salience_proj.bias.detach().float()
    return dict(
        sal_b=round(float(b.item()), 4),
        sal_wn=round(float(w.norm().item()), 4),
        wb=int(model.wb),
        theta_hit=float(model.cam.theta_hit),
        read_scales=[round(float(x), 3) for x in model.cam.read_scales.detach().float().tolist()],
    )


def eval_pick(last, places, present, gold):
    pl = last[places]
    pick = int(places[int(pl.argmax())])
    rank = int((pl > last[gold]).sum()) + 1
    if pick == gold:
        return "hit", rank
    if pick in present:
        return "wrong", rank
    return "absent", rank


class SinkProbe:
    def __init__(self):
        self.s = 0.0
        self.c = 0

    def reset(self):
        self.s = 0.0
        self.c = 0

    def __call__(self, j, idx, p, vis):
        ps = (1.0 - p.float().sum(dim=-1)).clamp(0.0, 1.0)
        self.s += float(ps.sum())
        self.c += int(ps.numel())

    @property
    def mean(self):
        return (self.s / self.c) if self.c else None


@torch.no_grad()
def trace_eviction_audit(model, rows, prio_decay=0.999, chunk=512, track_pos=False):
    """Run compute_tail@512 while tracing exact per-write allocations, evictions, hits,
    filler slot occupancy, fact survival before query, and sal_logit / ||h_sal|| quantiles.
    """
    device = next(model.parameters()).device
    orig_write = camrec.triton_cam_write_g30
    M = model.cam.n_slots

    # Counters aggregated across rows
    agg = dict(
        n_rows=0, hits=0, wrong=0, absent=0, ranks=[],
        n_new_allocs=[], n_evictions=[], n_hits_065=[],
        n_unique_filler_slots=[], frac_present=[],
        sal_fact=[], sal_fill=[], hnorm_fact=[], hnorm_fill=[],
    )
    pos_hits = {}

    for row in rows:
        ids, gold, places, present, needle = row
        # Identify fact token positions (all planted places in ids)
        fact_pos_set = set()
        fact_pos_list = []
        for p_tok in present:
            pos = ids.index(p_tok)
            fact_pos_set.add(pos)
            fact_pos_list.append((pos, p_tok))
        fact_pos_list.sort()
        gold_pos_idx = [i for i, (_, p_tok) in enumerate(fact_pos_list) if p_tok == gold][0]

        # Per-row trace state
        row_state = dict(
            offset=0, n_new_allocs=0, n_evictions=0, n_hits_065=0,
            slot_owner=[None] * M,  # 'fact:<pos>' or 'filler'
            K_cpu=torch.zeros(M, 128), used_cpu=torch.zeros(M), prio_cpu=torch.zeros(M),
            sal_f=[], sal_fl=[], hn_f=[], hn_fl=[],
        )

        # Hook w_norm output to grab ||h_sal|| and sal_logit per chunk
        def w_norm_hook(_mod, _inp, h):
            off = row_state["offset"]
            n_cur = h.size(1)
            hn = h[0].float().norm(dim=-1).cpu()
            sl = model.cam.salience_proj(h)[0, :, 0].float().cpu()
            f_local = [p - off for p in fact_pos_set if off <= p < off + n_cur]
            if f_local:
                row_state["sal_f"].extend(sl[f_local].tolist())
                row_state["hn_f"].extend(hn[f_local].tolist())
            fl_idx = [i for i in range(0, n_cur, 16) if (off + i) not in fact_pos_set]
            if fl_idx:
                row_state["sal_fl"].extend(sl[fl_idx].tolist())
                row_state["hn_fl"].extend(hn[fl_idx].tolist())

        # Simulate exact writer accounting on CPU alongside Triton forward
        def traced_write(keys, vals, gates, valid, keep, K_init, V_init, used_init, prio_init, m_cap, theta_hit):
            # Also grab which token indices were written? Reconstruct from model._wc or gates
            # Even simpler: run Triton for exact tensors, AND mirror the M=256 write loop on CPU
            # using exact keys/gates/valid/keep!
            out = cam_write_r10_eval(keys, vals, gates, valid, keep, K_init, V_init, used_init, prio_init,
                                     m_cap, theta_hit, prio_decay=prio_decay)
            # CPU mirror for row 0
            B_, S_W, _ = keys.shape
            N_BLKS = S_W // 4
            ks = keys[0].detach().float().cpu()
            gs = gates[0].detach().float().cpu()
            vs = valid[0].detach().cpu().bool()
            kp = keep[0].detach().cpu().bool()
            K_c = row_state["K_cpu"]
            u_c = row_state["used_cpu"]
            p_c = row_state["prio_cpu"]
            owners = row_state["slot_owner"]
            off = row_state["offset"]
            w_blk = model.wb

            # Identify which blocks contain a planted fact
            for blk in range(N_BLKS):
                blk_lo = off + blk * w_blk
                blk_hi = blk_lo + w_blk
                blk_facts = [p for p in fact_pos_set if blk_lo <= p < blk_hi]
                if not kp[blk]:
                    u_c.zero_()
                    p_c.zero_()
                    K_c.zero_()
                    owners[:] = [None] * M
                p_c.mul_(prio_decay)
                for j in range(4):
                    ii = blk * 4 + j
                    if not vs[ii]:
                        continue
                    pt = float(gs[ii].item())
                    kt = ks[ii].view(4, 32)
                    kt_n = kt / (kt.norm(dim=-1, keepdim=True) + 1e-8)
                    occ = u_c >= 0.5
                    has_occ = bool(occ.any())
                    if has_occ:
                        K_h = K_c.view(M, 4, 32)
                        K_n = K_h / (K_h.norm(dim=-1, keepdim=True) + 1e-8)
                        sim = 0.25 * (K_n * kt_n[None]).sum(dim=(1, 2))
                        sim_occ = torch.where(occ, sim, torch.full_like(sim, -1e4))
                        s_star = float(sim_occ.max().item())
                        m_star = int(sim_occ.argmax().item())
                    else:
                        s_star, m_star = -1e4, 0
                    if has_occ and s_star >= 0.65:
                        row_state["n_hits_065"] += 1
                    phi_hit = (1.0 / (1.0 + np.exp(-16.0 * (s_star - float(theta_hit))))) if has_occ else 0.0
                    m_min = int(p_c.argmin().item())
                    p_min = float(p_c[m_min].item())
                    sig_pt = (1.0 / (1.0 + np.exp(-20.0 * (pt - p_min - 0.05)))) if p_min > 0.0 else 1.0
                    phi_admit = (1.0 - phi_hit) * sig_pt
                    # Check if this write actually lands (> 0.1)
                    if phi_admit > 0.1 or phi_hit > 0.1:
                        target_slot = m_star if phi_hit > phi_admit else m_min
                        if phi_admit >= phi_hit:
                            if p_min == 0.0:
                                row_state["n_new_allocs"] += 1
                            else:
                                row_state["n_evictions"] += 1
                        w_eff = min(max(phi_hit, phi_admit), 1.0)
                        K_c[target_slot] = (1.0 - w_eff) * K_c[target_slot] + w_eff * ks[ii]
                        u_c[target_slot] = 1.0
                        p_c[target_slot] = max(float(p_c[target_slot].item()), w_eff * pt)
                        # Attribute ownership: if block has fact(s) and this write has high gate (>= max fact gate - 0.05), tag fact
                        is_fact_write = False
                        if blk_facts:
                            # Use actual fact gate in this chunk to check
                            is_fact_write = (pt >= 0.5) or (j == 0 and len(blk_facts) > 0 and pt > 0.25)
                        if is_fact_write:
                            owners[target_slot] = f"fact:{blk_facts[0]}"
                        else:
                            owners[target_slot] = "filler"
            row_state["offset"] += N_BLKS * w_blk
            return out

        camrec.triton_cam_write_g30 = traced_write
        hook_handle = model.cam.w_norm.register_forward_hook(w_norm_hook)
        try:
            x = torch.as_tensor([ids], dtype=torch.long, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, state = model.compute_tail(x, rows=1)
            last = lg[0, -1].float()
            outcome, rank = eval_pick(last, places, present, gold)
        finally:
            camrec.triton_cam_write_g30 = orig_write
            hook_handle.remove()
            model.sel_logit = model.sel_elig = model.probe = None
            model._wc, model._rc = [], {}
            model._carry_h = model._carry_ok = None

        agg["n_rows"] += 1
        agg[outcome if outcome != "hit" else "hits"] += 1
        agg["ranks"].append(rank)
        agg["n_new_allocs"].append(row_state["n_new_allocs"])
        agg["n_evictions"].append(row_state["n_evictions"])
        agg["n_hits_065"].append(row_state["n_hits_065"])
        n_fill = sum(1 for o in row_state["slot_owner"] if o == "filler")
        n_fact_slots = len({o for o in row_state["slot_owner"] if o and o.startswith("fact:")})
        agg["n_unique_filler_slots"].append(n_fill)
        agg["frac_present"].append(n_fact_slots / max(1, len(present)))
        agg["sal_fact"].extend(row_state["sal_f"])
        agg["sal_fill"].extend(row_state["sal_fl"])
        agg["hnorm_fact"].extend(row_state["hn_f"])
        agg["hnorm_fill"].extend(row_state["hn_fl"])
        if track_pos:
            rec_p = pos_hits.setdefault(gold_pos_idx, {"hits": 0, "n": 0, "dist_sum": 0})
            rec_p["n"] += 1
            rec_p["hits"] += int(outcome == "hit")
            rec_p["dist_sum"] += len(ids) - fact_pos_list[gold_pos_idx][0]

    def q3(arr):
        if not arr:
            return None
        a = np.asarray(arr, dtype=np.float64)
        return [round(float(np.percentile(a, q)), 3) for q in (50, 95, 99)]

    res = dict(
        n=agg["n_rows"],
        hit=round(agg["hits"] / max(1, agg["n_rows"]), 4),
        hits=agg["hits"],
        wrong=round(agg["wrong"] / max(1, agg["n_rows"]), 4),
        absent=round(agg["absent"] / max(1, agg["n_rows"]), 4),
        mean_rank=round(float(np.mean(agg["ranks"])), 2),
        n_new_allocs=round(float(np.mean(agg["n_new_allocs"])), 1),
        n_evictions=round(float(np.mean(agg["n_evictions"])), 1),
        n_hits_065=round(float(np.mean(agg["n_hits_065"])), 1),
        n_unique_filler_slots=round(float(np.mean(agg["n_unique_filler_slots"])), 1),
        frac_present=round(float(np.mean(agg["frac_present"])), 4),
        sal_fact_p50_95_99=q3(agg["sal_fact"]),
        sal_fill_p50_95_99=q3(agg["sal_fill"]),
        hnorm_fact_p50_95_99=q3(agg["hnorm_fact"]),
        hnorm_fill_p50_95_99=q3(agg["hnorm_fill"]),
    )
    if track_pos:
        res["pos_recall"] = {
            str(k): dict(hits=v["hits"], n=v["n"], rate=round(v["hits"] / max(1, v["n"]), 3),
                         mean_dist=round(v["dist_sum"] / max(1, v["n"]), 0))
            for k, v in sorted(pos_hits.items())
        }
    return res


@torch.no_grad()
def eval_dist_fast(model, rows, prio_decay=0.999, batch_size=8):
    device = next(model.parameters()).device
    orig_write = camrec.triton_cam_write_g30

    def fast_write(*args):
        return cam_write_r10_eval(*args, prio_decay=prio_decay)

    camrec.triton_cam_write_g30 = fast_write
    hits = wrong = absent = 0
    ranks = []
    try:
        for st in range(0, len(rows), batch_size):
            chunk_rows = rows[st:st + batch_size]
            x = torch.as_tensor([r[0] for r in chunk_rows], dtype=torch.long, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = model.compute_tail(x, rows=1)
            out = lg[:, -1].float()
            for j, (_ids, gold, places, present, _needle) in enumerate(chunk_rows):
                o, rk = eval_pick(out[j], places, present, gold)
                if o == "hit":
                    hits += 1
                elif o == "wrong":
                    wrong += 1
                else:
                    absent += 1
                ranks.append(rk)
            model.sel_logit = model.sel_elig = model.probe = None
            model._wc, model._rc = [], {}
            model._carry_h = model._carry_ok = None
    finally:
        camrec.triton_cam_write_g30 = orig_write
    n = len(rows)
    return dict(n=n, hits=hits, hit=round(hits / n, 4), wrong=round(wrong / n, 4),
                absent=round(absent / n, 4), mean_rank=round(float(np.mean(ranks)), 2))


@torch.no_grad()
def eval_valdev_nll(model, docs, cos_sink=0.30, read_alpha=1.0, zero_cortex=False):
    orig_read_cls = camrec._TritonCAMReadG30
    orig_read_cam = model.read_cam
    orig_cortex = model.cortex_blocks

    class _PatchedRead:
        @staticmethod
        def apply(qh, Kh, Vh, used, vis, fixed_tau=None, reader_hook=None, j=0):
            return cam_read_r10_eval(qh, Kh, Vh, used, vis, fixed_tau, reader_hook, j, cos_sink=cos_sink)

    camrec._TritonCAMReadG30 = _PatchedRead
    if read_alpha != 1.0:
        def scaled_read(z, snaps, j, context):
            out = orig_read_cam(z, snaps, j, context)
            return out * read_alpha
        model.read_cam = scaled_read
    if zero_cortex:
        def silent_cortex(z, segment, good, state):
            toks, st, rep = orig_cortex(z, segment, good, state)
            return torch.zeros_like(toks), st, rep
        model.cortex_blocks = silent_cortex

    S = np.zeros(len(BINS), dtype=np.float64)
    C = np.zeros(len(BINS), dtype=np.int64)
    psinks = []
    sink = SinkProbe()
    t0 = time.perf_counter()
    try:
        for doc in docs:
            ml = min(len(doc), 32769)
            seq = torch.from_numpy(doc[:ml].astype(np.int64)).cuda()
            n_tgt = ml - 1
            state = None
            sink.reset()
            model.reader_hook = sink
            model._wc, model._rc = [], {}
            model._carry_h = model._carry_ok = None
            for start in range(0, n_tgt, 512):
                end = min(start + 512, n_tgt)
                n = end - start
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg, state = model._tail(seq[start:end][None].contiguous(), rows=n, state=state)
                loss = F.cross_entropy(
                    lg[0, :n].float(), seq[start + 1 : end + 1], reduction="none"
                ).double().cpu().numpy()
                pos = np.arange(start, end)
                for bi, (lo, hi) in enumerate(BINS):
                    mk = (pos >= lo) & (pos < hi)
                    if mk.any():
                        S[bi] += loss[mk].sum()
                        C[bi] += int(mk.sum())
            if sink.mean is not None:
                psinks.append(sink.mean)
            model.reader_hook = None
            model._wc, model._rc = [], {}
            model._carry_h = model._carry_ok = None
    finally:
        camrec._TritonCAMReadG30 = orig_read_cls
        model.read_cam = orig_read_cam
        model.cortex_blocks = orig_cortex
        model.reader_hook = None
    return dict(
        n_docs=len(docs),
        overall=round(float(S.sum() / C.sum()), 4),
        bin_4k_8k=round(float(S[3] / C[3]), 4),
        bin_16k_32k=round(float(S[5] / C[5]), 4),
        mean_p_sink=round(float(sum(psinks) / len(psinks)), 4) if psinks else None,
        sec=round(time.perf_counter() - t0, 1),
    )


@torch.no_grad()
def eval_recall_suite(model, tok, read_alpha=1.0, zero_cortex=False):
    orig_read_cam = model.read_cam
    orig_cortex = model.cortex_blocks
    if read_alpha != 1.0:
        def scaled_read(z, snaps, j, context):
            return orig_read_cam(z, snaps, j, context) * read_alpha
        model.read_cam = scaled_read
    if zero_cortex:
        def silent_cortex(z, segment, good, state):
            toks, st, rep = orig_cortex(z, segment, good, state)
            return torch.zeros_like(toks), st, rep
        model.cortex_blocks = silent_cortex

    rec = {}
    sink = SinkProbe()
    try:
        for lbl, rows in recall.conditions(tok, count=32):
            if lbl not in WANT_RECALL:
                continue
            sink.reset()
            model.reader_hook = sink
            gaps = []
            for st in range(0, len(rows), 16):
                batch = rows[st:st + 16]
                x = torch.tensor([r[0] for r in batch], dtype=torch.long, device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg, _ = model.compute_tail(x, rows=1)
                pick = torch.tensor([[r[1], r[2]] for r in batch], device="cuda")
                v = lg[:, -1].float().gather(-1, pick)
                gaps.extend((v[:, 0] - v[:, 1]).cpu().tolist())
                model.sel_logit = model.sel_elig = model.probe = None
                model._wc, model._rc = [], {}
            model.reader_hook = None
            sc = recall.scores(gaps)
            rec[lbl] = dict(margin=round(float(sc["margin"]), 4), both=int(sc["both"]),
                            pairs=int(sc["pairs"]), p_sink=round(float(sink.mean), 4))
    finally:
        model.read_cam = orig_read_cam
        model.cortex_blocks = orig_cortex
        model.reader_hook = None
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exp_r10/results_gate0.json")
    ap.add_argument("--broken", action="store_true")
    args = ap.parse_args()

    if args.broken:
        gate = OkGate(expected_cases=["p1", "p2"], cell_key=lambda k: k, name="gate0_broken")
        gate.ok("p1", {})
        gate.err("p2", RuntimeError("intentional --broken self-test"))
        gate.verify()
        if gate.n_err != 0:
            die("GATE_DIRTY gate0_broken (expected exit 3)")
        return 0

    t_start = time.perf_counter()
    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    df = DistFact(tok)
    docs64 = load_val_docs(64)
    docs16 = docs64[:16]

    gate = OkGate(expected_cases=["probe1", "probe2", "probe3", "probe4"],
                  cell_key=lambda k: k, name="gate0_probe")
    results = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "code_audit": {
                "prio_decay_line": "models/triton_cam_write_g30.py:66 prio *= 0.999 (UNCONDITIONAL per block)",
                "tau_write": "None (top-4 per block written unconditionally; w_write > 0.1 updates used/prio)",
                "theta_hit": "G30 default=0.65; RecCam overrides to THETA_HIT=1.5 (phi_hit===0)",
            },
        }
    }

    with torch.compiler.set_stance("force_eager"):
        # ===== PROBE 1: Eviction vs theta_hit Percolation Audit =====
        print("\n===== PROBE 1: Eviction vs theta_hit Percolation Audit =====", flush=True)
        p1 = {}
        ckpts_p1 = [
            ("s2_arm2_500m", "exp_r7/s2_arm2.pt"),
            ("200m_arm2", "exp_2b/ckpts_50m/g30_200m_arm2.pt"),
            ("250m_arm2", "exp_2b/ckpts_50m/g30_250m_arm2.pt"),
            ("2b_v2_arm2", "exp_2b/ckpts/g30_2b_v2_arm2.pt"),
        ]
        rows_cache = {}
        for d, N, cnt in [(8192, 4, 16), (8192, 16, 16), (24576, 4, 16), (24576, 16, 16), (262144, 16, 4)]:
            L = 32768 if d <= 24576 else d + 4096
            rows_cache[(N, d)] = df.rows(L, cnt, N, d, 2411 + N * 17 + d)

        for tag, path in ckpts_p1:
            m = load_reccam(path)
            st = sal_stats(m)
            st["md5"] = md5_file(path)
            print(f"\n[{tag}] {st}", flush=True)
            cells = {}
            for (N, d) in [(4, 8192), (16, 8192), (4, 24576), (16, 24576), (16, 262144)]:
                tpos = (tag == "200m_arm2" and N == 16 and d in (8192, 24576))
                r = trace_eviction_audit(m, rows_cache[(N, d)], prio_decay=0.999, track_pos=tpos)
                cells[f"N={N} d={d}"] = r
                print(f"  N={N:<2d} d={d:<6d} hit={r['hits']}/{r['n']} ({r['hit']:.3f}) abs={r['absent']:.3f} "
                      f"wrg={r['wrong']:.3f} alloc={r['n_new_allocs']} evict={r['n_evictions']} "
                      f"h065={r['n_hits_065']} fill_slots={r['n_unique_filler_slots']}/256 "
                      f"pres={r['frac_present']:.3f} sal_f={r['sal_fact_p50_95_99']} sal_fl={r['sal_fill_p50_95_99']}",
                      flush=True)
                if tpos:
                    print(f"    200m pos_recall: {r['pos_recall']}", flush=True)
            p1[tag] = {"stats": st, "cells": cells}
            del m
            torch.cuda.empty_cache()
        results["probe1"] = p1
        gate.ok("probe1", p1)

        # ===== PROBE 2: Eval-Only prio_decay = 0.9999 Check =====
        print("\n===== PROBE 2: Eval-Only prio_decay=0.9999 on g30_2b_v2_arm2 =====", flush=True)
        m2 = load_reccam("exp_2b/ckpts/g30_2b_v2_arm2.pt")
        p2 = {}
        p2_specs = [
            (4, 24576, 32768, 32, 8),
            (16, 24576, 32768, 32, 8),
            (1, 262144, 262144 + 1024, 16, 2),
            (16, 262144, 262144 + 4096, 16, 2),
        ]
        for N, d, L, cnt, bs in p2_specs:
            rows = df.rows(L, cnt, N, d, 2411 + N * 31 + d)
            for dec in (0.999, 0.9999):
                r = eval_dist_fast(m2, rows, prio_decay=dec, batch_size=bs)
                k = f"N={N} d={d} dec={dec}"
                p2[k] = r
                print(f"  {k:<28s} hit={r['hits']}/{r['n']} ({r['hit']:.3f}) "
                      f"wrg={r['wrong']:.3f} abs={r['absent']:.3f} rank={r['mean_rank']}", flush=True)
        del m2
        torch.cuda.empty_cache()
        results["probe2"] = p2
        gate.ok("probe2", p2)

        # ===== PROBE 3: Eval-Only p_sink & Read-Scale Drift Check (camreg_2b_v2_last) =====
        print("\n===== PROBE 3: p_sink & Read-Scale Drift on camreg_2b_v2_last =====", flush=True)
        m3 = load_reccam("exp_2b/ckpts/camreg_2b_v2_last.pt")
        p3 = {"sink_sweep_16doc": {}, "alpha_sweep_16doc": {}, "full_64doc": {}}
        for cs in (0.30, 0.15, 0.05, -0.05):
            r = eval_valdev_nll(m3, docs16, cos_sink=cs, read_alpha=1.0)
            p3["sink_sweep_16doc"][str(cs)] = r
            print(f"  16doc cos_sink={cs:+.2f} ov={r['overall']:.4f} 16k={r['bin_16k_32k']:.4f} p_sink={r['mean_p_sink']:.4f}", flush=True)
        # Pick cos_sink closest to p_sink ~ 0.07
        best_cs = min(p3["sink_sweep_16doc"].keys(),
                      key=lambda k: abs((p3["sink_sweep_16doc"][k]["mean_p_sink"] or 1.0) - 0.07))
        for a in (0.0, 0.25, 0.5, 1.0):
            r = eval_valdev_nll(m3, docs16, cos_sink=0.30, read_alpha=a)
            p3["alpha_sweep_16doc"][str(a)] = r
            print(f"  16doc alpha={a:.2f} ov={r['overall']:.4f} 16k={r['bin_16k_32k']:.4f} p_sink={r['mean_p_sink']:.4f}", flush=True)
        # Full 64-doc verification on alpha=0.0 and best_cs
        for lbl, cs, a in [("alpha=0.0", 0.30, 0.0), (f"cos_sink={best_cs}", float(best_cs), 1.0)]:
            r = eval_valdev_nll(m3, docs64, cos_sink=cs, read_alpha=a)
            p3["full_64doc"][lbl] = r
            print(f"  64doc {lbl:<15s} ov={r['overall']:.4f} 4k-8k={r['bin_4k_8k']:.4f} 16k={r['bin_16k_32k']:.4f} p_sink={r['mean_p_sink']:.4f}", flush=True)
        del m3
        torch.cuda.empty_cache()
        results["probe3"] = p3
        gate.ok("probe3", p3)

        # ===== PROBE 4: Raw g30_2b.pt (7847) Module Ownership Check =====
        print("\n===== PROBE 4: Raw g30_2b.pt Module Ownership (Zero CAM vs Zero Q6) =====", flush=True)
        m4 = load_reccam("exp_2b/ckpts/g30_2b.pt", raw_g30=True)
        p4 = {}
        for lbl, alpha, zc in [("baseline", 1.0, False), ("zero_cam", 0.0, False), ("zero_q6", 1.0, True)]:
            nll = eval_valdev_nll(m4, docs64, cos_sink=0.30, read_alpha=alpha, zero_cortex=zc)
            rec = eval_recall_suite(m4, tok, read_alpha=alpha, zero_cortex=zc)
            p4[lbl] = {"nll": nll, "recall": rec}
            c914 = rec["correction_L914"]
            print(f"  raw_g30_2b {lbl:<10s} ov={nll['overall']:.4f} 4k-8k={nll['bin_4k_8k']:.4f} "
                  f"16k={nll['bin_16k_32k']:.4f} | c914={c914['both']}/32({c914['margin']:+.3f}) "
                  f"L1k={rec['neutral_L1024']['both']}/32({rec['neutral_L1024']['margin']:+.3f})", flush=True)
        del m4
        torch.cuda.empty_cache()
        results["probe4"] = p4
        gate.ok("probe4", p4)

    gate.verify()
    if gate.n_err != 0:
        die(f"GATE_DIRTY gate0_probe n_err={gate.n_err}")
    results["total_sec"] = round(time.perf_counter() - t_start, 1)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nGATE0_PROBE_OK out={out_p} total_sec={results['total_sec']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
