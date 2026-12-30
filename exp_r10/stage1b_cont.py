#!/usr/bin/env python3
"""exp_r10/stage1b_cont.py — Stage 1B continuation (Arm A `3 Sem + 1 Ep`), steps 201..1000.

Forked from `stage1b_gate1.py` after Gate 1 came in at `overall 3.0218 (d=+0.0252)`
against a `<= +0.010` bar. Three measured causes and their fixes:

1. `w_nat = 1.0` was ~0.4% of the CE gradient (`kl_nat` 0.005-0.020 nats/token, which
   is almost exactly the measured drift). Now the KL-anchor pass is run as its own
   backward and reweighted so `||g_kl_nat|| = --w-nat-target * ||g_ret||`. The anchor
   can no longer be out-voted by a step count; it is scale-free.
2. Single-row `kl_abs` (sometimes 1 of 4 rows, or 0) is what spiked 0.88 -> 3.38 at
   `lr=1e-4`. Batches now always contain at least one present and one absent row.
3. `lr` peaks are scaled by `--lr-scale` (default 0.5) and an in-run NLL tripwire
   (`--guard-every`/`--guard-docs`/`--guard-max`) aborts and saves `*_GUARDFAIL.pt`
   instead of quietly drifting for another 400 steps.

Also: Arm-2 rows are drawn with more high-`N` mass (`[1,3,3,5]`, still mixed in
`{1,4,8,16}`, never fixed-`N=16`-pure-synthetic) and the hinge ramps over
`--arm2-warmup` steps.

NEVER opens, reads, stats, or evaluates data_8k/test.bin.
NEVER uses val.bin for training distractors (val.bin is strictly eval-only).
"""
import argparse
import hashlib
import json
import math
import random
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
from cam_write_r10_bwd import triton_cam_write_g30 as triton_cam_write_r10  # noqa: E402
from distprobe import DistFact  # noqa: E402
from okgate import OkGate  # noqa: E402

DATA = ROOT / "data_8k"
TRAIN_BIN = ROOT / "exp_2b" / "train_2b.bin"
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


def sample_train_span(mm, length, rng):
    """Sample a contiguous natural-text token span from train_2b.bin (no EOS resets inside if possible)."""
    hi = len(mm) - length - 1
    idx = rng.randint(0, hi)
    arr = np.asarray(mm[idx:idx + length], dtype=np.int64).copy()
    arr[arr == 0] = 1  # avoid hard mid-span document reset during KL anchor
    arr[0] = 0         # clean BOS
    return arr


def build_mixed_nat_batch(df, mm, rng, B, N, L, absent_prob=0.25):
    """Build mixed N in {1,4,8,16} retrieval sequences using natural-text distractor prose
    from train_2b.bin, with ~25% explicit absent queries (queried name not planted).
    Returns: (x [B, L], gold [B], is_absent [B], fact_pos_lists)
    """
    rows_x, golds, absents, fpos_all = [], [], [], []
    # Use DistFact names & places for clean unambiguous gold/foil tokens
    flags = [rng.random() < absent_prob for _ in range(B)]
    # Keep both classes in every batch: a single-row KL or a single-row CE makes the
    # absent-anchor signal pure noise (observed kl_abs 0.88 -> 3.38 spike at lr=1e-4).
    if all(flags):
        flags[rng.randrange(B)] = False
    if not any(flags):
        flags[rng.randrange(B)] = True
    for k in range(B):
        is_abs = flags[k]
        n_plant = max(0, N - 1) if is_abs else N
        # Sample distinct names (n_plant + 1 if absent) and places
        names = rng.sample(df.names, N + (1 if is_abs else 0))
        places = rng.sample(df.places, max(1, n_plant))
        q_name = names[-1] if is_abs else names[rng.randrange(n_plant)]
        q_place = df.enc(" " + places[names.index(q_name)])[0] if not is_abs else 0
        # Build natural-text distractor canvas from train_2b.bin
        base = sample_train_span(mm, L, rng).tolist()
        # Plant facts scattered in [160, L - 320] avoiding overlap
        needles = []
        for idx_f in range(n_plant):
            nm = names[idx_f]
            pl = places[idx_f]
            if idx_f == 0:
                s = f" The duty roster puts {nm} at the {pl}."
            else:
                s = f" A later note puts {nm} at the {pl}."
            needles.append((df.enc(s), df.enc(" " + pl)[0]))
        rng.shuffle(needles)
        # Evenly spread with jitter inside [160, L - 320], strictly keeping len(base) == L
        span = max(32, (L - 480) // max(1, n_plant))
        fpos = []
        for idx_f, (ntoks, p_tok) in enumerate(needles):
            lo = 160 + idx_f * span
            hi = min(L - 320 - len(ntoks), lo + max(0, span - len(ntoks) - 4))
            pos = max(160, min(rng.randint(min(lo, hi), max(lo, hi)) if lo <= hi else hi, L - 160 - len(ntoks)))
            base[pos:pos + len(ntoks)] = ntoks
            p_off = next((k for k in range(len(ntoks) - 1, -1, -1) if ntoks[k] == p_tok), len(ntoks) - 1)
            fpos.append(pos + p_off)
        # Query at the very end
        qtoks = df.enc(f" Where is {q_name} now? The current post is at")
        base[L - len(qtoks):L] = qtoks
        assert len(base) == L, f"bad row len {len(base)} != {L}"
        rows_x.append(base)
        golds.append(q_place)
        absents.append(is_abs)
        fpos_all.append(fpos)
    return (
        torch.as_tensor(rows_x, dtype=torch.long, device="cuda"),
        torch.as_tensor(golds, dtype=torch.long, device="cuda"),
        torch.as_tensor(absents, dtype=torch.bool, device="cuda"),
        fpos_all,
    )


def compute_hinge_cos_from_keys(keys, fpos_all, margin=0.30):
    """Exact fp32 pairwise fact-fact cosine hinge on L2-normalized k_write [B, T, 4, 32]."""
    losses, coss = [], []
    for b, fpos in enumerate(fpos_all):
        if len(fpos) < 2:
            continue
        fidx = torch.tensor(fpos, dtype=torch.long, device=keys.device)
        kf = keys[b, fidx].float()  # [K, 4, 32]
        kn = kf / kf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        gram = torch.einsum("ihd,jhd->hij", kn, kn)
        iu = torch.triu_indices(len(fpos), len(fpos), 1, device=keys.device)
        pair = gram[:, iu[0], iu[1]]
        losses.append(F.relu(pair - margin).mean())
        coss.append(float(pair.mean().detach().item()))
    if not losses:
        return keys.sum() * 0.0, 0.0
    return torch.stack(losses).mean(), float(np.mean(coss))


def apply_head_mask_hooks(model, ep_head=3):
    """Arm A (3 Sem + 1 Ep): mask gradients on heads != ep_head to exactly 0.0."""
    handles = []
    dk_lo, dk_hi = ep_head * 32, (ep_head + 1) * 32
    dv_lo, dv_hi = ep_head * 64, (ep_head + 1) * 64

    def make_row_mask(n_rows, lo, hi, dev):
        mk = torch.zeros((n_rows, 1), device=dev, dtype=torch.float32)
        mk[lo:hi, 0] = 1.0
        return lambda g: g * mk.to(g.dtype)

    def make_col_mask(n_cols, lo, hi, dev):
        mk = torch.zeros((1, n_cols), device=dev, dtype=torch.float32)
        mk[0, lo:hi] = 1.0
        return lambda g: g * mk.to(g.dtype)

    dev = next(model.parameters()).device
    handles.append(model.cam.k_proj.weight.register_hook(make_row_mask(128, dk_lo, dk_hi, dev)))
    handles.append(model.cam.v_proj.weight.register_hook(make_row_mask(256, dv_lo, dv_hi, dev)))
    for j in range(2):
        handles.append(model.cam.q_projs[j].weight.register_hook(make_row_mask(128, dk_lo, dk_hi, dev)))
        handles.append(model.cam.out_projs[j].weight.register_hook(make_col_mask(256, dv_lo, dv_hi, dev)))
    return handles


def configure_trainable(model, arm):
    for _, p in model.named_parameters():
        p.requires_grad_(False)
    hooks = []
    if arm == "A":
        # 3 Sem + 1 Ep: freeze w_norm/r_norms/v_norm & salience_proj; train head-3 slices + g_read + read_scales
        names = [
            "cam.k_proj.weight", "cam.v_proj.weight",
            "cam.q_projs.0.weight", "cam.q_projs.1.weight",
            "cam.out_projs.0.weight", "cam.out_projs.1.weight",
            "cam.g_read.0.weight", "cam.g_read.0.bias",
            "cam.g_read.1.weight", "cam.g_read.1.bias",
            "cam.read_scales",
        ]
    elif arm == "B":
        # R0: all 4 CleanCAM heads trainable; backbone & salience_proj frozen
        names = [n for n, _ in model.named_parameters()
                 if n.startswith("cam.") and not n.startswith("cam.salience_proj.")]
    else:
        raise ValueError(f"unknown arm: {arm}")
    name_set = set(names)
    for n, p in model.named_parameters():
        if n in name_set:
            p.requires_grad_(True)
    if arm == "A":
        hooks = apply_head_mask_hooks(model, ep_head=3)
    # Hard verify salience_proj frozen
    assert not model.cam.salience_proj.weight.requires_grad
    assert not model.cam.salience_proj.bias.requires_grad
    return names, hooks


@torch.no_grad()
def eval_gate1(model, docs64, tok, df, label):
    model.eval()
    # 1. Track A 64-doc Val-Dev NLL
    t0 = time.perf_counter()
    S = np.zeros(len(BINS), dtype=np.float64)
    C = np.zeros(len(BINS), dtype=np.int64)
    ps_s, ps_c = 0.0, 0

    def sink_hook(j, idx, p, vis):
        nonlocal ps_s, ps_c
        ps = (1.0 - p.float().sum(dim=-1)).clamp(0.0, 1.0)
        ps_s += float(ps.sum())
        ps_c += int(ps.numel())

    model.reader_hook = sink_hook
    for doc in docs64:
        ml = min(len(doc), 32769)
        seq = torch.from_numpy(doc[:ml].astype(np.int64)).cuda()
        n_tgt = ml - 1
        state = None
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
        model._wc, model._rc = [], {}
        model._carry_h = model._carry_ok = None
    model.reader_hook = None
    nll = dict(
        overall=round(float(S.sum() / C.sum()), 4),
        bin_4k_8k=round(float(S[3] / C[3]), 4),
        bin_16k_32k=round(float(S[5] / C[5]), 4),
        mean_p_sink=round(ps_s / max(1, ps_c), 4),
        sec=round(time.perf_counter() - t0, 1),
    )

    # 2. recall.py (count=32)
    rec = {}
    for lbl, rows in recall.conditions(tok, count=32):
        if lbl not in WANT_RECALL:
            continue
        ps_s, ps_c = 0.0, 0
        model.reader_hook = sink_hook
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
                        pairs=int(sc["pairs"]), p_sink=round(ps_s / max(1, ps_c), 4))

    # 3. Synthetic n=32 screen (N=16@8k, N=4@24k, N=16@24k, prio_decay=0.9999)
    syn = {}
    for N, d in [(16, 8192), (4, 24576), (16, 24576)]:
        rows = df.rows(32768, 32, N, d, 2411 + N * 19 + d)
        hits = wrong = absent = 0
        for st in range(0, len(rows), 8):
            chunk = rows[st:st + 8]
            x = torch.as_tensor([r[0] for r in chunk], dtype=torch.long, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = model.compute_tail(x, rows=1)
            out = lg[:, -1].float()
            for j, (_ids, gold, places, present, _n) in enumerate(chunk):
                pl = out[j][places]
                pick = int(places[int(pl.argmax())])
                if pick == gold:
                    hits += 1
                elif pick in present:
                    wrong += 1
                else:
                    absent += 1
            model.sel_logit = model.sel_elig = model.probe = None
            model._wc, model._rc = [], {}
        syn[f"N={N} d={d}"] = dict(n=32, hits=hits, hit=round(hits / 32, 4),
                                   wrong=round(wrong / 32, 4), absent=round(absent / 32, 4))

    d_ov = round(nll["overall"] - 2.9966, 4)
    d_16 = round(nll["bin_16k_32k"] - 2.9098, 4)
    pass_g1 = (nll["overall"] <= 3.0066) and (nll["bin_16k_32k"] <= 2.9248) and (rec["neutral_L1024"]["margin"] >= 0.40)
    print(f"\n===== GATE 1 SUMMARY [{label}] =====", flush=True)
    print(f"  NLL: ov={nll['overall']:.4f} (d={d_ov:+.4f}) 4k-8k={nll['bin_4k_8k']:.4f} "
          f"16k-32k={nll['bin_16k_32k']:.4f} (d={d_16:+.4f}) p_sink={nll['mean_p_sink']:.4f}", flush=True)
    for k, v in rec.items():
        print(f"  RECALL {k:<18s} {v['both']:>2d}/32 margin={v['margin']:+.4f} p_sink={v['p_sink']:.4f}", flush=True)
    for k, v in syn.items():
        print(f"  SYN    {k:<12s} hit={v['hits']}/32 ({v['hit']:.3f}) wrg={v['wrong']:.3f} abs={v['absent']:.3f}", flush=True)
    print(f"  GATE1_PASS={pass_g1}", flush=True)
    return dict(nll=nll, delta_overall=d_ov, delta_16k_32k=d_16, recall=rec, synthetic=syn, gate1_pass=pass_g1)


@torch.no_grad()
def quick_nll(model, docs):
    """Cheap Track-A NLL on a small doc slice, used as the in-run drift tripwire.

    The 64-doc bar costs ~400 s; 8 docs costs ~50 s, which is affordable every 100
    steps and catches a drift before it is baked into 400 more steps of weights.
    """
    was_training = model.training
    model.eval()
    s, c = 0.0, 0
    for doc in docs:
        ml = min(len(doc), 32769)
        seq = torch.from_numpy(doc[:ml].astype(np.int64)).cuda()
        n_tgt = ml - 1
        state = None
        model._wc, model._rc = [], {}
        model._carry_h = model._carry_ok = None
        for start in range(0, n_tgt, 512):
            end = min(start + 512, n_tgt)
            n = end - start
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, state = model._tail(seq[start:end][None].contiguous(), rows=n, state=state)
            s += float(F.cross_entropy(lg[0, :n].float(), seq[start + 1:end + 1],
                                       reduction="sum"))
            c += n
            model._wc, model._rc = [], {}
            model._carry_h = model._carry_ok = None
    model.train(was_training)
    return s / max(1, c)


def main():
    ap = argparse.ArgumentParser()
    # Not `required=True`: `--broken` must be able to self-test the OkGate path and
    # exit non-zero without being forced to name an arm first (that exited 2, not 3).
    ap.add_argument("--arm", choices=("A", "B"), default="A")
    ap.add_argument("--init", default="exp_r10/ckpts/r10_s1a_sel.pt")
    ap.add_argument("--ref", default="exp_2b/ckpts/g30_2b.pt")
    ap.add_argument("--start-step", type=int, default=0)
    ap.add_argument("--stop-at", type=int, default=200)
    ap.add_argument("--total-ret", type=int, default=600)
    ap.add_argument("--total-steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--w-nat", type=float, default=1.0)
    ap.add_argument("--nat-len", type=int, default=2048)
    ap.add_argument("--hinge-margin", type=float, default=0.30)
    ap.add_argument("--hinge-lambda", type=float, default=0.10)
    ap.add_argument("--wb", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1409)
    ap.add_argument("--lr-scale", type=float, default=0.5,
                    help="multiplies both ret and Arm-2 lr peaks")
    ap.add_argument("--w-nat-target", type=float, default=1.5,
                    help="balance mode: ||g_kl_nat|| = target * ||g_ret||")
    ap.add_argument("--no-w-nat-balance", action="store_true",
                    help="use fixed --w-nat instead of gradient-norm matching")
    ap.add_argument("--absent-prob", type=float, default=0.30)
    ap.add_argument("--guard-every", type=int, default=100,
                    help="0 disables the in-run NLL tripwire")
    ap.add_argument("--guard-docs", type=int, default=8)
    ap.add_argument("--guard-max", type=float, default=3.0120)
    ap.add_argument("--arm2-warmup", type=int, default=50)
    ap.add_argument("--out-ckpt", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--broken", action="store_true")
    args = ap.parse_args()

    if args.broken:
        g = OkGate(expected_cases=["gate1"], cell_key=lambda k: k, name="stage1b_broken")
        g.err("gate1", RuntimeError("intentional --broken self-test"))
        g.verify()
        die("GATE_DIRTY stage1b_broken (expected exit 3)")

    camrec.triton_cam_write_g30 = triton_cam_write_r10

    random.seed(args.seed + args.start_step)
    np.random.seed(args.seed + args.start_step)
    torch.manual_seed(args.seed + args.start_step)
    rng = random.Random(args.seed + args.start_step)

    out_ckpt = Path(args.out_ckpt or f"exp_r10/ckpts/r10_g1_arm{args.arm}_step{args.stop_at}.pt")
    out_json = Path(args.out_json or f"exp_r10/results_g1_arm{args.arm}_step{args.stop_at}.json")
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    df = DistFact(tok)
    mm = np.memmap(TRAIN_BIN, dtype="<u2", mode="r")

    # Frozen teacher (raw g30_2b.pt) for KL anchor + absent queries
    ref_ck = torch.load(args.ref, map_location="cpu", weights_only=False)
    teacher = camrec.RecCam(wb=args.wb, vocab_ptr=False, theta_admit=0.0, anchor=0, key_at_name=0)
    teacher.load_state_dict(ref_ck.get("model", ref_ck), strict=False)
    teacher = teacher.to("cuda").eval()
    teacher.CHUNK = 512
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Student
    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    model = camrec.RecCam(wb=args.wb, vocab_ptr=False, theta_admit=0.0, anchor=0, key_at_name=0)
    model.load_state_dict(ck.get("model", ck), strict=False)
    model = model.to("cuda").train()
    model.CHUNK = 512
    model.detach_sel = True

    trainable_names, hooks = configure_trainable(model, args.arm)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
    if args.start_step > 0 and "opt" in ck:
        opt.load_state_dict(ck["opt"])

    print(f"STAGE1B START arm={args.arm} init={args.init} md5={md5_file(args.init)} "
          f"steps={args.start_step+1}..{args.stop_at} (total_ret={args.total_ret}, total={args.total_steps}) "
          f"w_nat={args.w_nat} nat_len={args.nat_len} lr_scale={args.lr_scale} "
          f"balance={not args.no_w_nat_balance} target={args.w_nat_target} "
          f"absent={args.absent_prob} guard={args.guard_every}/{args.guard_docs}@{args.guard_max} "
          f"trainable={trainable_names}", flush=True)

    guard_docs = load_val_docs(args.guard_docs) if args.guard_every > 0 else []

    t0 = time.perf_counter()
    for step in range(args.start_step + 1, args.stop_at + 1):
        in_arm2 = step > args.total_ret
        if not in_arm2:
            # Stage 1B-i (ret): 1e-4 -> 1e-5, 50-step warmup
            peak, floor = 1e-4 * args.lr_scale, 1e-5 * args.lr_scale
            if step <= 50:
                lr = peak * step / 50.0
            else:
                prog = (step - 50) / max(1, args.total_ret - 50)
                lr = floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * prog))
            eff_hinge = 0.0
        else:
            # Stage 1B-ii (Arm 2): 5e-5 -> 5e-6 + fp32 hinge_cos
            s2 = step - args.total_ret
            prog = s2 / max(1, args.total_steps - args.total_ret)
            lr = (5e-6 + 0.5 * (5e-5 - 5e-6) * (1.0 + math.cos(math.pi * prog))) * args.lr_scale
            eff_hinge = args.hinge_lambda * min(1.0, s2 / max(1, args.arm2_warmup))
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)

        # Pass 1: Retrieval batch (mixed N in {1,4,8,16} in natural-text distractors + 25% absent)
        N = rng.choices([1, 4, 8, 16], weights=([1, 3, 3, 5] if in_arm2 else [2, 3, 3, 2]))[0]
        L = 4096 if N >= 8 else rng.choice([2048, 4096])
        x_ret, gold, is_abs, fpos_all = build_mixed_nat_batch(df, mm, rng, args.batch, N, L, absent_prob=args.absent_prob)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref_last = teacher.compute_tail(x_ret, rows=1)[0][:, -1].float() if is_abs.any() else None
            teacher.sel_logit = teacher.sel_elig = teacher.probe = None
            teacher._wc, teacher._rc = [], {}

        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg_ret, _ = model.compute_tail(x_ret, rows=1)
        last = lg_ret[:, -1].float()
        losses_r = []
        if (~is_abs).any():
            ce_pres = F.cross_entropy(last[~is_abs], gold[~is_abs])
            losses_r.append(ce_pres * float((~is_abs).sum().item()) / args.batch)
        else:
            ce_pres = last.sum() * 0.0
        if is_abs.any():
            kl_abs = F.kl_div(
                F.log_softmax(last[is_abs], dim=-1),
                F.softmax(ref_last[is_abs], dim=-1),
                reduction="batchmean",
            )
            losses_r.append(kl_abs * float(is_abs.sum().item()) / args.batch)
        else:
            kl_abs = last.sum() * 0.0
        loss_ret = sum(losses_r)

        ff_cos_val = 0.0
        h_loss_val = 0.0
        if eff_hinge > 0.0 and model.probe is not None and "keys" in model.probe:
            h_loss, ff_cos_val = compute_hinge_cos_from_keys(model.probe["keys"], fpos_all, margin=args.hinge_margin)
            h_loss_val = float(h_loss.detach().item())
            loss_ret = loss_ret + eff_hinge * h_loss

        loss_ret.backward()
        # Snapshot the retrieval gradient, then zero, so the KL-anchor pass can be
        # measured on its own norm. A fixed w_nat=1.0 was ~0.4% of the CE gradient,
        # which let every step trade natural LM for recall (measured +0.0252 overall).
        g_ret = {n: p.grad.detach().clone() for n, p in model.named_parameters()
                 if p.grad is not None}
        n_ret = math.sqrt(sum(float(g.pow(2).sum()) for g in g_ret.values())) if g_ret else 0.0
        for p in params:
            p.grad = None
        model.sel_logit = model.sel_elig = model.probe = None
        model._wc, model._rc = [], {}
        model._carry_h = model._carry_ok = None

        # Pass 2: Separate-pass Natural KL Anchor at L=2048 (4 x CHUNK=512, live BPTT) to frozen raw g30_2b.pt
        nat_ids = sample_train_span(mm, args.nat_len, rng)
        x_nat = torch.from_numpy(nat_ids)[None].cuda()
        st_t, st_s = None, None
        kl_nat_acc = None
        n_chunks = args.nat_len // 512
        for ci in range(n_chunks):
            xc = x_nat[:, ci * 512:(ci + 1) * 512].contiguous()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                ref_c, st_t = teacher._tail(xc, rows=512, state=st_t)
                ref_c = ref_c[0].float()
                teacher._wc, teacher._rc = [], {}
                teacher._carry_h = teacher._carry_ok = None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                stu_c, st_s = model._tail(xc, rows=512, state=st_s)
                stu_c = stu_c[0].float()
            kl_c = F.kl_div(F.log_softmax(stu_c, dim=-1), F.softmax(ref_c, dim=-1), reduction="batchmean")
            kl_nat_acc = (kl_c / n_chunks) if kl_nat_acc is None else (kl_nat_acc + kl_c / n_chunks)
            model._wc, model._rc = [], {}
            model._carry_h = model._carry_ok = None
        kl_nat_acc.backward()
        kl_nat = kl_nat_acc.detach()
        n_kl = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in params
                             if p.grad is not None))
        if args.no_w_nat_balance:
            w_nat_eff = args.w_nat
        else:
            w_nat_eff = args.w_nat_target * n_ret / max(n_kl, 1e-12)
        for n, p in model.named_parameters():
            if n in g_ret:
                kg = p.grad if p.grad is not None else torch.zeros_like(g_ret[n])
                p.grad = g_ret[n] + w_nat_eff * kg
            elif p.grad is not None:
                p.grad = w_nat_eff * p.grad

        # Hard freeze assertions every step
        sw_g = model.cam.salience_proj.weight.grad
        sb_g = model.cam.salience_proj.bias.grad
        assert (sw_g is None or float(sw_g.abs().max()) == 0.0), "salience_proj.weight got grad!"
        assert (sb_g is None or float(sb_g.abs().max()) == 0.0), "salience_proj.bias got grad!"
        if args.arm == "A":
            for p_nm, slice_fn in [
                ("k_proj", lambda g: g[:96]), ("v_proj", lambda g: g[:192]),
            ]:
                gg = getattr(model.cam, p_nm).weight.grad
                if gg is not None:
                    assert float(slice_fn(gg).abs().max()) == 0.0, f"Arm A {p_nm} frozen head got grad!"

        gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if not math.isfinite(float(loss_ret.detach()) + float(kl_nat)):
            die(f"non-finite loss step={step}: ret={float(loss_ret.detach())} kl_nat={float(kl_nat)}")
        opt.step()

        if args.guard_every > 0 and step % args.guard_every == 0:
            g_ov = quick_nll(model, guard_docs)
            print(f"  GUARD step={step} overall={g_ov:.4f} bar={args.guard_max:.4f} "
                  f"({'ok' if g_ov <= args.guard_max else 'FAIL'}) sec={time.perf_counter()-t0:.1f}",
                  flush=True)
            if g_ov > args.guard_max:
                torch.save({"model": model.state_dict(), "wb": args.wb, "vocab_ptr": False,
                            "theta_admit": 0.0, "anchor": 0, "key_at_name": 0,
                            "prio_decay": 0.9999, "arm": args.arm, "step": step,
                            "guard_fail_overall": g_ov}, out_ckpt.with_name(out_ckpt.stem + "_GUARDFAIL.pt"))
                die(f"GUARD FAIL step={step} overall={g_ov:.4f} > {args.guard_max:.4f}")

        if step in (1, 5) or step % 25 == 0:
            with torch.no_grad():
                acc_p = float((last[~is_abs].argmax(-1) == gold[~is_abs]).float().mean()) if (~is_abs).any() else -1.0
            print(f"s1b arm={args.arm} step={step:04d}/{args.stop_at} {'A2' if in_arm2 else 'RET'} "
                  f"N={N:<2d} L={L} lr={lr:.2e} ce={float(ce_pres):.4f} acc={acc_p:.3f} "
                  f"kl_abs={float(kl_abs):.4f} kl_nat={float(kl_nat):.4f} "
                  f"w_nat={w_nat_eff:.3g} |gret|={n_ret:.3g} |gkl|={n_kl:.3g} "
                  f"h={h_loss_val:.4f} ff={ff_cos_val:+.3f} grad={gnorm:.3f} sec={time.perf_counter()-t0:.1f}",
                  flush=True)

    for hd in hooks:
        hd.remove()

    # Save checkpoint before eval
    torch.save({
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "wb": args.wb,
        "vocab_ptr": False,
        "theta_admit": 0.0,
        "anchor": 0,
        "key_at_name": 0,
        "prio_decay": 0.9999,
        "arm": args.arm,
        "step": args.stop_at,
    }, out_ckpt)
    print(f"SAVED {out_ckpt} md5={md5_file(out_ckpt)}", flush=True)

    # Free teacher before eval
    del teacher, opt
    torch.cuda.empty_cache()

    docs64 = load_val_docs(64)
    ev = eval_gate1(model, docs64, tok, df, label=f"arm{args.arm}_step{args.stop_at}")
    res = dict(arm=args.arm, step=args.stop_at, ckpt=str(out_ckpt), ckpt_md5=md5_file(out_ckpt),
               w_nat=args.w_nat, nat_len=args.nat_len, prio_decay=0.9999,
               w_nat_mode=("fixed" if args.no_w_nat_balance else "balanced"),
               w_nat_target=args.w_nat_target, lr_scale=args.lr_scale,
               absent_prob=args.absent_prob, guard=[args.guard_every, args.guard_docs, args.guard_max],
               trainable=trainable_names, eval=ev, total_sec=round(time.perf_counter() - t0, 1))
    out_json.write_text(json.dumps(res, indent=2))
    gate = OkGate(expected_cases=["gate1"], cell_key=lambda k: k, name=f"s1b_arm{args.arm}")
    gate.ok("gate1", res)
    gate.verify()
    assert gate.n_err == 0
    print(f"STAGE1B_OK arm={args.arm} step={args.stop_at} out={out_json}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
