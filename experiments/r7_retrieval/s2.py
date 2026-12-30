#!/usr/bin/env python3
"""r7 Stage 2: strict 1-var ladder from camreg_last.pt on N=16 multiplicity.

Arms:
  1: N=16 hard-negative multiplicity, pure CE (w_nce=0, w_emb=0, hinge_lambda=0).
  2: Arm 1 + fp32 hinge_cos on L2-normalized k_write (margin=0.30, lambda=0.10,
     150-step linear warmup, same-entity mask if present).
  3: (only if Arm 1 & Arm 2 both < 0.92) 1 knob only from Arm 2 logs:
     --hinge-lambda 0.30 if cos > 0.70, OR --learn-tau in [0.04, 0.30] if cos <= 0.45.

Pre-registered before submission
--------------------------------
* Pass threshold: N=16 >= 0.92 (>= 59/64) at BOTH d=8192 and d=24576 (L=32768, CHUNK=512).
* Falsifier: if Arm 1 does not lift N=16 to >= 0.92 at both distances, proceed to Arm 2.
* Keep `salience_proj` frozen (`detach_sel=True`) to preserve certified write gate (7808).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _d in (ROOT / "scripts" / "overnight", ROOT / "scripts" / "cam_phase6", ROOT / "models", ROOT):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from camrec import DATA, MultiPool, RET_PARAMS, enable, freeze_all, load  # noqa: E402
from distprobe import DistFact  # noqa: E402
from multirec import _cap, _occ  # noqa: E402
from okgate import OkGate  # noqa: E402


def die(msg, code=3):
    print(msg, flush=True)
    sys.exit(code)


def compute_hinge_cos(keys, fact_idx, margin=0.30, entity_ids=None):
    """fp32 hinge_cos on per-head L2-normalized k_write over distinct-entity fact pairs.

    Matches camrec.py's convention: per-head unit norm (b, N, 4, 32) -> mean over heads -> (b, N, N).
    Returns (loss_tensor, raw_mean_cos_float, n_pairs_int).
    """
    b = keys.size(0)
    bidx = torch.arange(b, device=keys.device)
    kf = keys[bidx[:, None], fact_idx].float()  # (b, N, 4, 32)
    kn = kf / kf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    gram = torch.einsum("bihd,bjhd->bijh", kn, kn).mean(-1)  # (b, N, N)
    n_f = gram.size(-1)
    iu = torch.triu_indices(n_f, n_f, 1, device=keys.device)
    pair = gram[:, iu[0], iu[1]]  # (b, C(N,2))
    if entity_ids is not None:
        same = (entity_ids[:, iu[0]] == entity_ids[:, iu[1]])
        valid = ~same
        if bool(valid.any()):
            pv = pair[valid]
            loss = F.relu(pv - margin).pow(2).mean()
            return loss, float(pv.detach().mean()), int(pv.numel())
    loss = F.relu(pair - margin).pow(2).mean()
    return loss, float(pair.detach().mean()), int(pair.numel())


def _occ_per_row(state):
    """Per-row max live slot count (multirec._occ sums over batch rows)."""
    if not isinstance(state, dict):
        return None
    stack = [state]
    while stack:
        d = stack.pop()
        if not isinstance(d, dict):
            continue
        u = d.get("used")
        if torch.is_tensor(u) and u.dim() >= 1:
            return int(u.reshape(u.shape[0], -1).sum(-1).max())
        stack.extend(v for v in d.values() if isinstance(v, dict))
    return None


@torch.no_grad()
def forward_tail_batch(model, batch_ids, chunk=512):
    device = next(model.parameters()).device
    x = torch.as_tensor(batch_ids, dtype=torch.long, device=device)
    old = model.CHUNK
    model.CHUNK = chunk
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, state = model.compute_tail(x, rows=1)
        return logits[:, -1].float(), _occ_per_row(state)
    finally:
        model.CHUNK = old
        model.sel_logit = model.sel_elig = model.probe = None
        model._wc, model._rc = [], {}


def screen_n64(model, tok, length=32768, count=64, seed=2411, chunk=512, batch=8):
    model.eval()
    df = DistFact(tok)
    cap = _cap(model)
    cases = []
    for d in [8192, 24576]:
        for N in [4, 8, 16]:
            tag = f"N={N} d={d}"
            rows = df.rows(length, count, N, d, seed + 31 * length + N + d)
            cases.append((tag, N, d, rows))

    gate = OkGate(expected_cases=[t for t, _, _, _ in cases],
                  cell_key=lambda k: k.split()[0], name="r7_s2_screen")
    summary = {}
    for tag, N, d, rows in cases:
        try:
            t0 = time.perf_counter()
            hits = wrong = absent = 0
            occ_max = 0
            ranks = []
            for s in range(0, len(rows), batch):
                chunk_rows = rows[s:s + batch]
                last_b, occ = forward_tail_batch(model, [r[0] for r in chunk_rows], chunk)
                occ_max = max(occ_max, occ if occ is not None else 0)
                for j, (_ids, gold, places, present, _needle) in enumerate(chunk_rows):
                    last = last_b[j]
                    pl = last[places]
                    pick = int(places[int(pl.argmax())])
                    if pick == gold:
                        hits += 1
                    elif pick in present:
                        wrong += 1
                    else:
                        absent += 1
                    ranks.append(int((pl > last[gold]).sum()) + 1)
            n = len(rows)
            mean_rank = sum(ranks) / n
            rec = dict(n=n, hits=hits, hit=hits / n, wrongfact=wrong / n,
                       absent=absent / n, mean_rank=mean_rank, occ=occ_max)
            summary[tag] = rec
            print(f"  SCREEN {tag:<12s} n={n} hit={hits}/{n} ({hits/n:.3f}) "
                  f"wrong={wrong/n:.3f} absent={absent/n:.3f} "
                  f"rank={mean_rank:.2f} occ={occ_max}/{cap} sec={time.perf_counter()-t0:.1f}",
                  flush=True)
            gate.ok(tag, rec)
        except Exception as exc:  # noqa: BLE001
            gate.err(tag, exc)

    gate.verify()
    if gate.n_err != 0 or gate.n_ok != len(cases):
        die(f"GATE_DIRTY r7_s2_screen n_ok={gate.n_ok} n_err={gate.n_err}")
    print(f"GATE_CLEAN [r7_s2_screen] n_ok={gate.n_ok} n_err={gate.n_err}", flush=True)
    h8 = summary["N=16 d=8192"]["hits"]
    h24 = summary["N=16 d=24576"]["hits"]
    passed = (h8 >= math.ceil(0.92 * count)) and (h24 >= math.ceil(0.92 * count))
    print(f"R7_S2_SCREEN_VERDICT N16_d8192={h8}/{count} ({h8/count:.3f}) "
          f"N16_d24576={h24}/{count} ({h24/count:.3f}) PASS={passed}", flush=True)
    print("R7_S2_SCREEN=" + json.dumps(summary), flush=True)
    return summary, passed


def save_ckpt(model, base_ckpt, path, step, args, summary):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out = dict(
        model=model.state_dict(),
        recipe=base_ckpt.get("recipe", []),
        wb=model.wb,
        vocab_ptr=getattr(model, "vocab_ptr", False),
        theta_admit=getattr(model, "theta_admit", 0.0),
        anchor=getattr(model, "anchor", 0),
        key_at_name=getattr(model, "key_at_name", 0),
        name_tok=base_ckpt.get("name_tok"),
        fixed_tau=model.fixed_tau.detach().cpu().clone(),
        phase="r7_s2",
        arm=args.arm,
        step=step,
        args=vars(args),
        screen=summary,
    )
    torch.save(out, path)
    print(f"SAVED {path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/camreg_last.pt")
    ap.add_argument("--arm", type=int, required=True, choices=(1, 2, 3))
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lengths", default="4096,8192")
    ap.add_argument("--per-length", type=int, default=64)
    ap.add_argument("--facts", default="16")
    ap.add_argument("--hinge-lambda", type=float, default=0.0)
    ap.add_argument("--hinge-margin", type=float, default=0.30)
    ap.add_argument("--hinge-warmup", type=int, default=150)
    ap.add_argument("--learn-tau", action="store_true")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=7201)
    ap.add_argument("--screen-count", type=int, default=64)
    ap.add_argument("--skip-screen", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()

    lengths = [int(v) for v in args.lengths.split(",") if v]
    facts = [int(v) for v in args.facts.split(",") if v]
    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    pool = MultiPool(tok, lengths, facts, args.per_length, args.seed, fresh=True)
    print(f"arm={args.arm} steps={args.steps} batch={args.batch} lr={args.lr} "
          f"lengths={lengths} facts={facts} hinge_lambda={args.hinge_lambda} "
          f"hinge_margin={args.hinge_margin} hinge_warmup={args.hinge_warmup} "
          f"learn_tau={args.learn_tau} CHUNK=512", flush=True)

    if args.preflight:
        for k in pool.lens:
            x, gold, foil, needle, fact_idx = pool.batch(k, min(2, args.batch), "cpu")
            print(f"  key={k} x={tuple(x.shape)} fact_idx={tuple(fact_idx.shape)}", flush=True)
        print("R7_S2_PREFLIGHT_OK", flush=True)
        return 0

    torch.manual_seed(args.seed)
    model, base_ckpt = load(args.ckpt)
    device = next(model.parameters()).device
    freeze_all(model)
    model.detach_sel = True
    on = enable(model, RET_PARAMS)
    print(f"loaded {args.ckpt} base_step={base_ckpt.get('step')} wb={model.wb} trainable={on}", flush=True)

    raw_tau = None
    tau_min, tau_max = 0.04, 0.30
    init_tau = model.fixed_tau.detach().float().clone()
    if args.learn_tau:
        clamped = ((init_tau - tau_min) / (tau_max - tau_min)).clamp(1e-3, 1.0 - 1e-3)
        raw_tau = nn.Parameter(torch.log(clamped / (1.0 - clamped)).to(device))
        params = [p for p in model.parameters() if p.requires_grad] + [raw_tau]
        print(f"learn_tau enabled init={init_tau.tolist()} range=[{tau_min},{tau_max}]", flush=True)
    else:
        params = [p for p in model.parameters() if p.requires_grad]

    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    model.train()
    model.CHUNK = 512

    t_start = time.perf_counter()
    hist = []
    for step in range(1, args.steps + 1):
        key = pool.lens[(step - 1) % len(pool.lens)]
        x, gold, foil, needle, fact_idx = pool.batch(key, args.batch, device)

        if raw_tau is not None:
            model.fixed_tau = (tau_min + (tau_max - tau_min) * torch.sigmoid(raw_tau)).float()

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model.compute_tail(x, rows=1)
        if model.probe is None:
            die("probe empty: write_cam/read_cam did not run")

        last = logits[:, -1].float()
        ce = F.cross_entropy(last, gold)

        keys = model.probe["keys"]
        if args.hinge_lambda > 0.0:
            hinge_loss, ff_cos, _np = compute_hinge_cos(keys, fact_idx, margin=args.hinge_margin)
            eff_lam = args.hinge_lambda * min(1.0, step / max(1, args.hinge_warmup))
            total = ce + eff_lam * hinge_loss
        else:
            with torch.no_grad():
                hinge_loss, ff_cos, _np = compute_hinge_cos(keys, fact_idx, margin=args.hinge_margin)
            eff_lam = 0.0
            total = ce

        if not bool(torch.isfinite(total)):
            die(f"non-finite loss at step={step}: ce={float(ce)} hinge={float(hinge_loss)}")

        total.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        stray = [n for n, p in model.cam.named_parameters()
                 if p.grad is not None and not p.requires_grad]
        if stray:
            die(f"frozen CAM param received grad: {stray}")
        opt.step()

        model.sel_logit = model.sel_elig = model.probe = None
        model._wc, model._rc = [], {}

        with torch.no_grad():
            pred = last.argmax(-1)
            acc = float((pred == gold).float().mean())
            hist.append(dict(ce=float(ce), acc=acc, ff_cos=ff_cos,
                             hinge=float(hinge_loss), lam=eff_lam, grad=grad))

        if step <= 3 or step % args.log_every == 0 or step == args.steps:
            rec = hist[-args.log_every:]
            m_ce = sum(r["ce"] for r in rec) / len(rec)
            m_acc = sum(r["acc"] for r in rec) / len(rec)
            m_cos = sum(r["ff_cos"] for r in rec) / len(rec)
            m_hg = sum(r["hinge"] for r in rec) / len(rec)
            m_gr = sum(r["grad"] for r in rec) / len(rec)
            tau_str = ""
            if raw_tau is not None:
                tv = (tau_min + (tau_max - tau_min) * torch.sigmoid(raw_tau)).detach().cpu().tolist()
                tau_str = " tau=" + ",".join(f"{v:.3f}" for v in tv)
            print(f"s2 a{args.arm} step={step:04d}/{args.steps} L={key[0]} N={key[1]} "
                  f"ce={m_ce:.4f} acc={m_acc:.3f} ff_cos={m_cos:+.4f} "
                  f"hinge={m_hg:.4f} lam={eff_lam:.4f}{tau_str} "
                  f"grad={m_gr:.3f} sec={time.perf_counter()-t_start:.1f}", flush=True)

    summary, passed = ({}, False)
    if raw_tau is not None:
        final_tau = (tau_min + (tau_max - tau_min) * torch.sigmoid(raw_tau)).detach().float().clone()
        model.fixed_tau = final_tau
        print(f"FINAL_TAU={final_tau.cpu().tolist()}", flush=True)
    torch.cuda.empty_cache()
    if not args.skip_screen:
        print("===== End-of-job n=64 screen (CHUNK=512) =====", flush=True)
        with torch.compiler.set_stance("force_eager"):
            summary, passed = screen_n64(model, tok, length=32768, count=args.screen_count, seed=2411, chunk=512)
    save_ckpt(model, base_ckpt, args.out, args.steps, args, summary)
    if passed:
        print("R7_S2_PASS_SCREEN", flush=True)
    print(f"R7_S2_ARM{args.arm}_OK total_sec={time.perf_counter()-t_start:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
