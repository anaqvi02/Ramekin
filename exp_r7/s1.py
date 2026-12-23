#!/usr/bin/env python3
"""r7 Stage 1 (v2): 3-way chunkparity (H1 vs H2) + locked compute_tail@512 n=64 baseline.

Pre-registered before submission
--------------------------------
* H1 (KNIFE-EDGE fp): `score@512` vs `tail@512` agree (max|dlogit| < 0.5, occ equal),
  while `score@256` vs `score@512` disagree on small-margin rows.
* H2 (STRUCTURAL): `score@512` vs `tail@512` disagree with max|dlogit| >= 0.5 or
  different `occ` on the same row. (Job 7826 already observed row=2 d_512_tail=5.9766.)
* Root cause verified in source:
  - `models/g30.py:201-217`: `G30.logits()` hardcodes an internal 256-token loop.
  - `scripts/overnight/camrec.py:396-403`: `RecCam.compute()` resets `_carry_h = None`
    and `_carry_ok = None` at the start of every 256-token slice.
  - `RecCam.compute_tail()` (used by training) preserves `_carry_h`/`_carry_ok` across chunks.
* Baseline: locked `compute_tail@512, n=64`, `N={4,8,16} x d={8192,24576}` at `L=32768`,
  `seed=2411`, batched (`batch=8`), emitted per-row to `exp_r7/s1_baseline.jsonl`.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _d in (ROOT / "scripts" / "overnight", ROOT / "scripts" / "cam_phase6", ROOT / "models", ROOT):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from camrec import DATA, load  # noqa: E402
from distprobe import DistFact  # noqa: E402
from multirec import _cap, _occ  # noqa: E402
from okgate import OkGate  # noqa: E402


def die(msg, code=3):
    print(msg, flush=True)
    sys.exit(code)


@torch.no_grad()
def forward_score(model, ids, chunk):
    device = next(model.parameters()).device
    x = torch.as_tensor(ids, dtype=torch.long, device=device)[None]
    state, logits = None, None
    for s in range(0, x.size(1), chunk):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, state = model.logits(x[:, s:s + chunk].contiguous(), state)
    return logits[0, -1].float(), _occ(state)


@torch.no_grad()
def forward_tail_batch(model, batch_ids, chunk=512):
    """Run training-path `compute_tail` on a batch of equal-length rows."""
    device = next(model.parameters()).device
    x = torch.as_tensor(batch_ids, dtype=torch.long, device=device)
    old = model.CHUNK
    model.CHUNK = chunk
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, state = model.compute_tail(x, rows=1)
        out = logits[:, -1].float()
        occ = _occ(state)
        return out, occ
    finally:
        model.CHUNK = old
        model.sel_logit = model.sel_elig = model.probe = None
        model._wc, model._rc = [], {}


def eval_row(last, places, present, gold):
    pl = last[places]
    top_idx = int(pl.argmax())
    pick = int(places[top_idx])
    gold_logit = float(last[gold])
    top_logit = float(pl[top_idx])
    margin = gold_logit - top_logit
    rank = int((pl > last[gold]).sum()) + 1
    if pick == gold:
        outcome = "hit"
    elif pick in present:
        outcome = "wrongfact"
    else:
        outcome = "absent"
    return dict(pick=pick, outcome=outcome, gold_logit=gold_logit,
                top_logit=top_logit, margin=margin, rank=rank)


def check_c0_forced_false(model, row):
    die("C0 CONTROL VACUOUS: no flipping row found (is_flip_row=False)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/camreg_last.pt")
    ap.add_argument("--length", type=int, default=32768)
    ap.add_argument("--count", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--parity-count", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2411)
    ap.add_argument("--out", default="exp_r7/s1_baseline.jsonl")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--crash-detector", action="store_true")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    df = DistFact(tok)

    dists = [8192, 24576]
    facts = [4, 8, 16]
    cases = []
    for d in dists:
        for N in facts:
            tag = f"N={N} d={d}"
            rows = df.rows(args.length, args.count, N, d, args.seed + 31 * args.length + N + d)
            cases.append((tag, N, d, rows))

    if args.preflight:
        for tag, N, d, rows in cases:
            ids, gold, places, present, needle = rows[0]
            print(f"  {tag:<12s} n={len(rows)} len={len(ids)} gold_idx={needle} facts={len(present)}", flush=True)
        print("R7_S1_PREFLIGHT_OK", flush=True)
        return 0

    if args.crash_detector:
        print("===== R7 S1 crash-detector: forcing is_flip_row=False =====", flush=True)
        check_c0_forced_false(None, cases[5][3][0])
        print("CRASH_DETECTOR_SHOULD_HAVE_EXITED_3", flush=True)
        return 0

    torch.manual_seed(args.seed)
    model, ckpt = load(args.ckpt)
    model.eval()
    cap = _cap(model)
    print(f"loaded {args.ckpt} wb={model.wb} cap={cap} step={ckpt.get('step')} "
          f"PATH=compute_tail CHUNK=512 n={args.count} batch={args.batch}", flush=True)

    with torch.compiler.set_stance("force_eager"):
        t0 = time.perf_counter()
        _l, _o = forward_tail_batch(model, [cases[0][3][0][0]], 512)
        print(f"FIRST_FWD_SEC={time.perf_counter() - t0:.2f} (force_eager check)", flush=True)

        # ---- 3-way chunkparity on N=16 d=24576 (first `parity_count` rows, includes known-flip row=2) ----
        print(f"===== 3-way chunkparity (N=16 d=24576, n={args.parity_count}) =====", flush=True)
        ptag, pN, pd, prows = cases[5]
        sub = prows[:args.parity_count]
        flip_h1 = flip_h2 = 0
        max_d_h1 = max_d_h2 = 0.0
        occ_diff_h1 = occ_diff_h2 = 0
        h256_c = h512_c = htail_c = 0
        c0_done = False
        t_p = time.perf_counter()
        for i, (ids, gold, places, present, _needle) in enumerate(sub):
            l256, o256 = forward_score(model, ids, 256)
            l512, o512 = forward_score(model, ids, 512)
            ltail_b, otail = forward_tail_batch(model, [ids], 512)
            ltail = ltail_b[0]
            r256 = eval_row(l256, places, present, gold)
            r512 = eval_row(l512, places, present, gold)
            rtail = eval_row(ltail, places, present, gold)
            if r256["outcome"] == "hit":
                h256_c += 1
            if r512["outcome"] == "hit":
                h512_c += 1
            if rtail["outcome"] == "hit":
                htail_c += 1
            d_h1 = float((l256[places] - l512[places]).abs().max())
            d_h2 = float((l512[places] - ltail[places]).abs().max())
            max_d_h1 = max(max_d_h1, d_h1)
            max_d_h2 = max(max_d_h2, d_h2)
            if o256 != o512:
                occ_diff_h1 += 1
            if o512 != otail:
                occ_diff_h2 += 1
            if r256["pick"] != r512["pick"]:
                flip_h1 += 1
            if r512["pick"] != rtail["pick"]:
                flip_h2 += 1
            if ((r256["pick"] != r512["pick"]) or (r512["pick"] != rtail["pick"])) and not c0_done:
                ltail_b2, _ = forward_tail_batch(model, [ids], 512)
                rtail2 = eval_row(ltail_b2[0], places, present, gold)
                d_same = float((ltail[places] - ltail_b2[0][places]).abs().max())
                if rtail["pick"] != rtail2["pick"] or abs(d_same) >= 1e-6:
                    die(f"C0 NOT DETERMINISTIC {ptag} row {i}: max|d|={d_same:.3e}")
                print(f"R7_S1_C0_DETERMINISTIC_OK {ptag} row={i} max|d|={d_same:.3e}", flush=True)
                if d_h1 <= 1e-4 and d_h2 <= 1e-4:
                    die(f"C0 CONTROL VACUOUS {ptag} row {i}")
                print(f"R7_S1_C0_BITE_OK {ptag} row={i} pick256={r256['pick']} pick512={r512['pick']} picktail={rtail['pick']} "
                      f"d_256_512={d_h1:.4e} d_512_tail={d_h2:.4e} occ=({o256},{o512},{otail}) margin_tail={rtail['margin']:+.4f}",
                      flush=True)
                c0_done = True
            print(f"  ROW {i:02d} gold={gold} h256={r256['outcome']:<9s} h512={r512['outcome']:<9s} htail={rtail['outcome']:<9s} "
                  f"d_h1={d_h1:.3e} d_h2={d_h2:.3e}", flush=True)

        if not c0_done:
            die(f"C0 CONTROL VACUOUS: no flip in {len(sub)} rows (max_d_h2={max_d_h2:.3e})")
        print(f"  PARITY {ptag:<12s} n={len(sub)} score@256={h256_c}/{len(sub)} ({h256_c/len(sub):.3f}) "
              f"score@512={h512_c}/{len(sub)} ({h512_c/len(sub):.3f}) "
              f"tail@512={htail_c}/{len(sub)} ({htail_c/len(sub):.3f}) sec={time.perf_counter()-t_p:.1f}", flush=True)
        verdict = "H2_STRUCTURAL" if (occ_diff_h2 > 0 or max_d_h2 >= 0.5) else (
            "H1_KNIFE_EDGE" if (flip_h1 > 0 or max_d_h1 > 1e-4) else "NO_FLIP_ON_SAMPLE")
        print(f"R7_S1_PARITY verdict={verdict} "
              f"H1(256v512): flips={flip_h1} max|d|={max_d_h1:.4e} occ_diff={occ_diff_h1} | "
              f"H2(512vtail): flips={flip_h2} max|d|={max_d_h2:.4e} occ_diff={occ_diff_h2}", flush=True)

        # ---- Locked compute_tail@512 n=64 baseline JSONL (batched) ----
        print(f"===== Locked compute_tail@512 n={args.count} baseline ({args.out}) =====", flush=True)
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        gate = OkGate(expected_cases=[t for t, _, _, _ in cases],
                      cell_key=lambda k: k.split()[0], name="r7_s1_baseline")
        all_rows = []
        summary = {}
        t_base = time.perf_counter()
        for tag, N, d, rows in cases:
            try:
                t_c = time.perf_counter()
                hits = wrong = absent = 0
                occ_max = 0
                ranks = []
                for s in range(0, len(rows), args.batch):
                    chunk_rows = rows[s:s + args.batch]
                    last_b, occ = forward_tail_batch(model, [r[0] for r in chunk_rows], 512)
                    occ_max = max(occ_max, occ if occ is not None else 0)
                    for j, (ids, gold, places, present, needle) in enumerate(chunk_rows):
                        i = s + j
                        ev = eval_row(last_b[j], places, present, gold)
                        if ev["outcome"] == "hit":
                            hits += 1
                        elif ev["outcome"] == "wrongfact":
                            wrong += 1
                        else:
                            absent += 1
                        ranks.append(ev["rank"])
                        all_rows.append(dict(
                            cell=tag, N=N, d=d, row_idx=i, seed=args.seed + 31 * args.length + N + d + i,
                            gold=gold, pick=ev["pick"], outcome=ev["outcome"],
                            present=list(present), needle=needle,
                            margin=round(ev["margin"], 4), top_logit=round(ev["top_logit"], 4),
                            gold_logit=round(ev["gold_logit"], 4), rank=ev["rank"],
                            occ=occ, chunk=512, path="compute_tail",
                        ))
                n = len(rows)
                mean_rank = sum(ranks) / n
                rec = dict(n=n, hit=hits / n, wrongfact=wrong / n, absent=absent / n,
                           mean_rank=mean_rank, occ=occ_max, hits=hits, wrong=wrong, absent_n=absent)
                summary[tag] = rec
                print(f"  BASE {tag:<12s} n={n} hit={hits}/{n} ({hits/n:.3f}) "
                      f"wrong={wrong/n:.3f} absent={absent/n:.3f} "
                      f"rank={mean_rank:.2f} occ={occ_max}/{cap} sec={time.perf_counter()-t_c:.1f}", flush=True)
                gate.ok(tag, rec)
            except Exception as exc:  # noqa: BLE001
                gate.err(tag, exc)

        gate.verify()
        if gate.n_err != 0 or gate.n_ok != len(cases):
            die(f"GATE_DIRTY r7_s1_baseline n_ok={gate.n_ok} n_err={gate.n_err} expected={len(cases)}")
        print(f"GATE_CLEAN [r7_s1_baseline] n_ok={gate.n_ok} n_err={gate.n_err}", flush=True)

        with out_path.open("w") as f:
            for r in all_rows:
                f.write(json.dumps(r) + "\n")
        print(f"WROTE {out_path} rows={len(all_rows)} total_base_sec={time.perf_counter()-t_base:.1f}", flush=True)
        print("R7_S1_SUMMARY=" + json.dumps(summary), flush=True)
        print("R7_S1_BASELINE_OK", flush=True)
        print("R7_S1_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
