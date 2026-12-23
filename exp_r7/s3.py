#!/usr/bin/env python3
"""r7 Stage 3: certified ablateD (n=64, CHUNK=512) + per-row D2 CSV + k_write cosine audit.

Uses `ablate.install()` / `ablate.ARM` / `ablate.bite_test()` so all three arm counters
and the shufv permutation bite guard run identically to certified job 7811/7815.
Joins 1:1 with `exp_r7/s1_baseline.jsonl` on (N, d, row_idx).
"""
import argparse
import csv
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

from ablate import ARM, CALLS, MODES, bite_test, install  # noqa: E402
from camrec import DATA, load  # noqa: E402
from distprobe import DistFact  # noqa: E402
from multirec import _cap, _occ  # noqa: E402
from okgate import OkGate  # noqa: E402


def die(msg, code=3):
    print(msg, flush=True)
    sys.exit(code)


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
def forward_tail_batch(model, chunk_rows, chunk=512, want_cos=False):
    device = next(model.parameters()).device
    x = torch.as_tensor([r[0] for r in chunk_rows], dtype=torch.long, device=device)
    old = model.CHUNK
    model.CHUNK = chunk
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, state = model.compute_tail(x, rows=1)
        out = logits[:, -1].float()
        occ = _occ_per_row(state)
        cos_data = []
        if want_cos:
            keys = model.probe["keys"]  # (b, L, 4, 32)
            for j, (ids, _gold, _places, present, _needle) in enumerate(chunk_rows):
                fpos = [ids.index(p) for p in present]
                fidx = torch.tensor(fpos, dtype=torch.long, device=keys.device)
                kf = keys[j, fidx].float()
                kn = kf / kf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                gram_h = torch.einsum("ihd,jhd->hij", kn, kn)
                n_f = gram_h.size(-1)
                iu = torch.triu_indices(n_f, n_f, 1, device=keys.device)
                pair_h = gram_h[:, iu[0], iu[1]]
                cos_data.append((pair_h.mean(0).cpu().tolist(), pair_h.mean(-1).cpu().tolist()))
        return out, occ, cos_data
    finally:
        model.CHUNK = old
        model.sel_logit = model.sel_elig = model.probe = None
        model._wc, model._rc = [], {}


def eval_pick(last, places, present, gold):
    pl = last[places]
    pick = int(places[int(pl.argmax())])
    if pick == gold:
        return pick, "hit"
    if pick in present:
        return pick, "wrongfact"
    return pick, "absent"


def quantile(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--baseline", default="exp_r7/s1_baseline.jsonl")
    ap.add_argument("--csv-out", default="exp_r7/s3_d2_overlap.csv")
    ap.add_argument("--cos-out", default="exp_r7/s3_kwrite_cos.json")
    ap.add_argument("--length", type=int, default=32768)
    ap.add_argument("--count", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2411)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--gate-normal-min", type=float, default=0.85)
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    df = DistFact(tok)
    cases = []
    for d in [8192, 24576]:
        for N in [4, 8, 16]:
            tag = f"N={N} d={d}"
            rows = df.rows(args.length, args.count, N, d, args.seed + 31 * args.length + N + d)
            cases.append((tag, N, d, rows))

    if args.preflight:
        base_path = Path(args.baseline)
        if not base_path.exists():
            die(f"missing baseline JSONL: {base_path}")
        n_base = sum(1 for _ in base_path.open())
        expected = len(cases) * args.count
        if n_base != expected:
            die(f"baseline row count {n_base} != expected {expected}")
        print(f"R7_S3_PREFLIGHT_OK cases={len(cases)} baseline_rows={n_base}", flush=True)
        return 0

    # Load baseline map for 1:1 join
    base_map = {}
    with Path(args.baseline).open() as f:
        for line in f:
            r = json.loads(line)
            base_map[(r["N"], r["d"], r["row_idx"])] = r

    torch.manual_seed(args.seed)
    model, ckpt = load(args.ckpt)
    device = next(model.parameters()).device
    if "fixed_tau" in ckpt and ckpt["fixed_tau"] is not None:
        model.fixed_tau = ckpt["fixed_tau"].to(device).float()
        print(f"restored fixed_tau={model.fixed_tau.tolist()}", flush=True)
    model.eval()
    cap = _cap(model)
    print(f"loaded {args.ckpt} wb={model.wb} cap={cap} CHUNK={args.chunk} n={args.count}", flush=True)

    with torch.compiler.set_stance("force_eager"):
        # A1 bite test
        print("===== A1 bite test =====", flush=True)
        bite_test(model, cases[0][3][0][0])
        print("R7_S3_A1_BITE_OK", flush=True)

        expected = [f"{t} {m}" for t, _, _, _ in cases for m in MODES]
        gate = OkGate(expected_cases=expected, cell_key=lambda k: k.rsplit(" ", 1)[0],
                      name="r7_s3_ablateD")

        csv_rows = []
        ablate_summary = {}
        cos_audit = {}
        for tag, N, d, rows in cases:
            per_arm = {}
            for m in MODES:
                key = f"{tag} {m}"
                try:
                    t0 = time.perf_counter()
                    install(m)
                    for _k in CALLS:
                        CALLS[_k] = 0
                    hits = wrong = absent = 0
                    occ_max = 0
                    arm_recs = []
                    all_pairs = []
                    per_head_acc = [[], [], [], []]
                    for s in range(0, len(rows), args.batch):
                        chunk_rows = rows[s:s + args.batch]
                        want_cos = (m == "normal")
                        last_b, occ, cos_data = forward_tail_batch(model, chunk_rows, args.chunk, want_cos=want_cos)
                        occ_max = max(occ_max, occ if occ is not None else 0)
                        for j, (_ids, gold, places, present, _needle) in enumerate(chunk_rows):
                            i = s + j
                            pick, out = eval_pick(last_b[j], places, present, gold)
                            if out == "hit":
                                hits += 1
                            elif out == "wrongfact":
                                wrong += 1
                            else:
                                absent += 1
                            arm_recs.append((i, gold, pick, out, occ))
                            if want_cos:
                                pm, ph = cos_data[j]
                                all_pairs.extend(pm)
                                for h in range(4):
                                    per_head_acc[h].append(ph[h])
                    if m == "normal" and all_pairs:
                        cos_audit[tag] = dict(
                            n_rows=len(rows),
                            n_pairs=len(all_pairs),
                            mean=sum(all_pairs) / len(all_pairs),
                            p10=quantile(all_pairs, 0.10),
                            p50=quantile(all_pairs, 0.50),
                            p90=quantile(all_pairs, 0.90),
                            max=max(all_pairs),
                            per_head_mean=[sum(v) / len(v) for v in per_head_acc],
                        )
                        print(f"  COS {tag:<12s} mean={cos_audit[tag]['mean']:+.4f} "
                              f"p50={cos_audit[tag]['p50']:+.4f} p90={cos_audit[tag]['p90']:+.4f} "
                              f"heads={[round(x, 3) for x in cos_audit[tag]['per_head_mean']]}", flush=True)
                    if CALLS[m] <= 0:
                        raise RuntimeError(f"arm {m} never executed on {tag}")
                    n = len(rows)
                    rec = dict(n=n, hits=hits, hit=hits / n, wrongfact=wrong / n,
                               absent=absent / n, occ=occ_max, calls=CALLS[m])
                    per_arm[m] = arm_recs
                    ablate_summary[key] = rec
                    print(f"  {tag:<12s} {m:<6s} n={n} hit={hits}/{n} ({hits/n:.3f}) "
                          f"wrong={wrong/n:.3f} absent={absent/n:.3f} "
                          f"occ={occ_max}/{cap} calls={CALLS[m]} sec={time.perf_counter()-t0:.1f}",
                          flush=True)
                    if m == "normal" and N == 4 and (hits / n) < args.gate_normal_min:
                        raise RuntimeError(f"A1(iv) normal N=4 hit={hits/n:.3f} < {args.gate_normal_min}")
                    gate.ok(key, rec)
                except Exception as exc:  # noqa: BLE001
                    gate.err(key, exc)

            # Per-row D2 join & arithmetic assertion
            n_w2r = n_a2r = n_z_wrong = n_z_abs = 0
            for idx in range(len(rows)):
                _i, gold, npick, nout, nocc = per_arm["normal"][idx]
                _, _, zpick, zout, zocc = per_arm["zero"][idx]
                _, _, spick, sout, socc = per_arm["shufv"][idx]
                b = base_map.get((N, d, idx))
                if b is None:
                    die(f"baseline join miss for (N={N}, d={d}, row={idx})")
                if b["gold"] != gold:
                    die(f"baseline gold mismatch at (N={N}, d={d}, row={idx}): {b['gold']} vs {gold}")
                if zout == "wrongfact":
                    n_z_wrong += 1
                if zout == "absent":
                    n_z_abs += 1
                if zout == "wrongfact" and nout == "hit":
                    rtype = "wrong_to_right"
                    n_w2r += 1
                elif zout == "absent" and nout == "hit":
                    rtype = "absent_to_right"
                    n_a2r += 1
                elif zout == "hit" and nout == "hit":
                    rtype = "hit_both"
                elif zout == "wrongfact" and nout == "wrongfact":
                    rtype = "wrong_both"
                elif zout == "absent" and nout == "absent":
                    rtype = "absent_both"
                else:
                    rtype = f"{zout}_to_{nout}"
                csv_rows.append(dict(
                    cell=tag, N=N, d=d, row_idx=idx, gold=gold,
                    base_outcome=b["outcome"], base_pick=b["pick"],
                    normal_outcome=nout, normal_pick=npick,
                    zero_outcome=zout, zero_pick=zpick,
                    shufv_outcome=sout, shufv_pick=spick,
                    repair_type=rtype,
                    occ_normal=nocc, occ_zero=zocc, occ_shufv=socc,
                ))
            assert n_w2r <= n_z_wrong, f"D2 impossible: w2r={n_w2r} > z_wrong={n_z_wrong}"
            assert n_a2r <= n_z_abs, f"D2 impossible: a2r={n_a2r} > z_abs={n_z_abs}"
            print(f"  D2 {tag:<12s} wrong->right={n_w2r}/{n_z_wrong} absent->right={n_a2r}/{n_z_abs}", flush=True)

        gate.verify()
        if gate.n_err != 0 or gate.n_ok != len(expected):
            die(f"GATE_DIRTY r7_s3_ablateD n_ok={gate.n_ok} n_err={gate.n_err} expected={len(expected)}")
        print(f"GATE_CLEAN [r7_s3_ablateD] n_ok={gate.n_ok} n_err={gate.n_err}", flush=True)

        # Write D2 CSV
        csv_path = Path(args.csv_out)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
        print(f"WROTE {csv_path} rows={len(csv_rows)}", flush=True)

        # Write cosine audit JSON
        cos_path = Path(args.cos_out)
        cos_path.write_text(json.dumps(cos_audit, indent=2))
        print(f"WROTE {cos_path}", flush=True)

        print("R7_S3_ABLATE=" + json.dumps(ablate_summary), flush=True)
        print("R7_S3_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
