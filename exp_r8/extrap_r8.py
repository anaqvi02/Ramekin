#!/usr/bin/env python3
"""Report 8 — Track C: Distance Extrapolation (64k/128k/256k, N=1 & N=16, zero@256k)
+ Zero-Shot Multiplicity Crowding Cliff (N=32 & N=64 at d=8192) on exp_r7/s2_arm2.pt.

Uses exact `compute_tail@512` (`CHUNK=512`, `force_eager`, `TORCHDYNAMO_DISABLE=1`).
Includes `--broken` self-test (must exit 3) and caller-side `gate.n_err == 0` assertion.
"""
import argparse
import hashlib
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

from ablate import CALLS, bite_test, install  # noqa: E402
from camrec import DATA, load  # noqa: E402
from distprobe import DistFact  # noqa: E402
from multirec import _cap  # noqa: E402
from okgate import OkGate  # noqa: E402
from placepool import PoolFact, mine  # noqa: E402


def die(msg, code=3):
    print(msg, flush=True)
    sys.exit(code)


def md5_file(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def _occ_per_row(state):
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
            keys = model.probe["keys"]
            for j, (ids, _gold, _places, present, _needle) in enumerate(chunk_rows):
                fpos = [ids.index(p) for p in present]
                fidx = torch.tensor(fpos, dtype=torch.long, device=keys.device)
                kf = keys[j, fidx].float()
                kn = kf / kf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                gram_h = torch.einsum("ihd,jhd->hij", kn, kn)
                iu = torch.triu_indices(gram_h.size(-1), gram_h.size(-1), 1, device=keys.device)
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
    rank = int((pl > last[gold]).sum()) + 1
    if pick == gold:
        return pick, "hit", rank
    if pick in present:
        return pick, "wrongfact", rank
    return pick, "absent", rank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="exp_r7/s2_arm2.pt")
    ap.add_argument("--out", default="exp_r8/out/r8_extrap.jsonl")
    ap.add_argument("--seed", type=int, default=2411)
    ap.add_argument("--n-64k", type=int, default=32)
    ap.add_argument("--n-128k", type=int, default=32)
    ap.add_argument("--n-256k", type=int, default=16)
    ap.add_argument("--n-mult", type=int, default=64)
    ap.add_argument("--mult-list", default="32,64")
    ap.add_argument("--broken", action="store_true")
    args = ap.parse_args()

    if args.broken:
        gate = OkGate(expected_cases=["a", "b"], cell_key=lambda k: k, name="r8_extrap_broken")
        gate.ok("a", {})
        gate.err("b", RuntimeError("intentional --broken test"))
        gate.verify()
        if gate.n_err != 0:
            die("GATE_DIRTY r8_extrap_broken (expected exit 3)")
        print("BROKEN_SHOULD_HAVE_FAILED", flush=True)
        return 0

    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    df = DistFact(tok)
    keep, _drop = mine(tok, df.enc, list(df.places), df.names)
    n_base = len(df.places)

    # Build cell specs: (kind, tag, N, d, L, count, arm, builder, batch)
    specs = []
    for d, cnt, bs in [(65536, args.n_64k, 8), (131072, args.n_128k, 4), (262144, args.n_256k, 2)]:
        for N, pad in [(1, 1024), (16, 4096)]:
            L = d + pad
            specs.append(("dist", f"N={N} d={d} normal", N, d, L, cnt, "normal", df, bs))
            if d == 262144:
                specs.append(("dist", f"N={N} d={d} zero", N, d, L, cnt, "zero", df, bs))

    for N in [int(v) for v in args.mult_list.split(",") if v]:
        need = max(0, N - n_base)
        if need > len(keep):
            die(f"N={N} needs {need} mined words, only have {len(keep)}")
        builder = PoolFact(tok, keep[:need]) if need > 0 else df
        specs.append(("mult", f"N={N} d=8192 normal", N, 8192, 32768, args.n_mult, "normal", builder, 8))

    print(f"loaded ckpt={args.ckpt} md5={md5_file(args.ckpt)} cells={len(specs)}", flush=True)
    model, ck = load(args.ckpt)
    device = next(model.parameters()).device
    if "fixed_tau" in ck and ck["fixed_tau"] is not None:
        model.fixed_tau = ck["fixed_tau"].to(device).float()
    model.eval()
    cap = _cap(model)
    print(f"wb={model.wb} cap={cap} fixed_tau={model.fixed_tau.tolist()}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gate = OkGate(expected_cases=[s[1] for s in specs], cell_key=lambda k: k.split()[0], name="r8_extrap")
    all_rows = []
    summary = {}

    with torch.compiler.set_stance("force_eager"):
        print("===== A1 bite test =====", flush=True)
        bite_rows = df.rows(32768, 1, 4, 8192, args.seed)
        bite_test(model, bite_rows[0][0])
        print("R8_EXTRAP_A1_BITE_OK", flush=True)

        for kind, tag, N, d, L, cnt, arm, builder, bs in specs:
            try:
                rows = builder.rows(L, cnt, N, d, args.seed + 31 * L + N + d)
                install(arm)
                for _k in CALLS:
                    CALLS[_k] = 0
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                hits = wrong = absent = 0
                occ_max = 0
                ranks = []
                per_head_acc = [[], [], [], []]
                all_pairs = []
                want_cos = (kind == "mult")
                for s in range(0, len(rows), bs):
                    cr = rows[s:s + bs]
                    last_b, occ, cos_data = forward_tail_batch(model, cr, chunk=512, want_cos=want_cos)
                    occ_max = max(occ_max, occ if occ is not None else 0)
                    for j, (_ids, gold, places, present, needle) in enumerate(cr):
                        idx = s + j
                        pick, outcome, rank = eval_pick(last_b[j], places, present, gold)
                        if outcome == "hit":
                            hits += 1
                        elif outcome == "wrongfact":
                            wrong += 1
                        else:
                            absent += 1
                        ranks.append(rank)
                        if want_cos:
                            pm, ph = cos_data[j]
                            all_pairs.extend(pm)
                            for h in range(4):
                                per_head_acc[h].append(ph[h])
                        all_rows.append(dict(
                            kind=kind, tag=tag, N=N, d=d, L=L, arm=arm, row_idx=idx,
                            gold=gold, pick=pick, outcome=outcome, rank=rank, occ=occ,
                        ))
                dt = time.perf_counter() - t0
                if CALLS[arm] <= 0:
                    raise RuntimeError(f"arm {arm} never called on {tag}")
                vram_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
                tps = (len(rows) * L) / max(dt, 1e-6)
                rec = dict(
                    kind=kind, N=N, d=d, L=L, arm=arm, n=len(rows),
                    hits=hits, hit=hits / len(rows), wrongfact=wrong / len(rows), absent=absent / len(rows),
                    mean_rank=sum(ranks) / len(ranks), occ=occ_max,
                    peak_vram_mib=round(vram_mib, 1), tok_per_sec=round(tps, 0),
                    sec=round(dt, 1), calls=CALLS[arm],
                )
                if want_cos and all_pairs:
                    rec["ff_cos_mean"] = round(sum(all_pairs) / len(all_pairs), 4)
                    rec["ff_cos_heads"] = [round(sum(v) / len(v), 4) for v in per_head_acc]
                summary[tag] = rec
                cos_str = f" ff_cos={rec['ff_cos_mean']:+.4f} heads={rec['ff_cos_heads']}" if want_cos else ""
                print(f"  {tag:<22s} n={len(rows):<2d} hit={hits}/{len(rows)} ({rec['hit']:.3f}) "
                      f"wrong={rec['wrongfact']:.3f} absent={rec['absent']:.3f} "
                      f"rank={rec['mean_rank']:.2f} occ={occ_max}/{cap} "
                      f"vram={vram_mib:.0f}MiB tps={tps:,.0f} sec={dt:.1f}{cos_str}", flush=True)
                gate.ok(tag, rec)
            except Exception as exc:  # noqa: BLE001
                gate.err(tag, exc)

    gate.verify()
    if gate.n_err != 0 or gate.n_ok != len(specs):
        die(f"GATE_DIRTY r8_extrap n_ok={gate.n_ok} n_err={gate.n_err} expected={len(specs)}")
    print(f"GATE_CLEAN [r8_extrap] n_ok={gate.n_ok} n_err={gate.n_err}", flush=True)

    with out_path.open("w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    print(f"WROTE {out_path} rows={len(all_rows)}", flush=True)
    print("R8_EXTRAP_SUMMARY=" + json.dumps(summary), flush=True)
    print("R8_EXTRAP_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
