#!/usr/bin/env python3
"""exp_r10/eval_arm2_full.py — eval-only certification of an existing checkpoint.

Job `8024` proved `prio_decay` alone flips `g30_2b_v2_arm2` at `N=16 d=24576` from
3/64 (pd=0.999) to 61/64 (pd=0.9999), while it destroys `N=16 d=8192`
(59/64 -> 0/64). So the 24k cliff was an eviction-decay artifact, not a model
defect. What has never been measured for `v2_arm2` is the price: Track A Val-Dev
NLL and `recall.py`. This script measures it, eval-only, no training.

Modes
  full : Track A 64-doc NLL + recall.py + syn cells + prio_decay sweep on N=16@8k
  long : N=1,16 @ d=262144 (+ N=4,8 @ 24576) at a chosen prio_decay
  all  : both

NEVER opens, reads, stats, or evaluates data_8k/test.bin.
NEVER trains; all params frozen, no optimizer is constructed.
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
for _d in (ROOT / "exp_r10", ROOT / "scripts" / "overnight",
           ROOT / "scripts" / "cam_phase6", ROOT / "models", ROOT):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import camrec  # noqa: E402
import recall  # noqa: E402
from cam_ops_r10 import cam_write_r10_eval  # noqa: E402
from distprobe import DistFact  # noqa: E402
from okgate import OkGate  # noqa: E402

DATA = ROOT / "data_8k"
BINS = [(0, 256), (256, 1024), (1024, 4096), (4096, 8192), (8192, 16384), (16384, 32768)]
WANT_RECALL = ["neutral_L1024", "neutral_L4096", "neutral_L8192", "correction_L914"]
REF_OVERALL = 2.9966
REF_16K32K = 2.9098

GATES = []


def die(msg, code=3):
    print(msg, flush=True)
    sys.exit(code)


def md5_file(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def set_prio_decay(prio_decay):
    def fast_write(*a, **kw):
        return cam_write_r10_eval(*a, prio_decay=prio_decay, **kw)
    camrec.triton_cam_write_g30 = fast_write


def load_val_docs(max_docs=64):
    val = np.fromfile(DATA / "val.bin", dtype="<u2")
    eos = np.flatnonzero(val == 0)
    docs = []
    for i in range(len(eos) - 1):
        a, b = int(eos[i]), int(eos[i + 1])
        if b - a >= 4096:
            docs.append(val[a:b])
        if len(docs) >= max_docs:
            break
    return docs


def _reset(model):
    model.sel_logit = model.sel_elig = model.probe = None
    model._wc, model._rc = [], {}
    model._carry_h = model._carry_ok = None


@torch.no_grad()
def eval_nll(model, docs64):
    model.eval()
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
            loss = F.cross_entropy(lg[0, :n].float(), seq[start + 1:end + 1],
                                   reduction="none").double().cpu().numpy()
            pos = np.arange(start, end)
            for bi, (lo, hi) in enumerate(BINS):
                mk = (pos >= lo) & (pos < hi)
                if mk.any():
                    S[bi] += loss[mk].sum()
                    C[bi] += int(mk.sum())
        model._wc, model._rc = [], {}
        model._carry_h = model._carry_ok = None
    model.reader_hook = None
    out = dict(
        overall=round(float(S.sum() / C.sum()), 4),
        bin_4k_8k=round(float(S[3] / C[3]), 4),
        bin_16k_32k=round(float(S[5] / C[5]), 4),
        mean_p_sink=round(ps_s / max(1, ps_c), 4),
        sec=round(time.perf_counter() - t0, 1),
    )
    out["delta_overall"] = round(out["overall"] - REF_OVERALL, 4)
    out["delta_16k_32k"] = round(out["bin_16k_32k"] - REF_16K32K, 4)
    print(f"  NLL ov={out['overall']:.4f} (d={out['delta_overall']:+.4f}) "
          f"4k-8k={out['bin_4k_8k']:.4f} 16k-32k={out['bin_16k_32k']:.4f} "
          f"(d={out['delta_16k_32k']:+.4f}) p_sink={out['mean_p_sink']:.4f} "
          f"sec={out['sec']:.0f}", flush=True)
    return out


@torch.no_grad()
def eval_recall(model, tok, count=32):
    model.eval()
    rec = {}
    ps_s, ps_c = 0.0, 0

    def sink_hook(j, idx, p, vis):
        nonlocal ps_s, ps_c
        ps = (1.0 - p.float().sum(dim=-1)).clamp(0.0, 1.0)
        ps_s += float(ps.sum())
        ps_c += int(ps.numel())

    for lbl, rows in recall.conditions(tok, count=count):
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
            _reset(model)
        model.reader_hook = None
        sc = recall.scores(gaps)
        rec[lbl] = dict(margin=round(float(sc["margin"]), 4), both=int(sc["both"]),
                        pairs=int(sc["pairs"]), p_sink=round(ps_s / max(1, ps_c), 4))
        print(f"  RECALL {lbl:<18s} {rec[lbl]['both']:>2d}/{rec[lbl]['pairs']} "
              f"margin={rec[lbl]['margin']:+.4f} p_sink={rec[lbl]['p_sink']:.4f}", flush=True)
    return rec


@torch.no_grad()
def screen(model, df, N, d, count=32, batch=8, length=32768, seed_base=2411):
    """`eval_gate1`'s seed formula (`2411 + N*19 + d`) so cells compare to Gate 1."""
    rows = df.rows(length, count, N, d, seed_base + N * 19 + d)
    hits = wrong = absent = 0
    for st in range(0, len(rows), batch):
        chunk = rows[st:st + batch]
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
        _reset(model)
    n = len(rows)
    return dict(n=n, hits=hits, hit=round(hits / n, 4), wrong=round(wrong / n, 4),
                absent=round(absent / n, 4))


def main():
    # `--broken` must be caught BEFORE argparse, or the unknown-arg exit(2) masks
    # the contract's required exit 3.
    if "--broken" in sys.argv:
        gate = OkGate(["canary"], name="eval_arm2_full")
        gate.err("canary", RuntimeError("intentional --broken self-test (expect exit 3)"))
        gate.verify()
        die("EVAL_ARM2_DIRTY okgate did not fire on --broken", 3)
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=False, default="exp_2b/ckpts/g30_2b_v2_arm2.pt")
    ap.add_argument("--tag", default="v2_arm2")
    ap.add_argument("--mode", choices=("full", "long", "all"), default="full")
    ap.add_argument("--pd", type=float, default=0.9999)
    ap.add_argument("--docs", type=int, default=64)
    ap.add_argument("--recall-count", type=int, default=32)
    ap.add_argument("--batch-long", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    df = DistFact(tok)
    md5 = md5_file(a.ckpt)
    print(f"EVAL_ARM2 tag={a.tag} ckpt={a.ckpt} md5={md5} mode={a.mode} pd={a.pd}", flush=True)

    res = {"tag": a.tag, "ckpt": a.ckpt, "md5": md5, "mode": a.mode, "pd": a.pd}
    docs64 = load_val_docs(a.docs) if a.mode in ("full", "all") else None
    if docs64 is not None:
        print(f"val docs={len(docs64)} (eval-only)", flush=True)

    cells_full = [(16, 8192), (4, 24576), (16, 24576)]
    cells_long = [(1, 262144), (16, 262144), (4, 24576), (8, 24576)]
    pd_sweep = [0.999, 0.9995, 0.9999, 0.99995]

    with torch.compiler.set_stance("force_eager"):
        # ---- pass 1: primary prio_decay, everything measured ----
        set_prio_decay(a.pd)
        model, meta = camrec.load(a.ckpt, "cuda")
        model.CHUNK = 512
        model.eval()
        res["ckpt_meta"] = {k: meta.get(k) for k in
                            ("key_at_name", "wb", "name_tok", "prio_decay",
                             "theta_admit", "anchor")}
        print(f"  ckpt meta katn={meta.get('key_at_name')} wb={meta.get('wb')}", flush=True)

        if a.mode in ("full", "all"):
            print("\n-- Track A 64-doc Val-Dev NLL --", flush=True)
            res["nll"] = eval_nll(model, docs64)
            print("\n-- recall.py --", flush=True)
            res["recall"] = eval_recall(model, tok, a.recall_count)
            print("\n-- synthetic (Gate-1 seed formula) --", flush=True)
            syn = {}
            for N, d in cells_full:
                t0 = time.perf_counter()
                r = screen(model, df, N, d)
                syn[f"N={N} d={d}"] = r
                print(f"  SYN {f'N={N} d={d}':<14s} hit={r['hits']}/{r['n']} "
                      f"({r['hit']:.3f}) wrg={r['wrong']:.3f} abs={r['absent']:.3f} "
                      f"sec={time.perf_counter()-t0:.0f}", flush=True)
            res["synthetic"] = syn

        if a.mode in ("long", "all"):
            print(f"\n-- long / sweep @ pd={a.pd} --", flush=True)
            lng = {}
            for N, d in cells_long:
                if N > len(df.places):
                    print(f"  SKIP N={N} d={d} (only {len(df.places)} places)", flush=True)
                    continue
                t0 = time.perf_counter()
                # `DistFact.rows` needs length > dist + WB*nfacts of lead room.
                r = screen(model, df, N, d, count=16, batch=a.batch_long,
                           length=d + 8192)
                lng[f"N={N} d={d}"] = r
                print(f"  LONG {f'N={N} d={d}':<16s} hit={r['hits']}/{r['n']} "
                      f"({r['hit']:.3f}) wrg={r['wrong']:.3f} abs={r['absent']:.3f} "
                      f"sec={time.perf_counter()-t0:.0f}", flush=True)
            res["long"] = lng

        if a.mode in ("full", "all"):
            print("\n-- prio_decay sweep, N=16 d=8192 and N=16 d=24576 --", flush=True)
            sweep = {}
            for pd in pd_sweep:
                set_prio_decay(pd)
                for N, d in [(16, 8192), (16, 24576)]:
                    r = screen(model, df, N, d)
                    sweep[f"pd={pd}|N={N} d={d}"] = r
                    print(f"  SWEEP {f'pd={pd} N={N} d={d}':<28s} hit={r['hits']}/{r['n']} "
                          f"({r['hit']:.3f}) wrg={r['wrong']:.3f} abs={r['absent']:.3f}",
                          flush=True)
            res["pd_sweep"] = sweep

        del model
        torch.cuda.empty_cache()

    out = a.out or f"exp_r10/results_eval_{a.tag}_{a.mode}.json"
    Path(out).write_text(json.dumps(res, indent=2))

    if "nll" in res:
        n, rc = res["nll"], res.get("recall", {})
        GATES.append(("overall<=3.010", n["overall"] <= 3.010, n["overall"]))
        GATES.append(("16k-32k<=2.930", n["bin_16k_32k"] <= 2.930, n["bin_16k_32k"]))
        if "neutral_L1024" in rc:
            GATES.append(("L1024 margin>=0.40", rc["neutral_L1024"]["margin"] >= 0.40,
                          rc["neutral_L1024"]["margin"]))

    gate = OkGate([n for n, _ok, _v in GATES], name="eval_arm2_full")
    for name, ok, val in GATES:
        print(f"  GATE {name:<20s} {val:+.4f} {'PASS' if ok else 'FAIL'}", flush=True)
        if ok:
            gate.ok(name, val)
        else:
            gate.err(name, AssertionError(f"{name} failed: {val}"))
    gate.verify()
    print(f"EVAL_ARM2_OK tag={a.tag} out={out} md5={md5} "
          f"gates {sum(1 for _n, o, _v in GATES if o)}/{len(GATES)} pass", flush=True)


if __name__ == "__main__":
    main()
