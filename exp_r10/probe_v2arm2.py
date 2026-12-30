#!/usr/bin/env python3
"""exp_r10/probe_v2arm2.py — CONTROL for the Stage-1B synthetic screen.

`exp_r7/s2.py::screen_n64` reported `g30_2b_v2_arm2` at `N=16 d=8192` = 60/64 (93.8%).
`exp_r10/diag_wb_synth.py` scores the same cell for raw `g30_2b.pt` at 0/32 and for
`s1a_pass` / `g1_armA_200` at 1/32. Before trusting either number we must prove the
harness reproduces the published 60/64 on the IDENTICAL rows (`screen_n64`'s seed
formula `2411 + 31*32768 + N + d`) and with the matching `key_at_name`.

If `v2_arm2` reproduces ~60/64 here while raw `g30_2b` stays near 0/32, then:
  * the harness is sound,
  * the Gate-1 synthetic collapse is a genuine "no Arm-2 hinge yet" result,
  * and Arm 2 (fp32 `hinge_cos` key separation) is the load-bearing fix, not `wb`.

NEVER opens, reads, stats, or evaluates data_8k/test.bin.
"""
import json
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
for _d in (ROOT / "exp_r10", ROOT / "scripts" / "overnight",
           ROOT / "scripts" / "cam_phase6", ROOT / "models", ROOT):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import camrec  # noqa: E402
from cam_ops_r10 import cam_write_r10_eval  # noqa: E402
from distprobe import DistFact  # noqa: E402

DATA = ROOT / "data_8k"
L = 32768


def die(msg, code=3):
    print(msg, flush=True)
    sys.exit(code)


def set_prio_decay(prio_decay):
    """Route camrec's writer through the eval-only writer at a chosen decay."""
    def fast_write(*a, **kw):
        return cam_write_r10_eval(*a, prio_decay=prio_decay, **kw)
    camrec.triton_cam_write_g30 = fast_write


@torch.no_grad()
def screen(model, df, N, d, count=64, seed=2411, batch=8):
    """Identical rows and scoring to exp_r7/s2.py::screen_n64."""
    rows = df.rows(L, count, N, d, seed + 31 * L + N + d)
    hits = wrong = absent = 0
    ranks = []
    for st in range(0, len(rows), batch):
        chunk = rows[st:st + batch]
        x = torch.as_tensor([r[0] for r in chunk], dtype=torch.long, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = model.compute_tail(x, rows=1)
        out = lg[:, -1].float()
        for j, (_ids, gold, places, present, _needle) in enumerate(chunk):
            # `places`/`present` are plain Python lists here, not tensors.
            pl = out[j][places]
            order = torch.argsort(pl, descending=True)
            pick = int(places[int(order[0])])
            gi = places.index(gold)
            rank = int((order == gi).nonzero()[0][0]) + 1
            ranks.append(rank)
            if pick == gold:
                hits += 1
            elif pick in present:
                wrong += 1
            else:
                absent += 1
        model.sel_logit = model.sel_elig = model.probe = None
        model._wc, model._rc = [], {}
        model._carry_h = model._carry_ok = None
    n = len(rows)
    return dict(n=n, hits=hits, hit=round(hits / n, 4), wrong=round(wrong / n, 4),
                absent=round(absent / n, 4),
                mean_rank=round(sum(ranks) / max(1, len(ranks)), 2))


def main():
    if "--broken" in sys.argv:
        die("PROBE_V2ARM2_DIRTY intentional --broken self-test (expect exit 3)")
    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    df = DistFact(tok)
    out = {}
    ckpts = [
        ("raw_g30_2b", "exp_2b/ckpts/g30_2b.pt"),
        ("v2_arm2", "exp_2b/ckpts/g30_2b_v2_arm2.pt"),
    ]
    cells = [(16, 8192, 0.999), (16, 8192, 0.9999), (16, 24576, 0.9999)]
    with torch.compiler.set_stance("force_eager"):
        for name, path in ckpts:
            if not Path(path).exists():
                print(f"SKIP {name} (missing)", flush=True)
                continue
            for N, d, pd in cells:
                t0 = time.perf_counter()
                set_prio_decay(pd)
                m, meta = camrec.load(path, "cuda")
                m.CHUNK = 512
                m.eval()
                r = screen(m, df, N, d)
                key = f"{name}|N={N} d={d}|pd={pd}"
                out[key] = dict(r, ckpt=path,
                                ckpt_key_at_name=meta.get("key_at_name"),
                                ckpt_name_tok=meta.get("name_tok"),
                                ckpt_wb=meta.get("wb"))
                print(f"{key:<40s} hit={r['hits']}/{r['n']} ({r['hit']:.3f}) "
                      f"wrg={r['wrong']:.3f} abs={r['absent']:.3f} rank={r['mean_rank']:.2f} "
                      f"katn={meta.get('key_at_name')} wb={meta.get('wb')} sec={time.perf_counter()-t0:.0f}",
                      flush=True)
                del m
                torch.cuda.empty_cache()
    Path("exp_r10/results_probe_v2arm2.json").write_text(json.dumps(out, indent=2))
    print("PROBE_V2ARM2_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
