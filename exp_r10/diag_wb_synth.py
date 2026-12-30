#!/usr/bin/env python3
"""exp_r10/diag_wb_synth.py — Decisive diagnosis: is the Gate-1 synthetic collapse caused by
wb=16 bank capacity (1024-token coverage) or by Stage 1B `ret` training wrecking the read?

Evaluates r10_s1a_pass.pt (Stage 1A, awards NO ret training) and r10_g1_armA_step200.pt
on synthetic N=16@8k / N=4@24k / N=16@24k at BOTH wb=16 and wb=128, prio_decay=0.9999.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
for _d in (ROOT / "exp_r10", ROOT / "scripts" / "overnight", ROOT / "scripts" / "cam_phase6", ROOT / "models", ROOT):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import camrec  # noqa: E402
from cam_write_r10_bwd import triton_cam_write_g30 as w9999  # noqa: E402
from distprobe import DistFact  # noqa: E402

DATA = ROOT / "data_8k"


@torch.no_grad()
def screen(model, df, N, d, n=32, seed=2411):
    rows = df.rows(32768, n, N, d, seed + N * 19 + d)
    hits = wrong = absent = 0
    for st in range(0, len(rows), 8):
        chunk = rows[st:st + 8]
        x = torch.as_tensor([r[0] for r in chunk], dtype=torch.long, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = model.compute_tail(x, rows=1)
        out = lg[:, -1].float()
        for j, (_ids, gold, places, present, _nm) in enumerate(chunk):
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
        model._carry_h = model._carry_ok = None
    return dict(n=n, hits=hits, hit=round(hits / n, 4), wrong=round(wrong / n, 4),
                absent=round(absent / n, 4))


def main():
    camrec.triton_cam_write_g30 = w9999
    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    df = DistFact(tok)
    out = {}
    ckpts = [
        ("raw_g30_2b", "exp_2b/ckpts/g30_2b.pt"),
        ("s1a_pass", "exp_r10/ckpts/r10_s1a_pass.pt"),
        ("g1_armA_200", "exp_r10/ckpts/r10_g1_armA_step200.pt"),
        ("g1_armB_200", "exp_r10/ckpts/r10_g1_armB_step200.pt"),
    ]
    with torch.compiler.set_stance("force_eager"):
        for name, path in ckpts:
            if not Path(path).exists():
                print(f"SKIP {name} (missing)", flush=True)
                continue
            ck = torch.load(path, map_location="cpu", weights_only=False)
            for wb in (16, 128):
                t0 = time.perf_counter()
                m = camrec.RecCam(wb=wb, vocab_ptr=False, theta_admit=0.0, anchor=0, key_at_name=0)
                m.load_state_dict(ck.get("model", ck), strict=False)
                m = m.to("cuda").eval()
                m.CHUNK = 512
                cells = {}
                for N, d in [(16, 8192), (4, 24576), (16, 24576)]:
                    cells[f"N={N} d={d}"] = screen(m, df, N, d)
                k = f"{name}_wb{wb}"
                out[k] = cells
                line = " | ".join(f"{kk}: {vv['hits']}/32" for kk, vv in cells.items())
                print(f"{k:<22s} {line}  sec={time.perf_counter()-t0:.0f}", flush=True)
                del m
                torch.cuda.empty_cache()
    Path("exp_r10/results_diag_wb_synth.json").write_text(json.dumps(out, indent=2))
    print("DIAG_WB_SYNTH_OK", flush=True)


if __name__ == "__main__":
    main()
