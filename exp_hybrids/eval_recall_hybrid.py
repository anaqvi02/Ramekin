#!/usr/bin/env python3
"""exp_hybrids/eval_recall_hybrid.py — Exact Track A recall + NLL eval using recall.conditions/scores."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _d in (HERE, ROOT / "models", ROOT, ROOT / "scripts" / "overnight", ROOT / "scripts" / "cam_phase6"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import recall  # noqa: E402
from hybrid_models import build_hybrid  # noqa: E402

WANT_RECALL = ["neutral_L1024", "neutral_L4096", "neutral_L8192", "correction_L914"]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-dir", default=str(ROOT / "data_8k"))
    ap.add_argument("--chunk", type=int, default=256)
    args = ap.parse_args()

    t0 = time.time()
    tok = Tokenizer.from_file(str(Path(args.data_dir) / "tokenizer.json"))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_hybrid(args.arch, "cuda").eval()
    model.load_state_dict(ck["model"], strict=True)

    rec = {}
    for lbl, rows in recall.conditions(tok, count=32):
        if lbl not in WANT_RECALL:
            continue
        gaps = []
        bs = 8
        for st in range(0, len(rows), bs):
            batch = rows[st:st + bs]
            x = torch.tensor([r[0] for r in batch], dtype=torch.long, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = model.logits(x, None, chunk=args.chunk)
            pick = torch.tensor([[r[1], r[2]] for r in batch], device="cuda")
            v = lg[:, -1].float().gather(-1, pick)
            gaps.extend((v[:, 0] - v[:, 1]).cpu().tolist())
        sc = recall.scores(gaps)
        rec[lbl] = dict(
            margin=float(sc["margin"]), both=int(sc["both"]),
            pairs=int(sc["pairs"]), correct=int(sc["correct"]), total=int(sc["total"]),
        )
        print(f"  RECALL {args.arch:<12s} {lbl:<18s} margin={sc['margin']:+.4f} both={sc['both']}/32", flush=True)

    out_p = Path(args.out)
    existing = json.loads(out_p.read_text()) if out_p.exists() else {}
    existing["recall"] = rec
    existing["recall_sec"] = round(time.time() - t0, 1)
    out_p.write_text(json.dumps(existing, indent=2))
    print(f"EVAL_RECALL_HYBRID_OK {out_p} sec={time.time()-t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
