#!/usr/bin/env python3
"""exp_r10/attrib_katn.py — attribute the 92.2% vs 7.8% gap at N=16 d=8192.

Job `8024` measured, at `N=16 d=8192 pd=0.999`, count=64:

    raw  exp_2b/ckpts/g30_2b.pt            5/64  (7.8%)   katn=0, wb=16
    v2   exp_2b/ckpts/g30_2b_v2_arm2.pt   59/64 (92.2%)   katn=1, wb=128

Two changes differ between those checkpoints and no instrument ever separated
them: (a) the fp32 `hinge_cos` Arm-2 key separation, (b) `key_at_name=1` with
`wb=128`. Every `exp_r10` screen hardcodes `key_at_name=0, wb=16`, so a
checkpoint's OWN `key_at_name` was never once exercised by our own harness.

`wb` is baked into the CAM projections and cannot be toggled without resizing
weights. `key_at_name` adds NO parameters (it is a hard gather on the key
source), so it CAN be toggled in both directions on a loaded model. That gives a
within-checkpoint toggle:

    raw  katn=0 (native)      raw  katn=1 (forced on)
    v2   katn=1 (native)      v2   katn=0 (forced off)

`wb` stays confounded between the two checkpoints; a positive result here is
therefore "katn accounts for the gap", a null result is "katn is inert and
Arm 2 (and/or wb) carries it".

PRE-REGISTERED read-out rule, fixed before the run so it cannot be rationalised
after the fact (all at N=16 d=8192 pd=0.999, count=64):
  * raw+katn=1 >= 40/64 AND v2+katn=0 <= 20/64  -> `key_at_name` is load-bearing
    on its own; the `katn=0, wb=16` hardcode in every exp_r10 screen crippled
    the Gate-1 synthetic read.
  * both toggles move the cell by < 10/64        -> `key_at_name` is inert and
    Arm 2 (and/or wb) carries the gain; the hardcode is harmless for screening
    but the two checkpoints are NOT the same architecture family at read time.
  * anything else                                -> mixed; report the four
    cells and refuse to attribute.

Secondary cells (pd=0.9999 @ 8k, and N=16 @ 24576 pd=0.9999) are diagnostic
only: pd=0.9999 is the decay that rescues 24k and destroys 8k, so the katn
toggle is re-measured under both decays to show the attribution is not a
pd-specific accident.

NEVER opens, reads, stats, or evaluates data_8k/test.bin.
NEVER trains; no optimizer is constructed, all params stay frozen.
"""
import hashlib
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
from okgate import OkGate  # noqa: E402

DATA = ROOT / "data_8k"
L = 32768
CKPTS = [("raw", "exp_2b/ckpts/g30_2b.pt"),
         ("v2", "exp_2b/ckpts/g30_2b_v2_arm2.pt")]
# (N, d, prio_decay, count). count=64 on the two decision cells so they compare
# directly against 8024's 59/64 and 5/64; 32 elsewhere.
CELLS = [(16, 8192, 0.999, 64), (16, 8192, 0.9999, 32), (16, 24576, 0.9999, 32)]
KATNS = [0, 1]
OUT_JSON = ROOT / "exp_r10" / "results_attrib_katn.json"


def die(msg, code=3):
    print(msg, flush=True)
    sys.exit(code)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def set_prio_decay(prio_decay):
    """Route camrec's writer through the eval-only writer at a chosen decay."""
    def fast_write(*a, **kw):
        return cam_write_r10_eval(*a, prio_decay=prio_decay, **kw)
    camrec.triton_cam_write_g30 = fast_write


def force_katn(model, katn, name_tok):
    """Toggle `key_at_name` on an already-loaded model.

    No parameter changes shape, so this is legal on any checkpoint. Forced ON
    borrows `name_tok` from `v2_arm2` (the only checkpoint that ships a list);
    that is the set the Arm-2 run actually used, so it is the fair set to hand a
    checkpoint that never had one.
    """
    model.key_at_name = int(katn)
    if katn:
        if not name_tok:
            die("ATTRIB_KATN_DIRTY forced katn=1 without a name_tok list")
        model.set_name_tokens(name_tok)
        if model._name_tok is None:
            die("ATTRIB_KATN_DIRTY set_name_tokens refused the list")
    else:
        model._name_tok = None
    return model


def reset_state(model):
    model.sel_logit = model.sel_elig = model.probe = None
    model._wc, model._rc = [], {}
    model._carry_h = model._carry_ok = None
    model._prev = model._prev_ok = None
    model._ids, model._off = None, 0


@torch.no_grad()
def screen(model, df, N, d, count, seed=2411, batch=8):
    """Identical rows and scoring to exp_r7/s2.py::screen_n64 / probe_v2arm2."""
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
        reset_state(model)
    n = len(rows)
    return dict(n=n, hits=hits, hit=round(hits / n, 4),
                wrong=round(wrong / n, 4), absent=round(absent / n, 4),
                mean_rank=round(sum(ranks) / max(1, len(ranks)), 2))


def main():
    if "--broken" in sys.argv:
        gate = OkGate(["canary"], name="attrib_katn")
        gate.err("canary", RuntimeError("intentional --broken self-test (expect exit 3)"))
        gate.verify()
        die("ATTRIB_KATN_DIRTY unreachable")

    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    df = DistFact(tok)

    # v2_arm2 ships the name-token set; read it once, without a GPU forward.
    _m, meta_v2 = camrec.load(str(ROOT / CKPTS[1][1]), "cpu")
    NAME_TOK = meta_v2.get("name_tok")
    del _m
    if not NAME_TOK:
        die("ATTRIB_KATN_DIRTY v2_arm2 carries no name_tok")
    print(f"name_tok n={len(NAME_TOK)} {NAME_TOK}", flush=True)

    cases = [f"{tag}|katn={k}|N={N} d={d}|pd={pd}"
             for tag, _p in CKPTS for k in KATNS for (N, d, pd, _c) in CELLS]
    gate = OkGate(cases, name="attrib_katn")
    out = {}

    with torch.compiler.set_stance("force_eager"):
        for tag, rel in CKPTS:
            path = ROOT / rel
            if not path.exists():
                die(f"ATTRIB_KATN_DIRTY missing checkpoint {rel}")
            sums = md5(path)
            for katn in KATNS:
                for (N, d, pd, count) in CELLS:
                    key = f"{tag}|katn={katn}|N={N} d={d}|pd={pd}"
                    t0 = time.perf_counter()
                    set_prio_decay(pd)
                    m, meta = camrec.load(str(path), "cuda")
                    m.CHUNK = 512
                    m.eval()
                    try:
                        force_katn(m, katn, NAME_TOK)
                        native = int(meta.get("key_at_name") or 0)
                        if katn != native:
                            print(f"  [toggle] {tag} katn {native} -> {katn}", flush=True)
                        r = screen(m, df, N, d, count)
                    except Exception as exc:  # noqa: BLE001
                        gate.err(key, exc)
                        print(f"{key:<44s} ERROR {type(exc).__name__}: {exc}", flush=True)
                        del m
                        torch.cuda.empty_cache()
                        continue
                    val = dict(r, tag=tag, ckpt=str(path), ckpt_md5=sums,
                               katn=katn, ckpt_native_katn=meta.get("key_at_name"),
                               ckpt_wb=meta.get("wb"), pd=pd,
                               sec=round(time.perf_counter() - t0, 1))
                    out[key] = val
                    gate.ok(key, val)
                    print(f"{key:<44s} hit={r['hits']}/{r['n']} ({r['hit']:.3f}) "
                          f"wrg={r['wrong']:.3f} abs={r['absent']:.3f} "
                          f"rank={r['mean_rank']:.2f} wb={meta.get('wb')} "
                          f"sec={val['sec']:.0f}", flush=True)
                    del m
                    torch.cuda.empty_cache()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))

    # Pre-registered attribution call, computed from the two decision cells only.
    a = out.get("raw|katn=1|N=16 d=8192|pd=0.999", {})
    b = out.get("v2|katn=0|N=16 d=8192|pd=0.999", {})
    a0 = out.get("raw|katn=0|N=16 d=8192|pd=0.999", {})
    b1 = out.get("v2|katn=1|N=16 d=8192|pd=0.999", {})
    if all(x for x in (a, b, a0, b1)):
        d_raw = a["hits"] - a0["hits"]
        d_v2 = b["hits"] - b1["hits"]
        print("\n-- attribution @ N=16 d=8192 pd=0.999, count=64 --", flush=True)
        print(f"  raw  katn0 {a0['hits']}/64  katn1 {a['hits']}/64   d={d_raw:+d}", flush=True)
        print(f"  v2   katn1 {b1['hits']}/64  katn0 {b['hits']}/64   d={d_v2:+d}", flush=True)
        if a["hits"] >= 40 and b["hits"] <= 20:
            verdict = "KATN_LOAD_BEARING"
        elif abs(d_raw) < 10 and abs(d_v2) < 10:
            verdict = "KATN_INERT"
        else:
            verdict = "MIXED"
        print(f"  VERDICT {verdict}", flush=True)
        (ROOT / "exp_r10" / "results_attrib_katn_verdict.json").write_text(
            json.dumps(dict(verdict=verdict, raw_katn0=a0["hits"], raw_katn1=a["hits"],
                            v2_katn1=b1["hits"], v2_katn0=b["hits"],
                            d_raw=d_raw, d_v2=d_v2), indent=2))

    gate.verify()
    print("ATTRIB_KATN_OK", flush=True)


if __name__ == "__main__":
    main()
