#!/bin/bash
#SBATCH --job-name=p2_2b_v2
#SBATCH --partition=gpu-gen
#SBATCH --qos=qos_rtx6000_max
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=scripts/overnight/p2_2b_v2-%j.out
#SBATCH --error=scripts/overnight/p2_2b_v2-%j.err

set -uo pipefail
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
export PYTHONPATH="$PWD/models:$PWD/scripts:$PWD/scripts/overnight:$PWD/scripts/cam_phase6:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export TORCHDYNAMO_DISABLE=1
export TRITON_CACHE_DIR=/work/ah2naqvi/caldera/.cache/triton_p2
export TORCHINDUCTOR_CACHE_DIR=/work/ah2naqvi/caldera/.cache/inductor_p2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=../env/py312-cu128/bin/python

date
hostname
echo "NODELIST=${SLURM_NODELIST:-unknown}"
INIT=exp_2b/ckpts/g30_2b.pt
CAMREG=exp_2b/ckpts/camreg_2b_v2_last.pt
ARM2=exp_2b/ckpts/g30_2b_v2_arm2.pt
echo "INIT md5=$(md5sum $INIT | cut -d" " -f1)"

echo "===== STAGE 1: camreg_2b_v2_last (--phase both: steps=200 write-gate + ret-steps=1200 reader) ====="
$PY -u scripts/overnight/camrec.py --init "$INIT"   --multifact 1,2,4,8 --fact-lengths 2048,4096,8192 --per-length 512   --phase both --steps 200 --ret-steps 1200 --batch 8   --w-nat 1.0 --nat-len 1024 --w-decor 0.0   --fresh-rows --eval-count 16 --eval-pos ""   --key-at-name --name-token last --out "$CAMREG"   --anchor 0 --anchor-g0 0.0
echo "CAMREG_V2 EXIT $?"
echo "CAMREG_V2 md5=$(md5sum $CAMREG | cut -d" " -f1)"

$PY -u -c "import torch; sd=torch.load("$CAMREG", map_location="cpu", weights_only=False); sd=sd.get("model",sd); print("POST_CAMREG_V2 sal_b=", round(sd["cam.salience_proj.bias"].item(),3), "sal_wn=", round(float(sd["cam.salience_proj.weight"].float().norm()),3), "read_scales=", [round(x,3) for x in sd["cam.read_scales"].tolist()])"

echo "===== STAGE 2: Arm 2 (600 steps, N=16, hinge_cos lambda=0.10 margin=0.30, detach_sel=True) ====="
$PY -u exp_r7/s2.py --ckpt "$CAMREG" --arm 2 --out "$ARM2"   --steps 600 --batch 4 --lr 1e-4 --lengths 4096,8192 --per-length 64   --facts 16 --hinge-lambda 0.10 --hinge-margin 0.30 --hinge-warmup 150 --screen-count 64
echo "ARM2_V2 EXIT $?"
echo "ARM2_V2 md5=$(md5sum $ARM2 | cut -d" " -f1)"

echo "===== STAGE 3: Certified Natural-Text Recall + NLL on camreg_2b_v2_last & g30_2b_v2_arm2 ====="
$PY -u - <<'PYEOF'
import json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path[:0] = ["models", "scripts", "scripts/overnight", "scripts/cam_phase6", "."]
import recall
from camrec import RecCam
from okgate import OkGate

DATA = Path("data_8k")
BINS = [(0, 256), (256, 1024), (1024, 4096), (4096, 8192), (8192, 16384), (16384, 32768)]
WANT = ["neutral_L1024", "neutral_L4096", "neutral_L8192", "correction_L914"]
val = np.fromfile(DATA / "val.bin", dtype="<u2")
eos = np.flatnonzero(val == 0)
docs = []
for i in range(len(eos) - 1):
    a, b = int(eos[i]), int(eos[i + 1])
    if b - a - 1 >= 8192:
        docs.append(val[a:b])
    if len(docs) >= 64:
        break
tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))

class SinkProbe:
    def __init__(self): self.s = 0.0; self.c = 0
    def reset(self): self.s = 0.0; self.c = 0
    def __call__(self, j, idx, p, vis):
        ps = (1.0 - p.float().sum(dim=-1)).clamp(0.0, 1.0)
        self.s += float(ps.sum()); self.c += int(ps.numel())
    @property
    def mean(self): return (self.s / self.c) if self.c else None

for label, ckpt in [("camreg_2b_v2_last", "exp_2b/ckpts/camreg_2b_v2_last.pt"), ("g30_2b_v2_arm2", "exp_2b/ckpts/g30_2b_v2_arm2.pt")]:
    print(f"\n--- EVAL {label} ({ckpt}) ---", flush=True)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = RecCam(wb=16, vocab_ptr=False, theta_admit=0.0, anchor=0, key_at_name=0)
    m.load_state_dict(ck.get("model", ck), strict=False)
    m = m.to("cuda").eval()
    m.CHUNK = 512
    gate = OkGate(expected_cases=["nll", "recall"], cell_key=lambda k: k, name=label)
    res = {"model": label, "ckpt": ckpt}
    with torch.no_grad(), torch.compiler.set_stance("force_eager"):
        t0 = time.perf_counter()
        S = np.zeros(len(BINS), dtype=np.float64); C = np.zeros(len(BINS), dtype=np.int64)
        psinks = []; sink = SinkProbe()
        for doc in docs:
            ml = min(len(doc), 32769)
            seq = torch.from_numpy(doc[:ml].astype(np.int64)).cuda()
            n_tgt = ml - 1; state = None
            sink.reset(); m.reader_hook = sink; m._wc, m._rc = [], {}; m._carry_h = None; m._carry_ok = None
            for start in range(0, n_tgt, 512):
                end = min(start + 512, n_tgt); n = end - start
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg, state = m._tail(seq[start:end][None].contiguous(), rows=n, state=state)
                loss = F.cross_entropy(lg[0, :n].float(), seq[start+1:end+1], reduction="none").double().cpu().numpy()
                pos = np.arange(start, end)
                for bi, (lo, hi) in enumerate(BINS):
                    mk = (pos >= lo) & (pos < hi)
                    if mk.any(): S[bi] += loss[mk].sum(); C[bi] += int(mk.sum())
            if sink.mean is not None: psinks.append(sink.mean)
            m.reader_hook = None; m._wc, m._rc = [], {}; m._carry_h = None; m._carry_ok = None
        res["nll"] = dict(overall=float(S.sum()/C.sum()), bin_4k_8k=float(S[3]/C[3]), bin_16k_32k=float(S[5]/C[5]), mean_p_sink=sum(psinks)/len(psinks), sec=round(time.perf_counter()-t0, 1))
        print(f"  NLL overall={res["nll"]["overall"]:.4f} 4k-8k={res["nll"]["bin_4k_8k"]:.4f} 16k-32k={res["nll"]["bin_16k_32k"]:.4f} p_sink={res["nll"]["mean_p_sink"]:.4f}", flush=True)
        gate.ok("nll", res["nll"])
        rec = {}
        for lbl, rows in recall.conditions(tok, count=32):
            if lbl not in WANT: continue
            sink.reset(); m.reader_hook = sink; gaps = []
            for st in range(0, len(rows), 16):
                batch = rows[st:st+16]
                x = torch.tensor([r[0] for r in batch], dtype=torch.long, device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg, _ = m.compute_tail(x, rows=1)
                pick = torch.tensor([[r[1], r[2]] for r in batch], device="cuda")
                v = lg[:, -1].float().gather(-1, pick)
                gaps.extend((v[:, 0] - v[:, 1]).cpu().tolist())
                m.sel_logit = m.sel_elig = m.probe = None; m._wc, m._rc = [], {}
            m.reader_hook = None
            sc = recall.scores(gaps)
            rec[lbl] = dict(margin=float(sc["margin"]), both=int(sc["both"]), pairs=int(sc["pairs"]), p_sink=sink.mean)
            print(f"  RECALL {lbl:<18s} margin={sc["margin"]:+.4f} both={sc["both"]}/32 p_sink={sink.mean:.4f}", flush=True)
        res["recall"] = rec; gate.ok("recall", rec); gate.verify()
    Path(f"exp_2b/out/{label}_eval.json").write_text(json.dumps(res, indent=2))
    print(f"PHASE2_EVAL_OK {label}", flush=True)
PYEOF
echo "===== PHASE2_V2 DONE ====="
date
