#!/bin/bash
set -uo pipefail
WB="${1:-128}"
WN="${2:-1.0}"
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
export PYTHONPATH="$PWD/exp_r10:$PWD/models:$PWD/scripts:$PWD/scripts/overnight:$PWD/scripts/cam_phase6:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export TORCHDYNAMO_DISABLE=1
PY=../env/py312-cu128/bin/python
$PY -c "import sys, torch; assert sys.version.split()[0] == '3.12.3'; assert torch.cuda.is_bf16_supported(); print('GPU', torch.cuda.get_device_name(0))" || exit 3
$PY -u exp_r10/stage1a_sel_v2.py --wb "$WB" --w-nat-sal "$WN"   --out-ckpt "exp_r10/ckpts/r10_s1a_v2_wb${WB}.pt"   --out-json "exp_r10/results_gate1a_v2_wb${WB}.json"
