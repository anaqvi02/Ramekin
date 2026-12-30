#!/bin/bash
set -uo pipefail
ARM="${1:?usage: run_stage1b_gate1.sh <A|B> [extra args...]}"
shift
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
export PYTHONPATH="$PWD/exp_r10:$PWD/models:$PWD/scripts:$PWD/scripts/overnight:$PWD/scripts/cam_phase6:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export TORCHDYNAMO_DISABLE=1
export TRITON_CACHE_DIR="/work/ah2naqvi/caldera/.cache/triton_r10_s1b_${ARM}"
export TORCHINDUCTOR_CACHE_DIR="/work/ah2naqvi/caldera/.cache/inductor_r10_s1b_${ARM}"
PY=../env/py312-cu128/bin/python

date
echo "ARM=${ARM} NODELIST=${SLURM_NODELIST:-unknown}"
$PY -c "import sys, torch; assert sys.version.split()[0] == '3.12.3'; assert torch.cuda.is_bf16_supported(); print('PYVER', sys.version.split()[0], 'TORCH', torch.__version__, 'GPU', torch.cuda.get_device_name(0))" || exit 3

$PY -u exp_r10/stage1b_gate1.py --arm "$ARM" "$@"
rc=$?
echo "===== STAGE1B ARM=${ARM} EXIT $rc ====="
date
exit $rc
