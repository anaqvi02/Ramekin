#!/bin/bash
#SBATCH --job-name=r10_evalstep1k
#SBATCH --partition=gpu-gen
#SBATCH --qos=normal
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --output=exp_r10/logs/r10_evalstep1k-%j.out
#SBATCH --error=exp_r10/logs/r10_evalstep1k-%j.err
# usage: sbatch run_eval_arm2.sh <mode:full|long|all> <tag> <ckpt>
set -uo pipefail
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
export PYTHONPATH="$PWD/exp_r10:$PWD/models:$PWD/scripts:$PWD/scripts/overnight:$PWD/scripts/cam_phase6:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export TORCHDYNAMO_DISABLE=1
export TRITON_CACHE_DIR="/work/ah2naqvi/caldera/.cache/triton_r10_eval_${SLURM_JOB_ID:-0}"
export TORCHINDUCTOR_CACHE_DIR="/work/ah2naqvi/caldera/.cache/ti_r10_eval_${SLURM_JOB_ID:-0}"
PY=../env/py312-cu128/bin/python
MODE="${1:-full}"
TAG="${2:-v2_arm2}"
CKPT="${3:-exp_2b/ckpts/g30_2b_v2_arm2.pt}"
date
echo "NODELIST=${SLURM_NODELIST:-unknown} MODE=$MODE TAG=$TAG CKPT=$CKPT"
$PY -c "import sys, torch; assert sys.version.split()[0] == '3.12.3'; assert torch.cuda.is_bf16_supported(); print('PYVER', sys.version.split()[0], 'TORCH', torch.__version__, 'GPU', torch.cuda.get_device_name(0))" || exit 3
if [ "$MODE" = "--broken" ]; then
  $PY -u exp_r10/eval_arm2_full.py --broken; rc=$?
  echo "===== EVALARM2_BROKEN EXIT $rc (expect 3) ====="
  exit $rc
fi
$PY -u exp_r10/eval_arm2_full.py --mode "$MODE" --tag "$TAG" --ckpt "$CKPT" --pd 0.999
rc=$?
echo "===== EVALARM2 EXIT $rc ====="
date
exit $rc
