#!/bin/bash
#SBATCH --job-name=r10_s1bcont
#SBATCH --partition=gpu-gen
#SBATCH --qos=normal
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=02:30:00
#SBATCH --output=exp_r10/logs/r10_s1bcont-%j.out
#SBATCH --error=exp_r10/logs/r10_s1bcont-%j.err
set -uo pipefail
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
export PYTHONPATH="$PWD/exp_r10:$PWD/models:$PWD/scripts:$PWD/scripts/overnight:$PWD/scripts/cam_phase6:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export TORCHDYNAMO_DISABLE=1
export TRITON_CACHE_DIR="/work/ah2naqvi/caldera/.cache/triton_r10_s1bcont"
export TORCHINDUCTOR_CACHE_DIR="/work/ah2naqvi/caldera/.cache/inductor_r10_s1bcont"
PY=../env/py312-cu128/bin/python
date
echo "NODELIST=${SLURM_NODELIST:-unknown}"
$PY -c "import sys, torch; assert sys.version.split()[0] == '3.12.3'; assert torch.cuda.is_bf16_supported(); print('PYVER', sys.version.split()[0], 'TORCH', torch.__version__, 'GPU', torch.cuda.get_device_name(0))" || exit 3
if [ "${1:-}" = "--broken" ]; then
  $PY -u exp_r10/stage1b_cont.py --broken; rc=$?
  echo "===== S1BCONT_BROKEN EXIT $rc (expect non-zero) ====="
  exit $rc
fi
$PY -u exp_r10/stage1b_cont.py --arm A \
  --init exp_r10/ckpts/r10_g1_armA_step200.pt \
  --start-step 200 --stop-at 1000 \
  --total-ret 600 --total-steps 1000 \
  --wb 16 --lr-scale 0.5 --w-nat-target 1.5 --absent-prob 0.30 \
  --guard-every 100 --guard-docs 8 --guard-max 3.0120 --arm2-warmup 50 \
  --hinge-margin 0.30 --hinge-lambda 0.10 \
  --out-ckpt exp_r10/ckpts/r10_s1bcont_armA_step1000.pt \
  --out-json exp_r10/results_s1bcont_armA_step1000.json
rc=$?
echo "===== S1BCONT ARM=A EXIT $rc ====="
date
exit $rc
