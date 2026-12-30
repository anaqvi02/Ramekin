#!/bin/bash
#SBATCH --job-name=r10_attrib
#SBATCH --partition=gpu-gen
#SBATCH --qos=normal
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=04:00:00
#SBATCH --output=exp_r10/logs/r10_attrib-%j.out
#SBATCH --error=exp_r10/logs/r10_attrib-%j.err
set -uo pipefail
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
export PYTHONPATH="$PWD/exp_r10:$PWD/models:$PWD/scripts:$PWD/scripts/overnight:$PWD/scripts/cam_phase6:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export TORCHDYNAMO_DISABLE=1
export TRITON_CACHE_DIR="/work/ah2naqvi/caldera/.cache/triton_r10_attrib"
export TORCHINDUCTOR_CACHE_DIR="/work/ah2naqvi/caldera/.cache/inductor_r10_attrib"
PY=../env/py312-cu128/bin/python
date
echo "NODELIST=${SLURM_NODELIST:-unknown}"
$PY -c "import sys, torch; assert sys.version.split()[0] == '3.12.3'; assert torch.cuda.is_bf16_supported(); print('PYVER', sys.version.split()[0], 'TORCH', torch.__version__, 'GPU', torch.cuda.get_device_name(0))" || exit 3
if [ "${1:-}" = "--broken" ]; then
  $PY -u exp_r10/attrib_katn.py --broken; rc=$?
  echo "===== ATTRIB_KATN_BROKEN EXIT $rc (expect 3) ====="
  exit $rc
fi
$PY -u exp_r10/attrib_katn.py
rc=$?
echo "===== ATTRIB_KATN EXIT $rc ====="
date
exit $rc
