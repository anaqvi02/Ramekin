#!/bin/bash
#SBATCH --job-name=arpp_2b
#SBATCH --partition=gpu-gen
#SBATCH --qos=normal
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --signal=USR1@180
#SBATCH --output=scripts/overnight/arpp_2b-%j.out
#SBATCH --error=scripts/overnight/arpp_2b-%j.err

set -u
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
export PATH=/opt/uw/slurm/current/bin:$PATH
export PYTHONPATH="$PWD/models:$PWD/scripts:$PWD:$PWD/scripts/overnight:$PWD/scripts/cam_phase6"
export PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR=/work/ah2naqvi/caldera/.cache/triton
export TORCHINDUCTOR_CACHE_DIR=/work/ah2naqvi/caldera/.cache/inductor
PY=../env/py312-cu128/bin/python

date
echo "NODELIST=${SLURM_NODELIST:-unknown}"
echo "===== ENV GUARD ====="
$PY -c "import sys, torch; assert torch.cuda.is_bf16_supported(), 'bf16 unsupported'; print('PYVER', sys.version.split()[0]); print('TORCH', torch.__version__); print('GPU', torch.cuda.get_device_name(0))"
if [ $? -ne 0 ]; then echo "ENV_GUARD_FAIL"; exit 3; fi

$PY -u exp_2b/train_2b.py --model ar
rc=$?
echo "===== ARPP_2B EXIT $rc ====="
date
exit $rc
