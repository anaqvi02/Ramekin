#!/bin/bash
#SBATCH --job-name=r10_s1a
#SBATCH --partition=gpu-gen
#SBATCH --qos=normal
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=exp_r10/logs/r10_s1a-%j.out
#SBATCH --error=exp_r10/logs/r10_s1a-%j.err

set -u
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
mkdir -p exp_r10/logs exp_r10/ckpts
export PYTHONPATH="$PWD/exp_r10:$PWD/models:$PWD/scripts:$PWD/scripts/overnight:$PWD/scripts/cam_phase6:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export TORCHDYNAMO_DISABLE=1
export TRITON_CACHE_DIR=/work/ah2naqvi/caldera/.cache/triton_r10_s1a
export TORCHINDUCTOR_CACHE_DIR=/work/ah2naqvi/caldera/.cache/inductor_r10_s1a
PY=../env/py312-cu128/bin/python

date
echo "NODELIST=${SLURM_NODELIST:-unknown}"
$PY -c "import sys, torch; assert sys.version.split()[0] == '3.12.3'; assert torch.cuda.is_bf16_supported(); print('PYVER', sys.version.split()[0], 'TORCH', torch.__version__, 'GPU', torch.cuda.get_device_name(0))" || exit 3

$PY -u exp_r10/stage1a_sel.py
rc=$?
echo "===== STAGE1A EXIT $rc ====="
date
exit $rc
