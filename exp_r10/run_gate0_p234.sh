#!/bin/bash
#SBATCH --job-name=r10_g0p234
#SBATCH --partition=gpu-gen
#SBATCH --qos=qos_rtx6000_max
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=exp_r10/logs/r10_g0p234-%j.out
#SBATCH --error=exp_r10/logs/r10_g0p234-%j.err

set -u
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
export PYTHONPATH="$PWD/exp_r10:$PWD/models:$PWD/scripts:$PWD/scripts/overnight:$PWD/scripts/cam_phase6:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export TORCHDYNAMO_DISABLE=1
export TRITON_CACHE_DIR=/work/ah2naqvi/caldera/.cache/triton_r10_p234
export TORCHINDUCTOR_CACHE_DIR=/work/ah2naqvi/caldera/.cache/inductor_r10_p234
PY=../env/py312-cu128/bin/python
date
echo "NODELIST=${SLURM_NODELIST:-unknown}"
$PY -c "import sys, torch; assert sys.version.split()[0] == '3.12.3', sys.version; assert torch.cuda.is_bf16_supported(), 'bf16 unsupported'; print('PYVER', sys.version.split()[0], 'TORCH', torch.__version__, 'GPU', torch.cuda.get_device_name(0))" || exit 3
$PY -u exp_r10/gate0_p234.py
