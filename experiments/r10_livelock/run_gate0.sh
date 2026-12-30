#!/bin/bash
#SBATCH --job-name=r10_gate0
#SBATCH --partition=gpu-gen
#SBATCH --qos=normal
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=exp_r10/logs/r10_gate0-%j.out
#SBATCH --error=exp_r10/logs/r10_gate0-%j.err

set -u
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
mkdir -p exp_r10/logs
export PYTHONPATH="$PWD/exp_r10:$PWD/models:$PWD/scripts:$PWD/scripts/overnight:$PWD/scripts/cam_phase6:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export TORCHDYNAMO_DISABLE=1
export TRITON_CACHE_DIR=/work/ah2naqvi/caldera/.cache/triton_r10
export TORCHINDUCTOR_CACHE_DIR=/work/ah2naqvi/caldera/.cache/inductor_r10
PY=../env/py312-cu128/bin/python

date
echo "NODELIST=${SLURM_NODELIST:-unknown}"
echo "===== ENV GUARD ====="
$PY -c "import sys, torch; assert sys.version.split()[0] == '3.12.3', sys.version; assert torch.cuda.is_bf16_supported(), 'bf16 unsupported'; print('PYVER', sys.version.split()[0]); print('TORCH', torch.__version__); print('GPU', torch.cuda.get_device_name(0))"
if [ $? -ne 0 ]; then echo "ENV_GUARD_FAIL"; exit 3; fi

$PY -u exp_r10/gate0_probe.py --out exp_r10/results_gate0.json
rc=$?
echo "===== GATE0 EXIT $rc ====="
date
exit $rc
