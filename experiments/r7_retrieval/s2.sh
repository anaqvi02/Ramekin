#!/bin/bash
#SBATCH --job-name=r7_s2
#SBATCH --partition=gpu-gen
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:15:00
#SBATCH --output=scripts/overnight/r7_s2-%j.out
#SBATCH --error=scripts/overnight/r7_s2-%j.err

set -u
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
export PATH=/opt/uw/slurm/current/bin:$PATH
export PYTHONPATH="$PWD/models:$PWD/scripts:$PWD:$PWD/scripts/overnight:$PWD/scripts/cam_phase6"
export PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR=/tmp/caldera_cache/triton_${SLURM_JOB_ID:-0}
export TORCHINDUCTOR_CACHE_DIR=/tmp/caldera_cache/ti_${SLURM_JOB_ID:-0}
export TORCHDYNAMO_DISABLE=1
PY=../env/py312-cu128/bin/python
S=exp_r7/s2.py

date
hostname
echo "NODELIST=${SLURM_NODELIST:-unknown}"
echo "ckpt checkpoints/camreg_last.pt md5=$(md5sum checkpoints/camreg_last.pt | cut -d' ' -f1)"
echo "s2.py md5=$(md5sum $S | cut -d' ' -f1)"
echo "args: $*"

echo "===== ENV GUARD ====="
$PY -c "import sys, torch; assert torch.cuda.is_bf16_supported(), 'bf16 unsupported'; print('PYVER', sys.version.split()[0]); print('TORCH', torch.__version__); print('GPU', torch.cuda.get_device_name(0))"
rc=$?
if [ $rc -ne 0 ]; then echo "ENV_GUARD_FAIL rc=$rc"; exit 3; fi

echo "===== preflight ====="
$PY -u $S "$@" --preflight || { echo "R7_S2_PREFLIGHT_FAIL"; exit 3; }

echo "===== Stage 2 run ====="
$PY -u $S "$@"
rc=$?
echo "===== R7_S2 EXIT $rc ====="
date
exit $rc
