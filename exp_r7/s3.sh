#!/bin/bash
#SBATCH --job-name=r7_s3
#SBATCH --partition=gpu-gen
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=scripts/overnight/r7_s3-%j.out
#SBATCH --error=scripts/overnight/r7_s3-%j.err

set -u
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
export PATH=/opt/uw/slurm/current/bin:$PATH
export PYTHONPATH="$PWD/models:$PWD/scripts:$PWD:$PWD/scripts/overnight:$PWD/scripts/cam_phase6"
export PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR=/tmp/caldera_cache/triton_${SLURM_JOB_ID:-0}
export TORCHINDUCTOR_CACHE_DIR=/tmp/caldera_cache/ti_${SLURM_JOB_ID:-0}
export TORCHDYNAMO_DISABLE=1
PY=../env/py312-cu128/bin/python
S=exp_r7/s3.py

date
hostname
echo "NODELIST=${SLURM_NODELIST:-unknown}"
echo "s3.py md5=$(md5sum $S | cut -d' ' -f1)"
echo "okgate.py md5=$(md5sum scripts/cam_phase6/okgate.py | cut -d' ' -f1)"
echo "args: $*"

echo "===== ENV GUARD ====="
$PY -c "import sys, torch; assert torch.cuda.is_bf16_supported(), 'bf16 unsupported'; print('PYVER', sys.version.split()[0]); print('TORCH', torch.__version__); print('GPU', torch.cuda.get_device_name(0))"
rc=$?
if [ $rc -ne 0 ]; then echo "ENV_GUARD_FAIL rc=$rc"; exit 3; fi

echo "===== ablate install/restore selftest ====="
$PY -u scripts/overnight/ablate.py --selftest || { echo "ABLATE_SELFTEST_FAIL"; exit 3; }

echo "===== preflight ====="
$PY -u $S "$@" --preflight || { echo "R7_S3_PREFLIGHT_FAIL"; exit 3; }

echo "===== Stage 3 run ====="
$PY -u $S "$@"
rc=$?
echo "===== R7_S3 EXIT $rc ====="
date
exit $rc
