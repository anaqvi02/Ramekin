#!/bin/bash
#SBATCH --job-name=r8_nat
#SBATCH --partition=gpu-gen
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=scripts/overnight/r8_nat-%j.out
#SBATCH --error=scripts/overnight/r8_nat-%j.err

set -u
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
export PATH=/opt/uw/slurm/current/bin:$PATH
export PYTHONPATH="$PWD/models:$PWD/scripts:$PWD:$PWD/scripts/overnight:$PWD/scripts/cam_phase6"
export PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR=/tmp/caldera_cache/triton_${SLURM_JOB_ID:-0}
export TORCHINDUCTOR_CACHE_DIR=/tmp/caldera_cache/ti_${SLURM_JOB_ID:-0}
export TORCHDYNAMO_DISABLE=1
PY=../env/py312-cu128/bin/python
S=exp_r8/audit_r8.py

date
echo "NODELIST=${SLURM_NODELIST:-unknown}"
md5sum exp_r7/s2_arm2.pt checkpoints/camreg_last.pt checkpoints/g30.pt scripts/cam_phase6/okgate.py $S

echo "===== ENV GUARD ====="
$PY -c "import sys, torch; assert torch.cuda.is_bf16_supported(), 'bf16 unsupported'; print('PYVER', sys.version.split()[0]); print('TORCH', torch.__version__); print('GPU', torch.cuda.get_device_name(0))"
if [ $? -ne 0 ]; then echo "ENV_GUARD_FAIL"; exit 3; fi

echo "===== --broken guard test (must exit non-zero) ====="
$PY -u $S --broken
rc=$?
if [ "$rc" -eq 0 ]; then
  echo "GUARD_TEST_FAIL --broken exited 0"
  exit 3
fi
echo "GUARD_TEST_OK --broken exited rc=$rc"

echo "===== Track A + Track B ====="
$PY -u $S --mode ${1:-both} --max-docs 64 --bench-steps 20 --out exp_r8/out/r8_nat.jsonl
rc=$?
echo "===== R8_NAT EXIT $rc ====="
date
exit $rc
