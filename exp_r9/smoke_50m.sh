#!/bin/bash
#SBATCH --job-name=r9_smoke50m
#SBATCH --partition=gpu-gen
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=01:00:00
#SBATCH --output=scripts/overnight/r9_smoke50m-%j.out
#SBATCH --error=scripts/overnight/r9_smoke50m-%j.err

set -u
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
export PATH=/opt/uw/slurm/current/bin:$PATH
export PYTHONPATH="$PWD/models:$PWD/scripts:$PWD:$PWD/scripts/overnight:$PWD/scripts/cam_phase6:$PWD/exp_r8"
export PYTHONDONTWRITEBYTECODE=1
# Persistent caches for compiled training!
export TRITON_CACHE_DIR=/work/ah2naqvi/caldera/.cache/triton
export TORCHINDUCTOR_CACHE_DIR=/work/ah2naqvi/caldera/.cache/inductor
# DO NOT set TORCHDYNAMO_DISABLE=1!
PY=../env/py312-cu128/bin/python
S=exp_r9/smoke_50m.py

date
echo "NODELIST=${SLURM_NODELIST:-unknown}"
md5sum exp_r7/s2_arm2.pt checkpoints/ar.pt scripts/cam_phase6/okgate.py $S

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

echo "===== Compiled 50M-Token Smoke Test ====="
$PY -u $S --ckpt exp_r7/s2_arm2.pt --out-ckpt exp_r9/smoke_50m.pt --out-json exp_r9/out/smoke_50m_eval.json
rc=$?
echo "===== R9_SMOKE EXIT $rc ====="
date
exit $rc
