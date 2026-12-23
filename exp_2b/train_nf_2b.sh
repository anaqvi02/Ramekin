#!/bin/bash
#SBATCH --job-name=nf_2b
#SBATCH --partition=gpu-gen
#SBATCH --qos=qos_rtx6000_max
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --signal=USR1@180
#SBATCH --output=scripts/overnight/nf_2b-%j.out
#SBATCH --error=scripts/overnight/nf_2b-%j.err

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

$PY -u exp_2b/train_2b.py --model g30
rc=$?
echo "===== NF_2B EXIT $rc ====="
date
exit $rc
