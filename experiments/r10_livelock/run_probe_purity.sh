#!/bin/bash
#SBATCH --job-name=r10_purity
#SBATCH --partition=gpu-gen
#SBATCH --qos=normal
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=02:00:00
#SBATCH --output=exp_r10/logs/r10_purity-%j.out
#SBATCH --error=exp_r10/logs/r10_purity-%j.err
set -uo pipefail
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
export PYTHONPATH="$PWD/exp_r10:$PWD/models:$PWD/scripts:$PWD/scripts/overnight:$PWD/scripts/cam_phase6:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export TORCHDYNAMO_DISABLE=1
export TRITON_CACHE_DIR="/work/ah2naqvi/caldera/.cache/triton_r10_pur_${SLURM_JOB_ID:-0}"
export TORCHINDUCTOR_CACHE_DIR="/work/ah2naqvi/caldera/.cache/ti_r10_pur_${SLURM_JOB_ID:-0}"
PY=../env/py312-cu128/bin/python
date
echo "NODELIST=${SLURM_NODELIST:-unknown} QOS=${SLURM_JOB_QOS:-unknown}"
$PY -c "import sys, torch; assert sys.version.split()[0] == '3.12.3'; assert torch.cuda.is_bf16_supported(); print('PYVER', sys.version.split()[0], 'TORCH', torch.__version__, 'GPU', torch.cuda.get_device_name(0))" || exit 3
$PY -u exp_r10/probe_purity.py --broken; brc=$?
echo "===== PROBE_PURITY_BROKEN EXIT $brc (expect 3) ====="
if [ "$brc" -ne 3 ]; then
  echo "ABORT: --broken did not exit 3"
  exit 3
fi
$PY -u exp_r10/probe_purity.py
rc=$?
echo "===== PROBE_PURITY EXIT $rc ====="
date
exit $rc
