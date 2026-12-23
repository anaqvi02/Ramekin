#!/bin/bash
#SBATCH --job-name=k20_l40s
#SBATCH --partition=gpu-gen
#SBATCH --qos=normal
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16000M
#SBATCH --time=00:20:00
#SBATCH --output=scripts/overnight/k20_l40s-%j.out
#SBATCH --error=scripts/overnight/k20_l40s-%j.err

set -u
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
export PYTHONPATH="$PWD/models:$PWD/scripts:$PWD:$PWD/exp_speed"
export PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR=/work/ah2naqvi/caldera/.cache/triton
export TORCHINDUCTOR_CACHE_DIR=/work/ah2naqvi/caldera/.cache/inductor
PY=../env/py312-cu128/bin/python
echo "NODELIST=${SLURM_NODELIST:-unknown}"
$PY -c "import torch; print(\"GPU\", torch.cuda.get_device_name(0), \"BF16\", torch.cuda.is_bf16_supported())"
$PY -u exp_speed/bench_k20_l40s.py
