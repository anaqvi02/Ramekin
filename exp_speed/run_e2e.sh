#!/bin/bash
#SBATCH --job-name=k20_e2e
#SBATCH --partition=gpu-gen
#SBATCH --qos=normal
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=5000M
#SBATCH --time=00:15:00
#SBATCH --output=scripts/overnight/k20_e2e-%j.out
#SBATCH --error=scripts/overnight/k20_e2e-%j.err

set -u
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
export PYTHONPATH="$PWD/models:$PWD/scripts:$PWD:$PWD/exp_speed"
export PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR=/work/ah2naqvi/caldera/.cache/triton_k20
export TORCHINDUCTOR_CACHE_DIR=/work/ah2naqvi/caldera/.cache/inductor_k20
PY=../env/py312-cu128/bin/python
$PY -u exp_speed/bench_k20_e2e.py
