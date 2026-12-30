#!/bin/bash
#SBATCH --job-name=nope_2b
#SBATCH --partition=gpu-gen
#SBATCH --qos=normal
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=14000M
#SBATCH --time=12:00:00
#SBATCH --signal=B:SIGTERM@300
#SBATCH --output=exp_hybrids/logs/nope_2b-%j.out
#SBATCH --error=exp_hybrids/logs/nope_2b-%j.err

set -u
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
export PYTHONPATH="$PWD/exp_hybrids:$PWD/models:$PWD/scripts:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR=/work/ah2naqvi/caldera/.cache/triton_hyb
export TORCHINDUCTOR_CACHE_DIR=/work/ah2naqvi/caldera/.cache/inductor_hyb
PY=../env/py312-cu128/bin/python
$PY -u exp_hybrids/train_hybrid_2b.py --arch nope_evict --lanes 64 --chunk 256 --accum 4 --lr 1.5e-3 --compile
