#!/bin/bash
#SBATCH -p gpu-gen
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 4
#SBATCH --mem=28G
#SBATCH -t 12:00:00
#SBATCH -J nicefish
#SBATCH -o /dev/null
#SBATCH -e /dev/null
set -euo pipefail
umask 077
cd /work/ah2naqvi/caldera/arena_8k_g27
D=/tmp/overnight_loop
mkdir -p "$D"
[[ -O $D && ! -L $D ]]
exec 9>"$D/lock"
flock -n 9
exec > >(tee -a "$D/$SLURM_JOB_ID.log") 2> >(tee -a "$D/$SLURM_JOB_ID.err" >&2)
export PYTHONPATH=$PWD/models:$PWD/scripts:$PWD PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D
export TRITON_CACHE_DIR=$D/triton TORCHINDUCTOR_CACHE_DIR=$D/inductor TORCH_HOME=$D/torch CUDA_CACHE_PATH=$D/cuda
export OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
hostname; date; df -h "$D"
../env/py312-cu128/bin/python -u scripts/overnight/loop.py "$@"
