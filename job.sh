#!/bin/bash
set -euo pipefail
cd /work/ah2naqvi/caldera/arena_8k_g27
export PYTHONPATH=$PWD/models:$PWD HF_HOME=$PWD/.hf PIP_CACHE_DIR=$PWD/.pip TORCH_HOME=$PWD/.torch
export OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=4 PYTHONUNBUFFERED=1
export TORCHINDUCTOR_CACHE_DIR=$PWD/.inductor_cache
export TRITON_CACHE_DIR=$PWD/.triton_cache
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec ../env/py312-cu128/bin/python -u "$@"
