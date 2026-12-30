#!/bin/bash
#SBATCH --job-name=r8_rtxprobe
#SBATCH --partition=gpu-gen
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:03:00
#SBATCH --output=scripts/overnight/r8_rtxprobe-%j.out
#SBATCH --error=scripts/overnight/r8_rtxprobe-%j.err

set -u
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
echo "NODELIST=${SLURM_NODELIST:-unknown}"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader || true
PY=../env/py312-cu128/bin/python
if [ ! -x "$PY" ]; then
  echo "MISSING_PY=$PY"
  exit 3
fi
$PY -c "
import sys, torch
print(\"PYVER\", sys.version.split()[0])
print(\"TORCH\", torch.__version__)
print(\"CUDA_AVAIL\", torch.cuda.is_available())
if torch.cuda.is_available():
    print(\"GPU\", torch.cuda.get_device_name(0))
    print(\"CAP\", torch.cuda.get_device_capability(0))
    print(\"BF16_SUPPORTED\", torch.cuda.is_bf16_supported())
"
