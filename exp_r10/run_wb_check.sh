#!/bin/bash
#SBATCH --job-name=r10_wbchk
#SBATCH --partition=gpu-gen
#SBATCH --qos=normal
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:20:00
#SBATCH --output=exp_r10/logs/r10_wbchk-%j.out
#SBATCH --error=exp_r10/logs/r10_wbchk-%j.err
set -u
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
export PYTHONPATH="$PWD/exp_r10:$PWD/models:$PWD/scripts:$PWD/scripts/overnight:$PWD/scripts/cam_phase6:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export TORCHDYNAMO_DISABLE=1
../env/py312-cu128/bin/python -u exp_r10/check_s1a_wb.py
