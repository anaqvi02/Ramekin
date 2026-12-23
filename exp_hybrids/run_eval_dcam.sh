#!/bin/bash
#SBATCH --job-name=ev_dcam
#SBATCH --partition=gpu-gen
#SBATCH --qos=normal
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8000M
#SBATCH --time=00:20:00
#SBATCH --output=exp_hybrids/logs/ev_dcam-%j.out
#SBATCH --error=exp_hybrids/logs/ev_dcam-%j.err

set -u
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
export PYTHONPATH="$PWD/exp_hybrids:$PWD/models:$PWD/scripts:$PWD/scripts/overnight:$PWD/scripts/cam_phase6:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export TORCHDYNAMO_DISABLE=1
../env/py312-cu128/bin/python -u exp_hybrids/eval_recall_hybrid.py   --arch delta_cam   --ckpt exp_hybrids/ckpts/delta_cam_2b.pt   --out exp_hybrids/out/delta_cam_2b_eval.json
