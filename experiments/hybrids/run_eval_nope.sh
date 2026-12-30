#!/bin/bash
#SBATCH --job-name=ev_nope
#SBATCH --partition=gpu-gen
#SBATCH --qos=normal
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8000M
#SBATCH --time=00:20:00
#SBATCH --output=exp_hybrids/logs/ev_nope-%j.out
#SBATCH --error=exp_hybrids/logs/ev_nope-%j.err

set -u
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
export PYTHONPATH="$PWD/exp_hybrids:$PWD/models:$PWD/scripts:$PWD/scripts/overnight:$PWD/scripts/cam_phase6:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export TORCHDYNAMO_DISABLE=1
../env/py312-cu128/bin/python -u exp_hybrids/eval_recall_hybrid.py   --arch nope_evict   --ckpt exp_hybrids/ckpts/nope_evict_2b.pt   --out exp_hybrids/out/nope_evict_2b_eval.json
