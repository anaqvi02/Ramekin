#!/bin/bash
#SBATCH --job-name=r10_s1a_p
#SBATCH --partition=gpu-gen
#SBATCH --qos=normal
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --output=exp_r10/logs/r10_s1a_p-%j.out
#SBATCH --error=exp_r10/logs/r10_s1a_p-%j.err
set -uo pipefail
cd /work/ah2naqvi/caldera/arena_8k_g27 || exit 3
export PYTHONPATH="$PWD/exp_r10:$PWD/models:$PWD/scripts:$PWD/scripts/overnight:$PWD/scripts/cam_phase6:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export TORCHDYNAMO_DISABLE=1
PY=../env/py312-cu128/bin/python
$PY -c "import sys, torch; assert sys.version.split()[0] == '3.12.3'; assert torch.cuda.is_bf16_supported(); print('GPU', torch.cuda.get_device_name(0))" || exit 3
$PY -u exp_r10/stage1a_sel_v2.py --wb 16 --margin 2.5 --w-nat-sal 0.15   --out-ckpt exp_r10/ckpts/r10_s1a_pass.pt   --out-json exp_r10/results_gate1a_pass.json
