#!/bin/bash
#SBATCH --account=p406
#SBATCH --partition=a100
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --job-name=eval-rugpt3
#SBATCH --chdir=/onyx/data/p406/literary-editor
#SBATCH --output=data/runs/eval-rugpt3-%j.out
#SBATCH --error=data/runs/eval-rugpt3-%j.err
set -euo pipefail
module load PyTorch/2.9.1-foss-2024a-CUDA-13.1.0
source .venv/bin/activate
export PYTHONUNBUFFERED=1
exec .venv/bin/python scripts/evaluate_rugpt3_best.py
