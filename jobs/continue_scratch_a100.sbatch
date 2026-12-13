#!/bin/bash
#SBATCH --account=p406
#SBATCH --partition=a100
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --job-name=scratch-5epoch
#SBATCH --chdir=/onyx/data/p406/literary-editor
#SBATCH --output=data/runs/continue-scratch-%j.out
#SBATCH --error=data/runs/continue-scratch-%j.err
set -euo pipefail
module load PyTorch/2.9.1-foss-2024a-CUDA-13.1.0
source .venv/bin/activate
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
exec .venv/bin/python scripts/longer_pretrain.py \
  --data-dir data/staged/fineweb2_ru_5000doc_20261206 \
  --run-dir data/runs/pretrain_scratch_fineweb2_5k_seed42_5epoch_001 \
  --init-run data/runs/pretrain_scratch_fineweb2_5k_seed42_002 \
  --context 256 --batch 8 --epochs 4 --lr 1e-4
