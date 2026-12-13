#!/bin/bash
#SBATCH --account=p406
#SBATCH --partition=a100
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --job-name=pretrain-scratch
#SBATCH --chdir=/onyx/data/p406/literary-editor
#SBATCH --output=data/runs/pretrain-scratch-%j.out
#SBATCH --error=data/runs/pretrain-scratch-%j.err

set -euo pipefail
module load PyTorch/2.9.1-foss-2024a-CUDA-13.1.0
source .venv/bin/activate
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1

RUN_DIR=data/runs/pretrain_scratch_fineweb2_5k_seed42_002
ARGS=(
  --data-dir data/staged/fineweb2_ru_5000doc_20261206
  --run-dir "$RUN_DIR"
  --seed 42
  --vocab-size 16384
  --context-length 256
  --layers 8
  --heads 6
  --embedding-size 384
  --batch-size 8
  --learning-rate 3e-4
  --checkpoint-every 250
  --eval-batch-size 8
  --device cuda
)
if [[ "${RESUME:-0}" == "1" ]]; then
  ARGS+=(--resume)
fi
exec .venv/bin/python scripts/pretrain_scratch.py "${ARGS[@]}"
