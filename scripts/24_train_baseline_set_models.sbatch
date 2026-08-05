#!/bin/bash
#SBATCH --job-name=set_base
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/set_base_%j.out
#SBATCH --error=logs/set_base_%j.err

set -euo pipefail

export LC_ALL=C
export LANG=C
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

module load pytorch/2.2 2>/dev/null || true

cd $HOME/BSPC_LongitudinalCT_2026

echo "Starting baseline-only whole-body set modeling"
hostname
date
which python
python --version

export ENDPOINT=mixed_response
export EPOCHS=250
export PATIENCE=40
export HIDDEN_DIM=96
export DROPOUT=0.25
export LR=1e-3

echo "Running DeepSets baseline-only"
export MODEL_TYPE=deepsets
python -u scripts/24_train_baseline_wholebody_set_transformer.py

echo "Running SetTransformer baseline-only"
export MODEL_TYPE=set_transformer
python -u scripts/24_train_baseline_wholebody_set_transformer.py

echo "DONE baseline-only whole-body set modeling"
date
