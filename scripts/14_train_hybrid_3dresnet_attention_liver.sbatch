#!/bin/bash
#SBATCH --job-name=hybrid_liver
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=logs/hybrid_liver_%j.out
#SBATCH --error=logs/hybrid_liver_%j.err

set -euo pipefail

export LC_ALL=C
export LANG=C
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export SUBSET=liver
export EPOCHS=100
export PATIENCE=18
export BATCH_SIZE=8
export NUM_WORKERS=8
export LR=5e-4

module load cuda/12.4 2>/dev/null || true
module load pytorch/2.2 2>/dev/null || true

BASE=$HOME/BSPC_LongitudinalCT_2026
cd $BASE

echo "Starting HYBRID LIVER"
hostname
date
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
which python
python --version

python -u scripts/14_train_hybrid_3dresnet_tabular_attention.py | tee results/deep_learning/hybrid_3dresnet_attention_liver_stdout.txt

echo "DONE HYBRID LIVER"
date
