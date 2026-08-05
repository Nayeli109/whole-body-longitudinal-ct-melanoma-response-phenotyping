#!/bin/bash
#SBATCH --job-name=train_3dcnn
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/train_3dcnn_%j.out
#SBATCH --error=logs/train_3dcnn_%j.err

set -euo pipefail

export LC_ALL=C
export LANG=C
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

module load cuda/12.4 2>/dev/null || true
module load pytorch/2.2 2>/dev/null || true

BASE=$HOME/BSPC_LongitudinalCT_2026
cd $BASE

echo "Starting 3D CNN training"
hostname
date
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
which python
python --version

python -u scripts/11_train_3dcnn_patch_classifier.py | tee results/deep_learning/small3dcnn_training_stdout.txt

echo "DONE 3D CNN training"
date
