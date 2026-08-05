#!/bin/bash
#SBATCH --job-name=ct_model_longct
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/ct_model_%j.out
#SBATCH --error=logs/ct_model_%j.err

set -euo pipefail

export LC_ALL=C
export LANG=C
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK

BASE=$HOME/BSPC_LongitudinalCT_2026
cd $BASE
source longct_env/bin/activate

echo "Starting CT handcrafted modeling"
hostname
date

python -u scripts/07_train_ct_handcrafted_feature_models.py | tee results/tables/07_ct_handcrafted_modeling_stdout.txt

echo "DONE CT handcrafted modeling"
date
