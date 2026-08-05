#!/bin/bash
#SBATCH --job-name=ct_features
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/ct_features_%j.out
#SBATCH --error=logs/ct_features_%j.err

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

echo "Starting CT feature extraction"
hostname
date

python -u scripts/06_extract_baseline_ct_lesion_features.py | tee results/features/06_feature_extraction_stdout.txt

echo "DONE CT feature extraction"
date
