#!/bin/bash
#SBATCH --job-name=fusion_clean
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/fusion_clean_%j.out
#SBATCH --error=logs/fusion_clean_%j.err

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

echo "Starting clean endpoint tabular + CNN fusion"
hostname
date

python -u scripts/12_clean_endpoint_tabular_cnn_fusion.py | tee results/tables/12_clean_endpoint_tabular_cnn_fusion_stdout.txt

echo "DONE fusion"
date
