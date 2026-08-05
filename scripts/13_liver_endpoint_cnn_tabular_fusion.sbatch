#!/bin/bash
#SBATCH --job-name=liver_fusion
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/liver_fusion_%j.out
#SBATCH --error=logs/liver_fusion_%j.err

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

echo "Starting liver endpoint CNN + tabular fusion"
hostname
date

python -u scripts/13_liver_endpoint_cnn_tabular_fusion.py | tee results/tables/13_liver_endpoint_cnn_tabular_fusion_stdout.txt

echo "DONE liver fusion"
date
