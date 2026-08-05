#!/bin/bash
#SBATCH --job-name=meta_base_longct
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/meta_base_%j.out
#SBATCH --error=logs/meta_base_%j.err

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

echo "Starting metadata baseline"
echo "Host: $(hostname)"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "Date start:"
date

python -u scripts/04_train_metadata_baselines.py | tee results/tables/04_metadata_baseline_stdout.txt

echo "DONE metadata baseline"
echo "Date end:"
date
