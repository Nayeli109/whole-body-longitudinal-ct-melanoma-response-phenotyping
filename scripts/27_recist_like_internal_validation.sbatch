#!/bin/bash
#SBATCH --job-name=recist_int
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/recist_int_%j.out
#SBATCH --error=logs/recist_int_%j.err

set -euo pipefail

export LC_ALL=C
export LANG=C
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

cd $HOME/BSPC_LongitudinalCT_2026
source longct_env/bin/activate

echo "Starting internal RECIST-like validation"
hostname
date
python --version

python -u scripts/27_recist_like_internal_validation.py

echo "DONE internal RECIST-like validation"
date
