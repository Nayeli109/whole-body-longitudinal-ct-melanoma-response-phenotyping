#!/bin/bash
#SBATCH --job-name=recist_full
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=logs/recist_full_%j.out
#SBATCH --error=logs/recist_full_%j.err

set -euo pipefail

export LC_ALL=C
export LANG=C
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

cd $HOME/BSPC_LongitudinalCT_2026
source longct_env/bin/activate

echo "Starting FULL internal RECIST-like validation"
hostname
date
python --version

python -u scripts/27_recist_like_internal_validation.py

echo "DONE FULL internal RECIST-like validation"
date
