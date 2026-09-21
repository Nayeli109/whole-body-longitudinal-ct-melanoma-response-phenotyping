#!/bin/bash

#SBATCH --job-name=null36
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/null36_%j.out
#SBATCH --error=logs/null36_%j.err

set -euo pipefail

export LC_ALL=C
export LANG=C
export OMP_NUM_THREADS=1

cd $HOME/BSPC_LongitudinalCT_2026
source longct_env/bin/activate

echo "============================================================"
echo "BSPC random target-subset null control"
echo "============================================================"
echo "Host: $(hostname)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID}"
echo "Start:"
date
python --version

python -u scripts/36_random_target_subset_null.py

echo "============================================================"
echo "DONE random target-subset null control"
echo "End:"
date
echo "============================================================"
