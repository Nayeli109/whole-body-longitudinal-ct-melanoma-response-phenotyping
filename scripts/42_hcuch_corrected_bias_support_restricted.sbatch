#!/bin/bash

#SBATCH --job-name=hcuch42
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:20:00
#SBATCH --output=logs/hcuch42_%j.out
#SBATCH --error=logs/hcuch42_%j.err

set -euo pipefail

export LC_ALL=C
export LANG=C
export OMP_NUM_THREADS=1

cd $HOME/BSPC_LongitudinalCT_2026
source longct_env/bin/activate

echo "============================================================"
echo "BSPC A3 — corrected HCUCH support-restricted propagation"
echo "============================================================"
echo "Host: $(hostname)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID}"
echo "Start:"
date
python --version

python -u \
scripts/42_hcuch_corrected_bias_support_restricted.py

echo "============================================================"
echo "DONE A3 corrected support-restricted propagation"
echo "End:"
date
echo "============================================================"
