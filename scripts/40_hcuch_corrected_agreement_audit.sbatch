#!/bin/bash

#SBATCH --job-name=hcuch40
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:15:00
#SBATCH --output=logs/hcuch40_%j.out
#SBATCH --error=logs/hcuch40_%j.err

set -euo pipefail

export LC_ALL=C
export LANG=C
export OMP_NUM_THREADS=1

cd $HOME/BSPC_LongitudinalCT_2026
source longct_env/bin/activate

echo "============================================================"
echo "BSPC corrected HCUCH agreement audit"
echo "============================================================"
echo "Host: $(hostname)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID}"
echo "Start:"
date
python --version

python -u scripts/40_hcuch_corrected_agreement_audit.py

echo "============================================================"
echo "DONE corrected HCUCH agreement audit"
echo "End:"
date
echo "============================================================"
