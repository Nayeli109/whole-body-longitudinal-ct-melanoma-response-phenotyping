#!/bin/bash

#SBATCH --job-name=hcuch43
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:20:00
#SBATCH --output=logs/hcuch43_%j.out
#SBATCH --error=logs/hcuch43_%j.err

set -euo pipefail

export LC_ALL=C
export LANG=C
export OMP_NUM_THREADS=1

cd $HOME/BSPC_LongitudinalCT_2026
source longct_env/bin/activate

echo "============================================================"
echo "BSPC A3 — corrected HCUCH global additive-bias stress test"
echo "============================================================"
echo "Host: $(hostname)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID}"
echo "Start:"
date
python --version

python -u \
scripts/43_hcuch_corrected_global_bias_stress.py

echo "============================================================"
echo "DONE A3 corrected global stress test"
echo "End:"
date
echo "============================================================"
