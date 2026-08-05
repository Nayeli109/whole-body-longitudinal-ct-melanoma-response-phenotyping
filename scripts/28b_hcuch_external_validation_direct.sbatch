#!/bin/bash
#SBATCH --job-name=hcuch_ext2
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=48:00:00
#SBATCH --output=logs/hcuch_ext2_%j.out
#SBATCH --error=logs/hcuch_ext2_%j.err

set -euo pipefail

export LC_ALL=C
export LANG=C
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

cd $HOME/BSPC_LongitudinalCT_2026
source longct_env/bin/activate

echo "Starting HCUCH external technical validation - direct Zenodo download"
hostname
date
python --version

python -u scripts/28b_hcuch_download_and_external_validation_direct.py

echo "DONE HCUCH external technical validation"
date
