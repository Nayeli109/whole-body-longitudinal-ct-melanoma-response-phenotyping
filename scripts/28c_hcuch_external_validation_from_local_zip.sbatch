#!/bin/bash
#SBATCH --job-name=hcuch_local
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/hcuch_local_%j.out
#SBATCH --error=logs/hcuch_local_%j.err

set -euo pipefail

export LC_ALL=C
export LANG=C
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

cd $HOME/BSPC_LongitudinalCT_2026
source longct_env/bin/activate

echo "Starting HCUCH external technical validation from local ZIP"
hostname
date
python --version

python -u scripts/28c_hcuch_external_validation_from_local_zip.py

echo "DONE HCUCH external technical validation from local ZIP"
date
