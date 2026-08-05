#!/bin/bash
#SBATCH --job-name=endpt_screen
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/endpt_screen_%j.out
#SBATCH --error=logs/endpt_screen_%j.err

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

echo "Starting endpoint/subgroup screening"
echo "Host: $(hostname)"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "Start date:"
date

python -u scripts/08_endpoint_subgroup_screening.py | tee results/tables/08_endpoint_subgroup_screening_stdout.txt

echo "DONE endpoint/subgroup screening"
echo "End date:"
date
