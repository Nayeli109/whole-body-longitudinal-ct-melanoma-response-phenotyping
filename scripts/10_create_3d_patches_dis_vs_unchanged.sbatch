#!/bin/bash
#SBATCH --job-name=make_patches
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/make_patches_%j.out
#SBATCH --error=logs/make_patches_%j.err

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

echo "Starting patch creation"
hostname
date

python -u scripts/10_create_3d_patches_dis_vs_unchanged.py | tee results/patches/patch_creation_stdout.txt

echo "DONE patch creation"
date
