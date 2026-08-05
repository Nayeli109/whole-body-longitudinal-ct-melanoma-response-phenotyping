#!/bin/bash
#SBATCH --job-name=mil_long
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/mil_long_%j.out
#SBATCH --error=logs/mil_long_%j.err

set -euo pipefail

export LC_ALL=C
export LANG=C
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

module load pytorch/2.2 2>/dev/null || true

BASE=$HOME/BSPC_LongitudinalCT_2026
cd $BASE

echo "Starting Attention-MIL longitudinal phenotyping"
hostname
date
which python
python --version

echo "Running endpoint: mixed_response"
export ENDPOINT=mixed_response
export EPOCHS=300
export PATIENCE=45
export HIDDEN_DIM=128
export DROPOUT=0.25
export LR=1e-3
python -u scripts/19_train_patient_attention_mil_longitudinal.py | tee results/longitudinal_mil/mixed_response_stdout.txt

echo "Running endpoint: incident_or_progression"
export ENDPOINT=incident_or_progression
export EPOCHS=300
export PATIENCE=45
export HIDDEN_DIM=128
export DROPOUT=0.25
export LR=1e-3
python -u scripts/19_train_patient_attention_mil_longitudinal.py | tee results/longitudinal_mil/incident_or_progression_stdout.txt

echo "DONE Attention-MIL longitudinal phenotyping"
date
