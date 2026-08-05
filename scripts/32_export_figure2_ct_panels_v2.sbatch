#!/bin/bash
#SBATCH --job-name=fig2_ct
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=results/figures/figure2_ct_examples/logs/fig2_ct_%j.out
#SBATCH --error=results/figures/figure2_ct_examples/logs/fig2_ct_%j.err

set -euo pipefail

export LC_ALL=C
export LANG=C
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

cd $HOME/BSPC_LongitudinalCT_2026
source longct_env/bin/activate

echo "============================================================"
echo "Figure 2 CT panel export v2"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo "Python: $(which python)"
python --version
echo "============================================================"

python -u scripts/32_export_figure2_ct_panels_v2.py

echo "============================================================"
echo "DONE"
echo "Date: $(date)"
echo "============================================================"
