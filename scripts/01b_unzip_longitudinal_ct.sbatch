#!/bin/bash
#SBATCH --job-name=unzip_longct
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=12:00:00
#SBATCH --output=logs/unzip_longct_%j.out
#SBATCH --error=logs/unzip_longct_%j.err

set -euo pipefail

export LC_ALL=C
export LANG=C

BASE=$HOME/BSPC_LongitudinalCT_2026
ZIP=$BASE/data/raw/Longitudinal_CT_v2.zip
OUTDIR=$BASE/data/external/Longitudinal_CT_v2

echo "BASE=$BASE"
echo "ZIP=$ZIP"
date

echo "Checking zip exists..."
ls -lh "$ZIP"

echo "Saving zip listing..."
unzip -l "$ZIP" > $BASE/results/audit/zip_file_listing.txt
head -100 $BASE/results/audit/zip_file_listing.txt > $BASE/results/audit/zip_file_preview.txt

echo "Removing previous incomplete output if any..."
rm -rf "$OUTDIR"
mkdir -p "$OUTDIR"

echo "Unzipping..."
unzip -q "$ZIP" -d "$OUTDIR"

echo "DONE UNZIP"
date

echo "External dataset size:"
du -sh "$OUTDIR"

echo "First files:"
find "$OUTDIR" -type f | head -50

echo "CSV files:"
find "$OUTDIR" -name "*.csv" | sort

echo "NIfTI count:"
find "$OUTDIR" -name "*.nii.gz" | wc -l
