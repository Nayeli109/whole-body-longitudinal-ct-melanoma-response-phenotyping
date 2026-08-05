#!/bin/bash
#SBATCH --job-name=download_longct
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/download_longct_%j.out
#SBATCH --error=logs/download_longct_%j.err

set -euo pipefail

export LC_ALL=C
export LANG=C

BASE=$HOME/BSPC_LongitudinalCT_2026

mkdir -p $BASE/data/raw $BASE/data/external $BASE/results/audit
cd $BASE/data/raw

echo "BASE=$BASE"
echo "Starting download..."
date

curl -L -C - \
  -o Longitudinal_CT_v2.zip \
  "https://fdat.uni-tuebingen.de/records/75kj1-64747/files/Longitudinal_CT_v2.zip?download=1"

echo "Download finished."
date

echo "File size:"
ls -lh Longitudinal_CT_v2.zip

echo "MD5:"
md5sum Longitudinal_CT_v2.zip | tee Longitudinal_CT_v2.md5

echo "Preview zip content:"
unzip -l Longitudinal_CT_v2.zip | head -100 > $BASE/results/audit/zip_file_preview.txt
cat $BASE/results/audit/zip_file_preview.txt

echo "Unzipping..."
rm -rf $BASE/data/external/Longitudinal_CT_v2
mkdir -p $BASE/data/external/Longitudinal_CT_v2
unzip -q Longitudinal_CT_v2.zip -d $BASE/data/external/Longitudinal_CT_v2

echo "DONE"
date
du -sh $BASE/data/raw
du -sh $BASE/data/external/Longitudinal_CT_v2
