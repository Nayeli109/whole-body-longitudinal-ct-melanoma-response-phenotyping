#!/bin/bash
#SBATCH --job-name=pt_runtime
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=logs/pytorch_runtime_%j.out
#SBATCH --error=logs/pytorch_runtime_%j.err

set -euo pipefail

export LC_ALL=C
export LANG=C

module purge
module load pytorch/2.2

echo "===== HOST ====="
hostname
date

echo ""
echo "===== MODULES ====="
module list 2>&1

echo ""
echo "===== GLIBC ====="
ldd --version | head -n 1

echo ""
echo "===== PYTHON ====="
which python
python --version

echo ""
echo "===== PYTORCH RUNTIME ====="

python - <<'PY'
import sys
import platform
import importlib.metadata as md

print("python =", sys.version.replace("\n", " "))
print("platform =", platform.platform())

packages = [
    "torch",
    "torchvision",
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "joblib",
    "matplotlib",
    "tqdm",
]

for pkg in packages:
    try:
        print(f"{pkg} =", md.version(pkg))
    except Exception:
        print(f"{pkg} = not installed")

import torch

print("torch_import = OK")
print("torch_version =", torch.__version__)
print("torch_cuda_build =", torch.version.cuda)
print("cuda_available =", torch.cuda.is_available())

try:
    print("cudnn_version =", torch.backends.cudnn.version())
except Exception:
    print("cudnn_version = unavailable")

print("num_threads =", torch.get_num_threads())
PY

echo ""
echo "===== COMPLETE PIP SNAPSHOT ====="
python -m pip freeze || true

echo ""
echo "===== AUDIT COMPLETE ====="
