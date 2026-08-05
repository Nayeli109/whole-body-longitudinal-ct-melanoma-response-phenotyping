#!/bin/bash
#SBATCH --job-name=gpu_torch_test
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/gpu_torch_test_%j.out
#SBATCH --error=logs/gpu_torch_test_%j.err

set -euo pipefail

export LC_ALL=C
export LANG=C

module load cuda/12.4 2>/dev/null || true
module load pytorch/2.2 2>/dev/null || true

echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "Python:"
which python
python --version

python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("cuda device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device name:", torch.cuda.get_device_name(0))
    x = torch.randn(1024, 1024, device="cuda")
    y = x @ x
    print("GPU test tensor mean:", float(y.mean().cpu()))
PY

echo "DONE GPU TEST"
