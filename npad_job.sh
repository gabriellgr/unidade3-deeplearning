#!/bin/bash
#SBATCH --job-name=ocean-currents-dl
#SBATCH --partition=gpu-4-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -e

source /etc/profile.d/conda.sh
conda activate gpu

# Ensure netCDF4 & cftime are available without touching conda's numpy/pandas/sklearn
python -c "import netCDF4, cftime" 2>/dev/null || pip install --user --no-deps -q netCDF4 cftime

echo "=== GPU Check ==="
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

echo "=== 1. Preprocessing ==="
python -u src/preprocess.py

echo "=== 2. Training & Evaluation ==="
python -u src/train.py --epochs 60 --batch-size 64 --lr 1e-3 --patience 10

echo "=== 3. Generating Figures ==="
python -u src/evaluate_plots.py

echo "=== Done! ==="
