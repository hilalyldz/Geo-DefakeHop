#!/bin/bash
#SBATCH --job-name=defakehop           # Job name
#SBATCH --partition=hpda2_compute_gpu  # GPU partition
#SBATCH --gres=gpu:1                   # Request 1 GPU
#SBATCH --cpus-per-task=8              # CPU cores
#SBATCH --mem=250G                     # Memory
#SBATCH --time=24:00:00                # Max runtime
mkdir -p results

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOGFILE="results/log_${SLURM_JOB_NAME}_${TIMESTAMP}.out"

exec > >(tee -a "$LOGFILE") 2>&1

# Load CUDA module
module load cuda/12.6

# Activate Conda environment
source ~/.bashrc
conda activate gpu_env

# Print environment info for debugging
echo "Running on host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
nvidia-smi

# Run your training script
python src/train.py
