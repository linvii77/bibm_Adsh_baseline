#!/bin/bash
#SBATCH --job-name=adsh_amos_5p
#SBATCH --partition=gpua800
#SBATCH --qos=4a800
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/gpfs/work/aac/yuangluo22/Adsh-medical/slurm_logs/%x_%j.out
#SBATCH --error=/gpfs/work/aac/yuangluo22/Adsh-medical/slurm_logs/%x_%j.err

set -euo pipefail

echo "===== Job start: $(date) on $(hostname) ====="

ROOT=/gpfs/work/aac/yuangluo22/Adsh-medical
cd "$ROOT"
mkdir -p slurm_logs logs

source /gpfs/spack/opt/linux-rocky8-icelake/gcc-8.5.0/miniconda3-22.11.1-l4fo6takdpx5xewhp463xsqr4jcd73dx/etc/profile.d/conda.sh
conda activate vapl

bash slurm/setup_hpc_eccv.sh
export ECCV_ROOT="${ROOT}/eccv_link"

python train_medical.py \
  --task amos \
  --exp Task_amos_5p/adsh/seed0 \
  --seed 0 \
  -g 0 \
  -sl labeled_5p \
  -su unlabeled_5p \
  --base_lr 3e-2 \
  -w 0.1 \
  -ep 300 \
  --num_workers 4

echo "===== Job end: $(date) ====="
