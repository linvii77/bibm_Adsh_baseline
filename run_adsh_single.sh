#!/bin/bash
# Single-seed AdSH run on ECCV data (one task per invocation)
set -euo pipefail
cd "$(dirname "$0")"

CUDA=${1:-0}
TASK=${2:-synapse}
PCT=${3:-20}
SEED=${4:-0}

export ECCV_ROOT="${ECCV_ROOT:-$HOME/Desktop/ECCV}"
export SYNAPSE_DATA_ROOT="${SYNAPSE_DATA_ROOT:-$(pwd)/synapse_data}"

python train_medical.py \
  --task "$TASK" \
  --exp "Task_${TASK}_${PCT}p/adsh/seed${SEED}" \
  --seed "$SEED" \
  -g "$CUDA" \
  -sl "labeled_${PCT}p" \
  -su "unlabeled_${PCT}p" \
  --base_lr 3e-2 \
  -w 0.1 \
  -ep 300
