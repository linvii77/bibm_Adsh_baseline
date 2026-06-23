#!/bin/bash
# Evaluate using checkpoints bundled in this repo
set -euo pipefail
cd "$(dirname "$0")"

TASK=${1:?Usage: run_eval.sh <synapse|amos> [GPU_ID]}
GPU=${2:-0}

export ECCV_ROOT="${ECCV_ROOT:-$HOME/Desktop/ECCV}"
export SYNAPSE_DATA_ROOT="${SYNAPSE_DATA_ROOT:-$(pwd)/synapse_data}"

mkdir -p "logs/Task_${TASK}_$([ "$TASK" = synapse ] && echo 20p || echo 5p)/adsh/seed0/ckpts"

if [ "$TASK" = synapse ]; then
  PCT=20
  CKPT=checkpoints/synapse_20p_seed0/best_model.pth
elif [ "$TASK" = amos ]; then
  PCT=5
  CKPT=checkpoints/amos_5p_seed0/best_model.pth
else
  echo "Unknown task: $TASK"; exit 1
fi

ln -sf "$(pwd)/$CKPT" "logs/Task_${TASK}_${PCT}p/adsh/seed0/ckpts/best_model.pth"

python evaluate_4metrics.py \
  --task "$TASK" \
  --exp "Task_${TASK}_${PCT}p/adsh/seed0" \
  --ckpt "$CKPT" \
  --gpu "$GPU"
