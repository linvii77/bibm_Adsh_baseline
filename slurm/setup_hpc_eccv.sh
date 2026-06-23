#!/bin/bash
# Link ECCV-style paths on HPC without modifying upstream datasets.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LINK="${ROOT}/eccv_link"
DHC_DATA="/gpfs/work/aac/yuangluo22/DHC-main"

mkdir -p "${LINK}"
ln -sfn "${DHC_DATA}/amos_data/npy" "${LINK}/AMOS"
ln -sfn "${ROOT}/data/amos_splits" "${LINK}/amos_splits"

echo "ECCV link ready at ${LINK}"
ls -la "${LINK}"
wc -l "${LINK}/amos_splits/labeled_5p.txt"
