#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${ROOT}"

if [[ $# -lt 1 ]]; then
  echo "usage: $0 STAGE1_CHECKPOINT [MODEL_CONFIG] [DATA_CONFIG]" >&2
  exit 2
fi
STAGE1_CHECKPOINT=$1
MODEL_CONFIG=${2:-configs/models/qwen3_5_4b.yaml}
DATA_CONFIG=${3:-configs/data/mimiciv_stay_v9.yaml}
NPROC=${NPROC_PER_NODE:-8}

torchrun --standalone --nproc_per_node="${NPROC}" -m ehr_world.cli.train \
  --model-config "${MODEL_CONFIG}" \
  --data-config "${DATA_CONFIG}" \
  --recipe configs/training/stage2_tail50.yaml \
  --init-from "${STAGE1_CHECKPOINT}" \
  --output-dir runs \
  --tag stage2_tail50
