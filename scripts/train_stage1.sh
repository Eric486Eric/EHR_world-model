#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${ROOT}"

MODEL_CONFIG=${1:-configs/models/qwen3_5_4b.yaml}
DATA_CONFIG=${2:-configs/data/mimiciv_stay_v9.yaml}
NPROC=${NPROC_PER_NODE:-8}

torchrun --standalone --nproc_per_node="${NPROC}" -m ehr_world.cli.train \
  --model-config "${MODEL_CONFIG}" \
  --data-config "${DATA_CONFIG}" \
  --recipe configs/training/stage1_clean.yaml \
  --output-dir runs \
  --tag stage1_clean
