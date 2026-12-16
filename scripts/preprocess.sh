#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${1:-/kaggle/working/ACE-Step-1.5}"
AUDIO_DIR="${2:-/kaggle/input/datasets/rajkotpodman/my-music-clips}"
DATASET_JSON="${3:-$(pwd)/custom_dataset.json}"
TENSOR_OUT="${PROJECT_ROOT}/preprocessed_tensors"

cd "${PROJECT_ROOT}"
python train.py --plain --yes fixed \
  --checkpoint-dir "${PROJECT_ROOT}/checkpoints" \
  --model-variant turbo \
  --preprocess \
  --audio-dir "${AUDIO_DIR}" \
  --dataset-json "${DATASET_JSON}" \
  --tensor-output "${TENSOR_OUT}" \
  --dataset-dir "${TENSOR_OUT}" \
  --output-dir "${PROJECT_ROOT}/lora_output" \
  --max-duration 35 \
  --precision fp32
