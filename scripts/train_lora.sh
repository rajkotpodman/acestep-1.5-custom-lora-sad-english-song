#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${1:-/kaggle/working/ACE-Step-1.5}"
cd "${PROJECT_ROOT}"
python train.py --plain --yes fixed \
  --checkpoint-dir "${PROJECT_ROOT}/checkpoints" \
  --model-variant turbo \
  --dataset-dir "${PROJECT_ROOT}/preprocessed_tensors" \
  --output-dir "${PROJECT_ROOT}/lora_output" \
  --precision fp32 \
  --optimizer-type adafactor \
  --rank 16 \
  --alpha 32 \
  --batch-size 1 \
  --gradient-accumulation 4 \
  --epochs 40 \
  --warmup-steps 5 \
  --save-every 10 \
  --log-every 1 \
  --num-workers 0 \
  --offload-encoder
