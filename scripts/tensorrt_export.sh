#!/usr/bin/env bash
set -euo pipefail
# Optional: requires TensorRT trtexec on NVIDIA host. ONNX export first.
MODEL_PATH="${1:-artifacts/gtcrn_8k.onnx}"
ENGINE_PATH="${2:-artifacts/gtcrn_8k.engine}"
if ! command -v trtexec >/dev/null 2>&1; then
  echo 'Error: NVIDIA TensorRT trtexec is not installed' >&2
  exit 2
fi
trtexec --onnx="$MODEL_PATH" --saveEngine="$ENGINE_PATH" \
  --minShapes=noisy_spectrum:1x129x16x2 \
  --optShapes=noisy_spectrum:1x129x16x2 \
  --maxShapes=noisy_spectrum:1x129x16x2
