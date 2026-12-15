#!/usr/bin/env bash
set -euo pipefail
# Build the versioned model repository from an existing ONNX export.
SOURCE="${1:-artifacts/gtcrn_8k.onnx}"
TARGET="deployment/triton/gtcrn_8k/1/model.onnx"
if [[ ! -f "$SOURCE" ]]; then
  echo "ONNX file not found: $SOURCE" >&2
  exit 2
fi
mkdir -p "$(dirname "$TARGET")"
cp "$SOURCE" "$TARGET"
echo "Model repository prepared: $TARGET"
