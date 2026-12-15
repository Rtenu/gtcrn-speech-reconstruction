#!/usr/bin/env bash
set -euo pipefail
# Separate optional demonstration. Results are NOT used for GTCRN training.
if [[ $# -ne 2 ]]; then
  echo "Usage: $0 input.wav output.wav" >&2
  exit 2
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo 'Error: ffmpeg with libspeex support is required' >&2
  exit 2
fi
ENCODED="${2%.wav}.speex.ogg"
ffmpeg -hide_banner -loglevel warning -y -i "$1" -ac 1 -ar 8000 -c:a libspeex -q:a 4 "$ENCODED"
ffmpeg -hide_banner -loglevel warning -y -i "$ENCODED" -ac 1 -ar 8000 "$2"
echo "Separate Speex demo saved: $2 (not used in training)"
