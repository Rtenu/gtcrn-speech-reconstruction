#!/usr/bin/env bash
set -euo pipefail
# No public data download or training; unit tests use tiny temporary WAV files.
poetry run pytest -q
