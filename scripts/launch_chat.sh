#!/usr/bin/env bash
# Launch the local side-by-side chat playground on macOS Apple Silicon (MPS)
# Compares Base Gemma-3-1B-IT (Zero-Shot) vs. Evolving Arm 6 (self_maxsim L20 + Lossless KV-Bank)
set -euo pipefail

if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

python -m plato_kblam.chat_app --host 127.0.0.1 --port "${PORT:-7860}" "$@"
