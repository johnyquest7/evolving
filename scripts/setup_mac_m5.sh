#!/usr/bin/env bash
# Setup script for macOS Apple Silicon (MacBook Pro M5 Pro / 128 GB Unified Memory)
set -euo pipefail

echo "[Plato-KBLaM] Setting up macOS Apple Silicon (MPS) environment..."

if command -v uv >/dev/null 2>&1; then
  uv venv .venv --python 3.12
  # shellcheck disable=SC1091
  source .venv/bin/activate
  uv pip install -r requirements.txt
  uv pip install -e ".[dev]" --no-deps
else
  python3 -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  pip install --upgrade pip
  pip install -r requirements.txt
  pip install -e ".[dev]" --no-deps
fi

python -c "import torch; print('PyTorch:', torch.__version__, '| MPS available:', torch.backends.mps.is_available(), '| MPS bf16 test:', torch.zeros(1, device='mps', dtype=torch.bfloat16).dtype if torch.backends.mps.is_available() else 'N/A')"
pytest tests/ -v

echo ""
echo "[Done] Activate with: source .venv/bin/activate"
echo "       Set token with: export HF_TOKEN='hf_...'"
echo "       Optional MPS fallback: export PYTORCH_ENABLE_MPS_FALLBACK=1"
