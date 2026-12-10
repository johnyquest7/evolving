#!/usr/bin/env bash
# Setup script for Windows WSL2 + NVIDIA RTX 3090 (24 GB VRAM, CUDA 12.x, native bf16)
set -euo pipefail

echo "[Plato-KBLaM] Setting up WSL2 + NVIDIA RTX 3090 (CUDA bf16) environment..."

if command -v uv >/dev/null 2>&1; then
  uv venv .venv --python 3.12
  # shellcheck disable=SC1091
  source .venv/bin/activate
  uv pip install torch --index-url https://download.pytorch.org/whl/cu124
  uv pip install -r requirements.txt
  uv pip install -e ".[dev]" --no-deps
else
  python3 -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  pip install --upgrade pip
  pip install torch --index-url https://download.pytorch.org/whl/cu124
  pip install -r requirements.txt
  pip install -e ".[dev]" --no-deps
fi

python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None', '| bf16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
pytest tests/ -v

echo ""
echo "[Done] Activate with: source .venv/bin/activate"
echo "       Set token with: export HF_TOKEN='hf_...'"
