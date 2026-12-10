#!/usr/bin/env bash
# Run MacBook Pro (Apple Silicon MPS) benchmark suite:
#   Step 1: Gate 2 Arm 6 KV-Bank (K=1, Adaptive K=3, Hybrid K=1, Plato-MaxSim Adaptive)
#   Step 2: Scaling Curve (M = 112 -> 500 -> 1,000 -> 5,000) + Arm 6 vs RAG TTFT
#   Step 4: Gate 4 Cross-Family Token-Level Platonic MaxSim Portability (Llama-3.2-1B)
#   Step 5: Consolidate Markdown/LaTeX paper tables + scaling figures
#
# Usage:
#   source .venv/bin/activate
#   export HF_TOKEN="hf_..."
#   bash scripts/run_macbook_benchmarks.sh
#
# Optional env toggles:
#   INCLUDE_PLATO_SCALING=1   # Also encode M=5000 with MedGemma-4B for Plato-MaxSim scaling
#   SKIP_STEP4=1              # Skip Llama-3.2-1B Gate 4 portability run
set -euo pipefail

echo "=== [Step 1] Gate 2: Arm 6 Shared-Prefix Lossless KV-Bank ==="
python -m plato_kblam.stage2_kvbank_eval \
    --router self_maxsim --routing-layer 20 --inject-mode full_depth --top-k 1 \
    --output-dir results/stage2_kvbank

python -m plato_kblam.stage2_kvbank_eval \
    --router self_maxsim --routing-layer 20 --inject-mode full_depth --top-k 3 --adaptive-ratio 1.5 \
    --output-dir results/stage2_kvbank

python -m plato_kblam.stage2_kvbank_eval \
    --router hybrid --inject-mode full_depth --top-k 1 \
    --output-dir results/stage2_kvbank

python -m plato_kblam.stage2_kvbank_eval \
    --router plato_maxsim --inject-mode full_depth --top-k 3 --adaptive-ratio 1.5 \
    --output-dir results/stage2_kvbank

echo ""
echo "=== [Step 2] Scaling Curve (M = 112 -> 500 -> 1,000 -> 5,000) & TTFT ==="
SCALING_EXTRA=()
if [[ "${INCLUDE_PLATO_SCALING:-0}" == "1" ]]; then
  SCALING_EXTRA+=(--include-plato --stage1-artifacts artifacts/stage1)
fi
python -m plato_kblam.stage2_scaling_bench \
    --target-sizes 112 500 1000 5000 \
    --output-dir results/stage2_scaling \
    "${SCALING_EXTRA[@]}"

if [[ "${SKIP_STEP4:-0}" != "1" ]]; then
  echo ""
  echo "=== [Step 4] Gate 4: Cross-Family Token-Level Platonic MaxSim Portability ==="
  python -m plato_kblam.stage4_portability_bench \
      --stage1-artifacts artifacts/stage1 \
      --target-model meta-llama/Llama-3.2-1B-Instruct \
      --target-maxsim-layer 12 \
      --output-dir results/stage4_portability
fi

echo ""
echo "=== [Step 5] Building Consolidated Paper Tables & Scaling Figures ==="
python scripts/build_paper_tables.py --results-dir results --output-dir results/paper

echo ""
echo "[Done] All summaries written to results/paper/paper_tables.md"
