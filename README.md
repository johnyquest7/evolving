# Plato-KBLaM (`evolving`): Injecting Evolving FDA Pharmacology Knowledge into Small Language Models

An open, reproducible research framework testing whether combining Stanford Hazy Research’s [**Plato’s Key**](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (closed-form Orthogonal Procrustes latent alignment) with Microsoft Research’s [**KBLaM**](https://arxiv.org/abs/2410.10450) (Rectangular Attention KV memory injection) can inject **strictly post-cutoff 2025–2026 FDA pharmacology approvals** into small local language models (`google/gemma-3-1b-it`, `meta-llama/Llama-3.2-1B-Instruct`)—built directly on findings from [`johnyquest7/plato_new`](https://github.com/johnyquest7/plato_new) and [`johnyquest7/KBLaM_mixed_precision`](https://github.com/johnyquest7/KBLaM_mixed_precision).

Designed to run seamlessly across:
- **MacBook Pro M5 Pro (128 GB Unified Memory, Apple Silicon MPS)** — ideal for Phases 0, 1, 2, 4, and interactive edge testing.
- **Windows WSL2 + NVIDIA RTX 3090 (24 GB VRAM, CUDA native `bfloat16`)** — ideal for Phase 3 mixed-precision training ablations (`Arms 2–5`).

---

## Why This Architecture?

| Method | Strengths | Bottleneck in Evolving Medicine |
| :--- | :--- | :--- |
| **RAG** | Instant updates; exact text if retrieved | Lexical/embedding mismatch on indirect clinical vignettes; prompt stuffing degrades 1B attention & refusal calibration. |
| **LoRA Fine-Tuning** | Strong style/format transfer | Catastrophic forgetting of older facts; slow retraining; cannot cleanly delete a superseded protocol. |
| **Pure Plato’s Key** (`plato_new`) | Closed-form Procrustes transfer (`29.7%`), dark-memory rescue (`14.5%`), 96.7% retention at `k=256` PCs, localizes Gemma-3-1B factual lookup to **Layers 5–14 (peak L8)** | Swaps the **lookup key**, not the **value**—cannot inject brand-new post-cutoff 2025–2026 drugs absent from base weights. |
| **Classic KBLaM** (`KBLaM_mixed_precision`) | Linear $O(N \cdot M)$ Rectangular Attention; zero external retriever; plug-and-play updates | Alien sentence-encoder space (`MiniLM`) requires huge synthetic training sets; 1-vector value bottleneck loses exact dosages; blind `layer % 3 == 0` injection ignores the Layer-14 cliff. |
| **Plato-KBLaM (This Repo)** | **256-d Procrustes Platonic Keys** (`MedGemma-4B L24 → Gemma-3-1B L8`) + **Localized Rectangular Attention (`L5–L14`)** + **Lossless KV-Bank (Arm 6)** / **Multi-slot Values (Arm 5)** + **Zero-retraining Chained Portability (`A → B → C`)** | Tested rigorously across 7 controlled arms with fail-fast Go/No-Go gates. |

---

## Reviewer-Proof Benchmark: `MedEvolve-KB` (Official 2025–2026 FDA CDER Approvals)

Shipped verbatim in [`data/fda_2025_2026_approvals.json`](data/fda_2025_2026_approvals.json) (and refreshable for 2027+ via `scripts/fetch_openfda_approvals.py`):
- **104 official FDA CDER Novel Drug Approvals** dated **January 2025 – December 2026** (46 from 2025 + 58 from 2026, e.g., *Journavx/suzetrigine*, *Blujepa/gepotidacin*, *Exdensur/depemokimab-ulaa*, *Brinsupri/brensocatib*, *Foundayo/orforglipron*, *Awiqli/insulin icodec-abae*, *Icotyde/icotrokinra*, *Baxfendy/baxdrostat*, *Lumvoa/veligrotug-vvze*, *Sunharbo/asundexian*).
- **86 / 104 drugs enriched directly from official openFDA package inserts** (`dosage_and_administration`, `mechanism_of_action`, `indications_and_usage`, `contraindications`, `warnings_and_cautions`).
- Organized into **4 anti-cheating evaluation buckets**:
  1. **B1 (`post_cutoff_fda`)**: Post-cutoff direct indication, mechanism, and **exact numeric dosage fidelity** QA (`Arm 0` zero-shot baseline verifies base 1B model cannot cheat!).
  2. **B2 (`counterfactual_override`)**: 20 realistic 2026 institutional formulary overrides testing **Override Rate** + **Instant Hot-Swap Deletion Reversibility**.
  3. **B3 (`indirect_vignettes`)**: 25 clinical patient vignettes that **omit both brand and generic drug names** (stress-testing where standard RAG fails vs. Platonic internal concept space).
  4. **B4 (`refusal_and_scaling`)**: 12 real 2025–2026 FDA drugs intentionally held out from the KB + 10 fictional drug probes (Refusal F1 / Hallucination Rate) + deterministic distractor scaling up to $M = 5,000$.

---

## Quick Start

### 1. Hardware Setup

**Option A — MacBook Pro M5 Pro (128 GB, Apple Silicon MPS):**
```bash
git clone https://github.com/johnyquest7/evolving.git
cd evolving
bash scripts/setup_mac_m5.sh
source .venv/bin/activate
export HF_TOKEN="hf_..."
```

**Option B — Windows WSL2 + NVIDIA RTX 3090 (24 GB VRAM, CUDA `bf16`):**
```bash
git clone https://github.com/johnyquest7/evolving.git
cd evolving
bash scripts/setup_wsl2_3090.sh
source .venv/bin/activate
export HF_TOKEN="hf_..."
```

*(Accept the Hugging Face licenses for `google/gemma-3-1b-it`, `google/medgemma-1.5-4b-it`, and optionally `meta-llama/Llama-3.2-1B-Instruct` for Stage 4 portability.)*

---

### 2. Run the Gated Experimental Pipeline

#### Phase 0 — Build Benchmark + Arm 0 (Zero-Shot Floor) & Arm 1 (Hybrid RAG Baseline)
*Runs cleanly on MacBook M5 Pro or RTX 3090:*
```bash
python -m plato_kblam.stage0_baseline \
    --output-dir results/stage0_baseline \
    --top-k 3
```

#### Gate 1 — Zero-Training Platonic Key Retrieval Diagnostic (`MedGemma-4B L24 → Gemma-3-1B L8`)
*Fits closed-form Orthogonal Procrustes (`k=256` PCA) on shared established anchors & benchmarks zero-shot Platonic Key retrieval vs. BM25 / MiniLM / Random Control:*
```bash
python -m plato_kblam.stage1_retrieval_gate \
    --donor-layer 24 --student-layer 8 --pca-dim 256 \
    --output-dir results/stage1_gate \
    --artifacts-dir artifacts/stage1 \
    --fit-refiner
```

#### Gate 2 — Arm 6: Lossless Plato-Routed Rectangular KV-Bank + Hot-Swap Deletion Test
*Zero base-weight updates; tests `full_depth` (L0–L25) and `mid_layer` (L8–L25) lossless KV injection, exact dosage fidelity, B3 vignettes, refusal gate, hot-swap deletion, and 0% catastrophic forgetting:*
```bash
python -m plato_kblam.stage2_kvbank_eval \
    --stage1-artifacts artifacts/stage1 \
    --inject-mode full_depth \
    --top-k 3 \
    --output-dir results/stage2_kvbank
```

#### Gate 3 — Full Controlled Mixed-Precision (`bf16`) Ablations (`Arms 2, 3, 4, 5`)
*Recommended on WSL2 RTX 3090 (24 GB VRAM) or M5 Pro (128 GB). B3 indirect vignettes are strictly held out from training!*
```bash
for ARM in lora classic_kblam plato_kblam_1 plato_kblam_4; do
  python -m plato_kblam.stage3_train_kblam \
      --arm "$ARM" \
      --stage1-artifacts artifacts/stage1 \
      --output-dir results/stage3_train \
      --checkpoint-dir artifacts/checkpoints \
      --epochs 4
done
```

#### Gate 4 — Zero-Retraining Cross-Model Platonic Chaining (`MedGemma-4B → Gemma-3-1B → Llama-3.2-1B`)
```bash
python -m plato_kblam.stage4_portability_bench \
    --stage1-artifacts artifacts/stage1 \
    --target-model meta-llama/Llama-3.2-1B-Instruct \
    --output-dir results/stage4_portability
```

---

## Repository Structure

```text
evolving/
├── data/fda_2025_2026_approvals.json      # 104 official 2025-2026 FDA CDER approvals (86 openFDA-verified)
├── scripts/
│   ├── setup_mac_m5.sh                    # macOS Apple Silicon M5 Pro setup
│   ├── setup_wsl2_3090.sh                 # Windows WSL2 + RTX 3090 CUDA setup
│   └── fetch_openfda_approvals.py         # Live FDA + openFDA updater for 2025-2027+
├── src/plato_kblam/
│   ├── device.py                          # Safe CUDA bf16 / MPS bf16-fp32 runtime (blocks Gemma-3 fp16 NaN)
│   ├── procrustes.py                      # Closed-form thin-SVD Procrustes + PCA + A→B→C chaining + Refiner
│   ├── medical_anchors.py                 # Disjoint established clinical anchors (calibration + forgetting audit)
│   ├── models.py                          # Unified MedGemma-4B / Gemma-3-1B / Llama-3.2-1B loader & hooks
│   ├── dataset_medevolve.py               # 4-Bucket MedEvolve-KB builder (B1-B4)
│   ├── metrics.py                         # Fact accuracy, exact numeric/dose fidelity, refusal F1, Recall@K
│   ├── rag_baseline.py                    # Arm 1: BM25 + Dense + Hybrid RRF RAG baseline
│   ├── kblam_config.py                    # Empirical factual band (L5-L14) vs. blind (L%3) schedules
│   ├── rectangular_attention.py           # Version-resilient Gemma-3 & Llama-3 Rectangular Attention wrapper
│   ├── kb_encoder.py                      # Unified encoder for Classic KBLaM, Plato-KBLaM-1, Plato-KBLaM-4
│   ├── kv_bank.py                         # Arm 6: 256-d Platonic Key index + lossless native KV blocks (O(1) add/delete)
│   ├── stage0_baseline.py                 # Phase 0 runner
│   ├── stage1_retrieval_gate.py           # Gate 1 runner
│   ├── stage2_kvbank_eval.py              # Gate 2 runner
│   ├── stage3_train_kblam.py              # Gate 3 trainer
│   └── stage4_portability_bench.py        # Gate 4 cross-family portability & edge memory profiler
└── tests/                                 # Fast CPU unit tests (run via `pytest`)
```

> **Note on `bfloat16` Stability:** Gemma-3 Layer-24 hidden states exceed `float16`'s max value (`65,504`). All modules enforce `bfloat16` (or `float32` fallback) automatically via `plato_kblam.device.resolve_runtime()`. Never commit HF tokens—always use `HF_TOKEN`.
