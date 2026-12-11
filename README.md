# Plato-KBLaM (`evolving`): Self-Routed Lossless Evolving Memory for Small Local LLMs

[![Live Demo on Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Live%20Demo%20Space-147267?style=for-the-badge)](https://huggingface.co/spaces/Johnyquest7/plato-kblam-medevolve)

An open, reproducible research framework and interactive local playground demonstrating how a **frozen 1B local LLM** (`google/gemma-3-1b-it`, `meta-llama/Llama-3.2-1B-Instruct`) can absorb strictly post-cutoff **2025–2026 FDA novel drug approvals** in **~40 ms per card**, delete outdated hospital protocols with **instant O(1) unlearning**, search **5,000 clinical records in 3.96 ms with zero external retriever**, and run **2.27× faster** than Hybrid RAG — with **0.0% catastrophic forgetting**.

Combines ideas from Microsoft Research’s [**KBLaM**](https://arxiv.org/abs/2410.10450) (Rectangular Attention / precomputed KV memory), Stanford Hazy Research’s [**Plato’s Key**](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (closed-form Orthogonal Procrustes alignment), and [**ColBERT**](https://arxiv.org/abs/2004.12832) (token-level MaxSim late interaction), building on [`johnyquest7/plato_new`](https://github.com/johnyquest7/plato_new) and [`johnyquest7/KBLaM_mixed_precision`](https://github.com/johnyquest7/KBLaM_mixed_precision).

Designed to run seamlessly across:
- **MacBook Pro Apple Silicon (MPS, `bfloat16`)** — interactive side-by-side chat playground + Phases 0, 1, 2, Scaling (`M = 112 → 5,000`), and Gate 4 Cross-Family Portability.
- **Windows WSL2 + NVIDIA RTX 3090 (24 GB VRAM, CUDA native `bfloat16`)** — Phase 3 mixed-precision training ablations (`Arms 2–5`).

---

## Verified Key Results (MacBook Pro Apple Silicon MPS, `bfloat16`)

### 1. End-to-End Clinical QA (`MedEvolve-KB`: 92 Real 2025–2026 FDA Drugs + 20 Hospital Protocol Overrides)

| Metric | Arm 0: Zero-Shot (`Gemma-3-1B-IT`) | Arm 1: Hybrid RAG (Top-3, BM25 + MiniLM) | **Arm 6: Lossless KV-Bank (`self_maxsim` L20, K=1 — Zero External Retriever)** | **Arm 6: Lossless KV-Bank (`hybrid`, K=1)** |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Answerable Accuracy** | `1.1%` | `67.5%` | **`76.6%` (+9.1 pts)** | **`76.6%` (+9.1 pts)** |
| **Exact Numeric / Dosage Fidelity** | `0.0%` | `80.7%` | **`90.8%` (+10.0 pts)** | **`91.9%` (+11.1 pts)** |
| **B1 Dosing Accuracy** | `0.0%` | `87.1%` | **`100.0%` (62/62)** | **`100.0%` (62/62)** |
| **B1 Mechanism Accuracy** | `4.0%` | `53.3%` | **`85.3%` (+32.0 pts)** | **`85.3%` (+32.0 pts)** |
| **B2 Counterfactual Override (Dose)** | `0.0%` | `85.0%` (`95.0%`) | **`85.0%` (`100.0%` dose)** | **`85.0%` (`100.0%` dose)** |
| **B3 Indirect Clinical Vignettes** | `0.0%` | `52.0%` | **`60.0%` (+8.0 pts)** | **`68.0%` (+16.0 pts)** |
| **B4 Refusal Calibration F1** | `0.108` | `0.396` | **`0.816` (2.06× RAG!)** | `0.784` |
| **Time-to-First-Token (TTFT)** | — | `52.6 ms` (K=3) / `34.1 ms` (K=1) | **`23.1 ms` (2.27× faster than RAG K=3!)** | `23.1 ms` (`4.4 ms` cache stitch) |
| **Indexing / Deletion / Forgetting** | — / — / `0.0%` | — / — / `0.0%` | **`37.6–41.8 ms/card`** / **`90%` instant** / **`0.0%`** | `38.1 ms/card` / `90%` / `0.0%` |

*(With the updated complete-answer prompt, `B1 Direct` rises from `56.5% → 94.6%` on Arm 6 K=1 vs. `80.4%` RAG, and end-to-end query latency drops to `0.262–0.278 s` vs. `0.286 s` RAG; see [`docs/PROGRESS_SUMMARY.md`](docs/PROGRESS_SUMMARY.md) for the full prompt ablation.)*

### 2. Scaling to 5,000 Clinical Cards (Zero Degradation, Zero External Embedder)

| M (Cards) | `bm25` R@1 / R@5 | `dense_minilm` R@1 / R@5 | `hybrid_rrf` R@1 / R@5 | **`self_maxsim_l20` R@1 / R@5 (Ours)** | `self_maxsim` Search / RAM |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `112` | `94.5%` / `99.3%` | `91.6%` / `98.5%` | `95.6%` / `99.3%` | `93.8%` / `99.3%` | `0.69 ms` / `38.3 MB` |
| `500` | `93.4%` / `97.5%` | `91.6%` / `98.5%` | `94.5%` / `99.3%` | **`95.3%` / `99.3%`** | `0.97 ms` / `97.1 MB` |
| `1,000` | `90.5%` / `95.3%` | `91.6%` / `98.5%` | `93.8%` / `98.5%` | **`95.3%` / `99.3%`** | `1.33 ms` / `173.1 MB` |
| **`5,000`** | `78.5%` / `91.2%` (`-16 pts`) | `91.2%` / `98.5%` | `92.0%` / `97.8%` | **`95.3%` / `99.3%`** (**+16.8 vs BM25, +3.3 vs Hybrid**) | **`3.96 ms` / `790.2 MB`** |

### 3. Zero-Training Cross-Family & Cross-Tokenizer Portability (`MedGemma-4B L24 → Gemma-3-1B L20 → Llama-3.2-1B L10`)

Ported the Stage 1 `MedGemma-4B` token bank across a different model family *and* tokenizer (Gemma-3 SentencePiece ↔ Llama-3 BPE) via word-end character-offset alignment (`N = 4,674` paired clinical words) in **`28.8 s`** without reloading `MedGemma-4B`:
- **Chained Token-Level Platonic MaxSim (`k=512`, `sharp`):** **`100.0%` B2 Override R@5**, **`44.0%` R@1 / `88.0%` R@5 on B3 Indirect Vignettes** (**11×** legacy single-vector chaining's `8.0%`, beating `MiniLM`'s `36.0%` R@1), **`38.0%` Overall R@5** (**+35.1 pts** over random control `2.9%`).
- **Cross-Architecture Validation of `self_maxsim`:** Frozen `Llama-3.2-1B` L10 achieves **`94.5%` R@1 / `99.6%` R@5 / `96.0%` B3 R@5**, matching `Gemma-3-1B` L20 (`94.9% / 99.6%`).

---

## Try It Live on Your Mac: Side-by-Side Chat Playground

Launch the zero-dependency local web UI comparing **Base `Gemma-3-1B-IT` (Zero-Shot)** vs. **Evolving Arm 6 (`self_maxsim` L20 + Lossless KV-Bank)** side-by-side:

```bash
git clone https://github.com/johnyquest7/evolving.git
cd evolving
bash scripts/setup_mac_m5.sh
export HF_TOKEN="hf_..."
bash scripts/launch_chat.sh
```

In the browser (`http://127.0.0.1:7860`):
1. Click any of the **6 curated clinical prompts** (e.g., *Nereus Exact Dose*, *Hospital Protocol v2026*, *Indirect NaV1.8 Pain Vignette*, *Out-of-KB Forzinity*).
2. Click **Demo Drug** → **+ Inject into KV-Bank** to encode a brand-new fictional 2026 cardiac drug (*CardioNova / novacardib*, `45 mg PO twice daily`, `30 mg if eGFR < 45`, `Kv1.5` blocker) in **~40 ms**, then click **Send** to watch Base refuse while Arm 6 answers with exact dosages.
3. Expand **Routed Card** → click **Delete card & test unlearning** → re-send the question to verify instant O(1) unlearning with zero retraining.

---

## Reviewer-Proof Benchmark: `MedEvolve-KB` (Official 2025–2026 FDA CDER Approvals)

Shipped verbatim in [`data/fda_2025_2026_approvals.json`](data/fda_2025_2026_approvals.json) (refreshable via `scripts/fetch_openfda_approvals.py`):
- **104 official FDA CDER Novel Drug Approvals** dated **January 2025 – December 2026** (46 from 2025 + 58 from 2026; **86 / 104 enriched directly from official openFDA package inserts**).
- **112 active clinical cards** (`92` real post-cutoff FDA drugs + `20` 2026 hospital protocol overrides) and **296 evaluation questions** across 4 anti-cheating buckets:
  1. **B1 (`B1_direct`, `B1_dosing`, `B1_mechanism`):** Direct facts, exact numeric dosages, and pharmacological mechanisms.
  2. **B2 (`B2_override`):** 20 counterfactual 2026 hospital formulary overrides + instant hot-swap deletion test.
  3. **B3 (`B3_vignette`):** 25 indirect patient clinical vignettes that **never name the drug**.
  4. **B4 (`B4_refusal`):** 12 real held-out 2025–2026 FDA drugs + 10 fictional drugs + distractor scaling up to `M = 5,000`.

---

## Full Experimental Pipeline

### Setup (Windows WSL2 + NVIDIA RTX 3090 CUDA `bf16`)
```bash
git clone https://github.com/johnyquest7/evolving.git && cd evolving
bash scripts/setup_wsl2_3090.sh
source .venv/bin/activate
export HF_TOKEN="hf_..."
```
*(Accept Hugging Face licenses for `google/gemma-3-1b-it`, `google/medgemma-1.5-4b-it`, and optionally `meta-llama/Llama-3.2-1B-Instruct`.)*

### Run Individual Stages (or All MacBook Pro Benchmarks via `bash scripts/run_macbook_benchmarks.sh`)

```bash
# Phase 0: Arm 0 (Zero-Shot) & Arm 1 (Hybrid RAG Top-3)
python -m plato_kblam.stage0_baseline --output-dir results/stage0_baseline --top-k 3

# Gate 1: Zero-Training Platonic Key & Token-Level MaxSim Diagnostic (MedGemma-4B L24 -> Gemma-3-1B L8..L20)
python -m plato_kblam.stage1_retrieval_gate \
    --donor-layer 24 --student-layer 8 --pca-dim 256 \
    --output-dir results/stage1_gate --artifacts-dir artifacts/stage1

# Gate 2: Arm 6 Shared-Prefix Lossless KV-Bank (K=1, zero external retriever!)
python -m plato_kblam.stage2_kvbank_eval \
    --router self_maxsim --routing-layer 20 --inject-mode full_depth --top-k 1 \
    --output-dir results/stage2_kvbank

# Step 2: Scaling Curve (M = 112 -> 500 -> 1,000 -> 5,000) & Arm 6 vs. RAG TTFT
python -m plato_kblam.stage2_scaling_bench \
    --target-sizes 112 500 1000 5000 \
    --output-dir results/stage2_scaling

# Gate 3: Controlled bf16 Training Ablations (Arms 2-5, recommended on RTX 3090; B3 strictly held out)
for ARM in lora classic_kblam plato_kblam_1 plato_kblam_4; do
  python -m plato_kblam.stage3_train_kblam \
      --arm "$ARM" --stage1-artifacts artifacts/stage1 \
      --output-dir results/stage3_train --checkpoint-dir artifacts/checkpoints --epochs 4
done

# Gate 4: Cross-Family Token-Level Platonic MaxSim Portability (MedGemma-4B -> Gemma-3-1B -> Llama-3.2-1B)
python -m plato_kblam.stage4_portability_bench \
    --stage1-artifacts artifacts/stage1 \
    --target-model meta-llama/Llama-3.2-1B-Instruct --target-maxsim-layer 12 \
    --output-dir results/stage4_portability

# Step 5: Consolidate Markdown/LaTeX paper tables & scaling plots
python scripts/build_paper_tables.py --results-dir results --output-dir results/paper
```

---

## Repository Structure

```text
evolving/
├── data/fda_2025_2026_approvals.json      # 104 official 2025-2026 FDA CDER approvals (86 openFDA-verified)
├── docs/
│   ├── BLOG_POST.md                       # Plain-English overview + Mermaid result charts
│   ├── PROGRESS_SUMMARY.md                # Full verified experimental log, novelty analysis & next steps
│   └── RESEARCH_PLAN.md                   # Original gated research design
├── scripts/
│   ├── launch_chat.sh                     # One-command macOS side-by-side chat launcher
│   ├── run_macbook_benchmarks.sh          # One-command runner for MacBook Pro Steps 1, 2, 4 & 5
│   ├── build_paper_tables.py              # Consolidates results into Markdown, LaTeX & scaling plots
│   ├── setup_mac_m5.sh                    # macOS Apple Silicon MPS setup
│   ├── setup_wsl2_3090.sh                 # Windows WSL2 + RTX 3090 CUDA setup
│   └── fetch_openfda_approvals.py         # Live FDA + openFDA updater for 2025-2027+
├── src/plato_kblam/
│   ├── chat_app.py                        # Zero-dependency side-by-side web playground (Base vs. Arm 6)
│   ├── platonic_maxsim.py                 # Salience-weighted Token MaxSim (`sharp`) + MPS/BLAS TokenMaxSimIndex
│   ├── kv_bank.py                         # Arm 6: Shared-Prefix Positive-RoPE Lossless KV-Bank (O(1) add/delete)
│   ├── procrustes.py                      # Closed-form thin-SVD Procrustes + PCA + A→B→C chaining + Refiner
│   ├── models.py                          # Unified loader, <bos>-free hooks & cross-tokenizer word-end alignment
│   ├── device.py                          # Safe CUDA bf16 / MPS bf16 runtime (blocks Gemma-3 fp16 NaN)
│   ├── medical_anchors.py                 # Disjoint established clinical anchors (calibration + forgetting audit)
│   ├── dataset_medevolve.py               # 4-Bucket MedEvolve-KB builder (B1-B4 + distractors up to M=5,000)
│   ├── metrics.py                         # Fact accuracy, exact numeric/dose fidelity, refusal F1, Recall@K
│   ├── rag_baseline.py                    # Arm 1: BM25 + Dense + Hybrid RRF RAG baseline
│   ├── kblam_config.py                    # Empirical factual band (L5-L14) vs. blind (L%3) schedules
│   ├── rectangular_attention.py           # Version-resilient Gemma-3 & Llama-3 Rectangular Attention wrapper
│   ├── kb_encoder.py                      # Unified encoder for Classic KBLaM, Plato-KBLaM-1, Plato-KBLaM-4
│   ├── stage0_baseline.py                 # Phase 0 runner
│   ├── stage1_retrieval_gate.py           # Gate 1 runner
│   ├── stage2_kvbank_eval.py              # Gate 2 runner
│   ├── stage2_scaling_bench.py            # Step 2 M=112..5000 scaling curve & apples-to-apples TTFT profiler
│   ├── stage3_train_kblam.py              # Gate 3 trainer
│   └── stage4_portability_bench.py        # Gate 4 cross-family Token-Level MaxSim portability
└── tests/                                 # 28 fast unit tests (`pytest -v`, 0 warnings)
```

> **Note on `bfloat16` Stability:** Gemma-3 Layer-24 hidden states exceed `float16`'s max value (`65,504`). All modules enforce `bfloat16` (or `float32` fallback) automatically via `plato_kblam.device.resolve_runtime()`. Never commit HF tokens — always use `HF_TOKEN`.

---

## Credits & Acknowledgments

Built upon **KBLaM** (Microsoft Research), **Plato's Key** (Stanford Hazy Research), **ColBERT** late-interaction MaxSim (Khattab & Zaharia), **Gemma 3 & MedGemma** (Google DeepMind), **Llama 3.2** (Meta), and **openFDA** drug labeling data. Engineered and iterated with **Gemini 4 Neon** and **Antigravity**.
