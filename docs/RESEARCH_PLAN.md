# Plato-KBLaM: Injecting Evolving Medical Knowledge into Small Language Models

> **Goal:** Design and rigorously test a hybrid architecture combining **Plato’s Key** (Hazy Research, Nov 2026) and **KBLaM** (Microsoft Research, ICLR 2025) to inject **brand-new, rapidly evolving medical knowledge** into a small local model (`Gemma-3-1B-IT` / `Llama-3.2-1B-Instruct`)—overcoming the failure modes of RAG, standard KBLaM, pure Plato’s Key, and continual LoRA fine-tuning.

---

## 1. Ground-Truth Synthesis of Your Two Repositories & Latest Literature

Before proposing an architecture, it is critical to diagnose **what already works** and **where each method hits a hard theoretical wall** based on your exact experimental findings in [`johnyquest7/plato_new`](https://github.com/johnyquest7/plato_new), [`johnyquest7/KBLaM_mixed_precision`](https://github.com/johnyquest7/KBLaM_mixed_precision), and 2025–2026 literature (*AtlasKV*, *MemoryLLM/M+*, *LatentRAG*, *Doc-to-LoRA*, *CacheBlend*).

### What Each Method Can—and Cannot—Do for Evolving Medicine

| Approach | Core Mechanism | Proven Strength | Fatal Failure Mode for Evolving Medicine |
| :--- | :--- | :--- | :--- |
| **Standard RAG** | External bi-encoder (`MiniLM`/`BGE`) + text chunks in prompt | Zero-training updates; lossless exact text when retrieved | **Clinical vocabulary/vignette mismatch** (symptoms/labs fail to match guideline titles); prompt stuffing degrades 1B attention ("lost in the middle"), breaks refusal calibration, and adds quadratic prefill latency. |
| **Continual LoRA SFT** | Gradient updates on new medical QA/documents | Strong formatting & style adaptation (`97%` valid SOAP in `plato_new`) | **Catastrophic forgetting** of older clinical facts; slow retraining cycle; cannot cleanly *delete* or *version-control* a superseded guideline; hallucinates exact dosages/cutoffs. |
| **Pure Plato’s Key** (`plato_new`) | Closed-form Orthogonal Procrustes + global scale mapping donor hidden state (`MedGemma-4B L24`) → student (`Gemma-3-1B L8`) | **Already proven in your repo (5/5 Gate 1 checks):** `29.7%` clinical transfer (vs `2.0%` control), **`14.5%` dark-memory recovery** (8× control), **`96.7%` retention at `k=256` PCs**, and empirically pinpoints factual lookup to **Student Layers 5–14 (peak L8)** with a cliff after L14 (`44.6% → 7.4% → 1.5%`). | **Swaps the KEY, not the VALUE.** As Hazy Research explicitly notes, later layers still retrieve the answer *from the student's existing MLP weights*. It **cannot inject brand-new post-cutoff facts** (e.g., a 2025–2026 FDA approval or new hospital dosing protocol) absent from the 1B weights. |
| **Classic KBLaM** (`KBLaM_mixed_precision`) | Sentence-encoder (`MiniLM`/`OAI`) → MLP projectors (`projector_k`, `projector_v`) → **Rectangular Attention** (`O(N·M)` linear scaling, `layer % 3 == 0`) | Zero external retriever at runtime; linear scaling up to ~10k facts; base model untouched when KB is empty; plug-and-play dynamic updates. | **(1) Alien embedding space:** Training from scratch to bridge `MiniLM` → LLM attention requires ~120k synthetic triples and degrades severely on OOD clinical KBs (per Microsoft's own FAQ).<br>**(2) Single-vector Value bottleneck:** Squeezing a clinical dosing/contraindication rule into **1 single 384-d vector** loses exact numbers and novel drug names.<br>**(3) Blind layer injection:** Injecting at `layer % 3 == 0` wastes capacity after the Layer-14 factual cliff.<br>**(4) Model lock-in:** Upgrading the 1B model forces full adapter retraining. |

**The Core Theoretical Breakthrough:**
**Plato’s Key** solves *where* and *in what coordinate geometry* a small LLM represents clinical lookup keys (without gradient descent!), while **KBLaM’s Rectangular Attention** provides the *external value-storage and linear-scaling injection slot* that pure Plato’s Key lacks. They solve **each other’s exact blind spots**.

---

## 2. The Unified Architecture: **Plato-KBLaM**

```mermaid
flowchart LR
    subgraph Offline["Offline Knowledge Indexing (Run once per guideline update)"]
        DOC["New Medical Fact Card\n(e.g., 2026 FDA Drug / Protocol)"] --> DONOR["Clinical Donor LLM\nMedGemma-1.5-4B-IT (L24)"]
        DONOR -->|"Subject/Concept State h_D\n(2560-d)"| PCA["PCA Compression\n(k = 256 PCs, 96.7% ret.)"]
        PCA -->|"Closed-form SVD\nProcrustes R + scale s"| PKEY["Platonic Key Bank\n~5 MB per 10k facts (bf16)"]
        DOC --> VALENC["Value Encoding (Ablated)\nArm 4: 1-slot MLP\nArm 5: m-slot Compressed KV\nArm 6: Lossless Native KV Block"]
    end

    subgraph Online["Online Inference in Small Model (Gemma-3-1B-IT, Frozen Base)"]
        Q["Clinical Query / Patient Vignette"] --> S_EARLY["Student Layers 0..8"]
        S_EARLY -->|"Internal Concept State h_S(L8)"| ROUTE["Platonic Key Match\n(Dynamic Sparsify Top-K\nO(M) in L8 space)"]
        PKEY --> ROUTE
        ROUTE -->|"Selected Top-K Facts"| RECT["Rectangular Attention\n(Layers 5..14 or 8..25)\nPrompt→KB only, NO KB↔KB\nExempt from Sliding Window"]
        VALENC --> RECT
        S_EARLY --> RECT
        RECT --> OUT["Grounded Clinical Answer\n+ Exact Dose / Refusal Calibration"]
    end
```

### Three Architectural Pillars That Distinguish Plato-KBLaM from Naive KBLaM

#### Pillar 1: **Platonic Key Space (Replacing Alien Sentence-Transformer Keys)**
- Instead of encoding medical keys with `all-MiniLM-L6-v2` (which fails on indirect clinical vignettes, abbreviations, and medical synonyms), extract the entity/concept residual state $h_D(e) \in \mathbb{R}^{2560}$ from **`MedGemma-1.5-4B-IT` at Layer 24** (`l_T = 24`).
- Map it in **closed form** (zero gradient descent, SVD on ~300 shared medical anchors from `plato_new/medical_probes.py`) directly into **`Gemma-3-1B-IT` Layer 8** (`l_S = 8`) via rank-256 PCA Orthogonal Procrustes:
  $$\hat{h}_S(e) = \mu_S + s \cdot \bigl((h_D(e) - \mu_D)\, P_D\, Q\, P_S^\top\bigr)$$
- **Why this beats RAG AND Classic KBLaM:**
  1. **Internal Clinical Disambiguation:** A vignette mentioning *"bilateral pedal edema, orthopnea, BNP 1800, switching from lisinopril"* naturally activates the heart-failure / ARNI concept geometry inside Layer 8 & Layer 24—even when lexical/dense RAG misses the exact guideline header.
  2. **Geometric Warm-Start:** $\hat{h}_S(e)$ already lives in Layer 8's residual stream, so projecting via the student's own $W_K^{(\ell)}$ (plus a tiny residual adapter or `q_proj_new`) dramatically reduces KBLaM's 120k-sample training hunger.
  3. **Model Portability (Platonic Chaining):** Hazy Research proved $A \to B \to C$ chains retain **99%** of direct transfer accuracy. Storing your medical KB in the canonical 256-dim Platonic space lets you port the entire KB to a newer 1B model (`Llama-3.2-1B`, `Qwen3-1.7B`, `Gemma-4-1B`) by computing **one closed-form Procrustes rotation (<30 seconds)**!
  4. **Dark-Memory Rescue Bonus:** For partially memorized older clinical facts, attending to the donor's rotated key simultaneously triggers Plato's Key dark-memory recovery (`+14.5%` already demonstrated in `plato_new`).

#### Pillar 2: **Empirically Localized Rectangular Attention (Respecting the Layer-14 Cliff & Gemma-3 Hybrid Attention)**
- Standard KBLaM injects blindly at `layer_idx % 3 == 0` across all 26–32 layers. Your `plato_new` heatmap proved that `Gemma-3-1B-IT` performs factual retrieval in **Layers 5–14 (peak Layer 8)** and drops off a cliff after Layer 14 (`44.6% → 7.4% → 1.5%`).
- **Gemma-3 Specific Engineering Advantage & Gotcha:**
  - **Huge Memory Win (`num_key_value_heads = 1`, `head_dim = 256`):** `Gemma-3-1B-IT` uses MQA/GQA with **1 KV head of dim 256**. One KB key+value pair per layer is only `256 × 2 × 2 bytes = 1 KB` in `bf16`—meaning **10,000 medical facts across 6 layers fit in ~60 MB of RAM/VRAM**!
  - **Critical Sliding-Window Gotcha:** Gemma-3 alternates 5 local sliding-window layers (`window = 512`) with 1 global layer (`layers 5, 11, 17, 23`). In our `KblamGemma3Attention` wrapper, the prepended `[0 : kb_len]` rectangular attention block **MUST be exempt from sliding-window masking** so every prompt token can always attend to the KB regardless of conversation length.
  - **Critical `bfloat16` Outlier Rule:** As you discovered in `plato_new`, Gemma-3 Layer-24 hidden states exceed `float16` max (`65,504`). All caching, Procrustes projection, and mixed-precision training MUST use **`bfloat16`** (or `float32` for SVD / M1-M2 MPS extraction).

#### Pillar 3: **Solving KBLaM's Value Bottleneck (The Decisive 3-Way Value Ablation)**
Because exact drug dosages, renal eGFR thresholds, and novel molecule names cannot survive lossy 1-vector compression, we explicitly test **three progressively richer value representations** head-to-head:

1. **Continuous Single-Slot (`Arm 4 — Plato-KBLaM-1`):**
   - Keys = Procrustes-mapped donor keys (256-d → Layer 5–14 KV heads) + light residual projector.
   - Values = 1 vector per fact (testing whether Platonic Keys + Layer Localization alone fix KBLaM's OOD & data-efficiency issues).
2. **Continuous Multi-Slot (`Arm 5 — Plato-KBLaM-m`, $m \in \{4, 8\}$):**
   - Keys = Platonic Key (shared/replicated with slot positional offset across $m$ slots).
   - Values = $m$ continuous vectors extracted from the donor LLM's contextual encoding of the fact span (compressed via lightweight Perceiver/attention pooling). Increases Shannon capacity $4\text{--}8\times$ while remaining purely continuous and $O(N \cdot M \cdot m)$.
3. **Plato-Routed Rectangular KV-Bank (`Arm 6 — Hybrid AtlasKV + Plato's Key`, Lossless Values):**
   - **Step 1 (Latent Platonic Routing at Layer 8):** During the student's forward pass, capture the student's internal Layer-8 hidden state at the query/subject tokens (no external bi-encoder!). Compute $O(M)$ dot-product similarity against the 256-dim Platonic Key Bank (`dynamic_sparsify` top-$K$, $K \in \{3, 5, 10\}$).
   - **Step 2 (Lossless Rectangular KV Injection in Layers 8–25):** Fetch the precomputed **native student KV cache blocks** (20–50 tokens per atomic medical fact card, computed *once* offline by `Gemma-3-1B-IT`!) for the top-$K$ facts, strip/normalize inter-card positions (RoPE-decoupled / position-free prefix slots so cards never interfere with each other), and inject them via **KBLaM Rectangular Attention** (prompt attends to selected KV blocks; blocks do NOT attend to each other) with KBLaM's length-invariant scaling (`- log(M_eff) + log(kb_scale_factor)`) and optional lightweight `q_proj_new` calibration!
   - **Result:** **Zero lossy compression** on exact doses/numbers/novel drug names, **zero external RAG embedder**, **zero prompt-token prefill overhead**, and **instant O(1) add/edit/delete** of any medical guideline!

---

## 3. Anti-Cheating Clinical Benchmark Design (`MedEvolve-KB`)

Standard QA benchmarks fail to distinguish *injected knowledge* from *pretrained parametric memory*. To prove genuine evolving medical knowledge injection, build a **4-Bucket Synthetic + Real Evaluation Suite** (~1,000–2,000 structured medical cards in JSONL, extending `KBLaM_mixed_precision/generate_medical_dataset.py`):

| Bucket | Content & Purpose | Size | Target Metric & Why It Matters |
| :--- | :--- | :---: | :--- |
| **B1: Post-Cutoff Real Medicine (2025–2026)** | Real post-cutoff FDA approvals (e.g., *suzetrigine / Journavx*, *xanomeline-trospium / Cobenfy*, *sotatercept*, *resmetirom*) & 2025–2026 guideline cutoffs with **exact dosages, renal adjustments, contraindications**. | 250 cards (500 QA) | **Zero-shot 1B floor ≈ 0%.** Proves injection of truly *novel* medical entities + tests **Exact Numeric/Dose Fidelity** (exposes 1-vector value bottleneck!). |
| **B2: Counterfactual / Superseded Guidelines** | Plausible institutional updates overriding older standards (e.g., *"Protocol v2026: Empiric treatment for Condition X updated from Drug A to Drug B 250 mg PO q12h"*). | 250 cards (500 QA) | **Override Rate** (does KB beat stale weights?) + **Hot-Swap Deletion Test** (delete card → does model immediately revert with 0% forgetting?). |
| **B3: Indirect Clinical Vignettes ("RAG-Breaker")** | Short patient scenarios describing symptoms, labs, and abbreviations **without naming the disease or guideline title** (e.g., *"64M with eGFR 24, HFrEF, transitioning off lisinopril..."*). | 250 QA (linked to B1/B2/core) | **Where standard RAG fails.** Directly tests whether **MedGemma L24 → Gemma-3 L8 Platonic Keys** beat external `MiniLM`/`BGE`/`MedCPT` retrieval on clinical semantic reasoning! |
| **B4: Refusal, Scaling & Distractors** | Out-of-KB queries (answer absent from KB & post-cutoff) + synthetic clinical distractor cards scaling total KB size $M \in \{50, 200, 1000, 5000\}$. | 4,500 distractors + 200 OOD QA | **Refusal F1**, **Hallucination Rate**, and **Accuracy vs. KB Size $M$** scaling curve (checks KBLaM attention over-smoothing!). |

---

## 4. Controlled 7-Arm Experimental Matrix

All arms share the **exact same base model** (`google/gemma-3-1b-it`), **exact same `MedEvolve-KB` test splits**, and **deterministic greedy decoding**:

| Arm | Method | Trainable Params | Update Cost (Add/Edit/Delete 1 Fact) | What It Isolates |
| :--- | :--- | :---: | :---: | :--- |
| **Arm 0** | Base `Gemma-3-1B-IT` (Zero-Shot) | 0 | N/A | Parametric baseline / contamination check |
| **Arm 1** | **Hybrid RAG Baseline** (BM25 + `MedCPT` / `BGE-small` top-5 in prompt) | 0 | Instant (re-index 1 doc) | Industry baseline we must beat on B3 vignettes, latency, and refusal |
| **Arm 2** | **Continual LoRA SFT** (`r=32`, trained on B1+B2 cards) | ~13M | Minutes–hours (retrain; cannot cleanly delete!) | Parametric upper bound vs. catastrophic forgetting on `medical_probes.py` |
| **Arm 3** | **Classic KBLaM** (`MiniLM` & `MedCPT` 1-vec K/V, `layer % 3 == 0`) | ~8–15M | <10 ms (encode 1 card) | Direct port of `KBLaM_mixed_precision` to Gemma-3 |
| **Arm 4** | **Plato-KBLaM (1-slot)** (Procrustes L24→L8 Keys + L5–L14 band + 1-vec V) | ~4–8M | ~30 ms (1 donor pass) | Pure causal effect of Platonic Keys + Localized Layers vs. Arm 3 |
| **Arm 5** | **Plato-KBLaM ($m$-slot, $m=4$)** (Platonic Keys + L5–L14 + 4-slot compressed V) | ~6–10M | ~30 ms (1 donor pass) | Does multi-slot continuous V solve exact numeric/dose fidelity? |
| **Arm 6** | **Plato-Routed Rectangular KV-Bank** (L8 internal query → 256-d Platonic Keys → top-$K$ lossless native KV blocks in L8–L25) | **0 to ~1M** (`kb_scale_factor` + optional `q_proj_new`) | ~40 ms (1 donor key + 1 student KV pass) | Best-of-both-worlds: internal Platonic routing + lossless exact values + zero prompt bloat |

---

## 5. Gated Execution Plan (Fail-Fast Scientific Discipline)

### Phase 0: Benchmark & Core Infrastructure (Day 1 — Any Machine / MacBook Pro)
- Build `MedEvolve-KB` generator + validator (B1–B4) and verify `Arm 0` zero-shot floor `< 5%` on B1/B2.
- Run `Arm 1` (BM25 + `BGE-small` / `MedCPT` RAG) to lock down the exact numbers to beat—especially on B3 indirect vignettes.
- Implement `KblamGemma3Attention` (1 KV head, `head_dim=256`, `bf16` safety, sliding-window exemption for KB tokens) + unit tests verifying **bit-exact base model equivalence when `kb_kvs=None`**.

### Phase 1: **Gate 1 — Platonic Retrieval Diagnostic (Days 2–3 — Zero Training! Runs on MacBook Pro or GPU)**
- Reuse `plato_new/procrustes.py` (`MedGemma-1.5-4B-IT L24 → Gemma-3-1B-IT L8`, `k=256` PCA) to build the 256-dim Platonic Key Bank for all `MedEvolve-KB` cards.
- Extract `Gemma-3-1B-IT` Layer-8 hidden states on B1/B2/B3 queries (comparing subject-token pooling vs. last-token pooling vs. mean-query pooling).
- **Gate 1 Pass Criterion:** Zero-training Platonic Key Recall@5 on **B3 Indirect Clinical Vignettes** beats `all-MiniLM-L6-v2` by **≥ +10 pts** (or matches/beats `MedCPT` without any external embedder!).
- *Diagnostic fallback:* Fit a lightweight **contrastive Procrustes / InfoNCE fine-tune** (one 256×256 linear matrix, <2 minutes on MacBook Pro) aligning student L8 query states to donor L24 fact keys.

### Phase 2: **Gate 2 — Lossless Plato-Routed Rectangular KV-Bank (`Arm 6`, Days 4–5 — MacBook Pro or GPU)**
- Test **Arm 6 FIRST** because it requires almost zero training (only tuning `kb_scale_factor` + optional light `q_proj_new` calibration on ~500 QA pairs!).
- Evaluate across $M \in \{50, 200, 1000, 5000\}$ on B1, B2, B3, B4, plus the Hot-Swap Deletion test.
- **Gate 2 Pass Criterion:** Exact Dosage Fidelity on B1 ≥ **85%**, beats Arm 1 (RAG) on **B3 Indirect Vignettes** and TTFT latency at $M=1,000$, Counterfactual Override ≥ **80%**, and **≥ 98% clean reversion** upon deletion with **0.0% catastrophic forgetting**.

### Phase 3: **Gate 3 — Full Continuous KBLaM Ablation (`Arms 2, 3, 4, 5`, Days 6–9 — Dedicated NVIDIA GPU)**
- Run controlled `bfloat16` mixed-precision training comparing `Arm 2` (LoRA), `Arm 3` (Classic KBLaM), `Arm 4` (Plato-KBLaM 1-slot), and `Arm 5` (Plato-KBLaM 4-slot).
- Run data-efficiency sweep ($N = 500, 2000, 10000$) to test whether Platonic Key warm-starting cuts KBLaM's data requirement by 5–10× and fixes OOD clinical generalization.

### Phase 4: **Gate 4 — Cross-Model Platonic Portability & Edge Benchmark (Days 10–11)**
- Keep the exact same 256-dim Platonic Key Bank from `MedGemma-4B`, fit one 30-second Procrustes rotation into **`meta-llama/Llama-3.2-1B-Instruct`** (bridging directly into `KBLaM_mixed_precision`!), and verify zero-retraining KB portability.
- Profile RAM, KB load time, TTFT, and tokens/sec on MacBook Pro for $M = 1,000$ and $M = 5,000$ guidelines.

---

## 6. Hardware Playbook: Dedicated GPU vs. MacBook Pro

| Workload | MacBook Pro (Apple Silicon M2/M3/M4 Pro/Max) | Dedicated GPU (RTX 3090/4090 24GB, L4 24GB, A100) |
| :--- | :--- | :--- |
| **Phase 0 (Data + RAG Baseline)** | **Ideal** (minutes on CPU/MPS) | Easy |
| **Phase 1 (Procrustes SVD + Gate 1 Retrieval)** | **Ideal** (24–36 GB Unified Memory; use `bf16` on M3/M4 PyTorch ≥2.4 or `fp32` on M1/M2 to avoid Gemma-3 L24 `fp16` overflow!) | Very fast (~5 min total) |
| **Phase 2 (`Arm 6` Plato-Routed KV-Bank)** | **Ideal** (`Gemma-3-1B-IT` ~2.2 GB + 10k keys ~5 MB; great for real edge latency benchmarking) | Fast |
| **Phase 3 (`Arms 2–5` Full Training)** | Only for small $N \le 2000$ overnight (MPS slower for long training) | **Strongly Recommended** (`bf16` mixed precision on 3090/4090/L4/A100; avoid T4) |
| **Phase 4 (Portability + Edge Demo)** | **Ideal** (target local clinical deployment machine) | Easy |

---

## 7. Security Note on Existing Repo

In `johnyquest7/KBLaM_mixed_precision/experiments/train_mixed_precision.py` (line 86), there is a hardcoded Hugging Face token string as the default `--hf_token` argument. Please rotate that token and read strictly from `HF_TOKEN` environment variable (matching `plato_new`).
