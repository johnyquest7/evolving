# Teaching a 1B Local LLM New FDA Drugs in 40 Milliseconds — Without RAG or Fine-Tuning

Small local language models like **Gemma-3-1B** are fast, private, and cheap enough to run on a laptop. Their fatal flaw? **Their knowledge freezes the day training ends.** On newly approved 2025–2026 FDA medications, `Gemma-3-1B-IT` scores just **0.7–1.1%** — essentially zero.

Today, teams try to keep small models fresh in two ways, and both break down in high-stakes domains like medicine:
- **RAG (Retrieval-Augmented Generation)** bolts on a separate search engine and embedding model, stuffs long text chunks into every prompt, slows down time-to-first-token, and causes small 1B models to over-refuse or scramble exact drug dosages.
- **LoRA Fine-Tuning** requires slow GPU retraining, causes *catastrophic forgetting* of older facts, and cannot cleanly delete a superseded hospital protocol.

We asked a different question: **Can a frozen 1B model maintain its own plug-and-play external memory — learning a new drug in milliseconds, deleting outdated rules instantly, and searching its own mind with no external retriever?**

---

### Our Approach: Self-Routed Lossless KV Memory + Platonic Alignment

Our architecture (**Plato-KBLaM**, tested on our new **MedEvolve-KB** benchmark of 92 real 2025–2026 FDA approvals + 20 hospital protocol overrides) combines two core inspirations:

1. **Precomputed Lossless KV Memory (inspired by KBLaM & Block-Attention):** Instead of re-reading drug text on every query, we pass each clinical card through the frozen 1B model *once* (~40 ms) and save its native attention Key-Value (KV) tensors behind a shared chat prefix. At query time, we stitch the selected memory straight into the model's cache and only prefill the short question — leaving base weights 100% untouched.
2. **Zero-Training Self-Retrieval & Cross-Model Portability (inspired by Plato's Key & ColBERT):** Raw causal LLM embeddings normally perform poorly at search. We discovered two fixes: strip the massive `<bos>` attention-sink token (9× larger norm than content tokens), and score **token-to-token MaxSim** at Layer 20 using squared background-margin salience (`sharp`) — automatically suppressing boilerplate words while spotlighting exact drug names, dosages, and symptoms. Using closed-form Orthogonal Procrustes alignment on word-end states, we even port this memory across completely different model families (`MedGemma-4B → Gemma-3-1B → Llama-3.2-1B`) in **29 seconds** with zero training.

---

### What's Novel

- **No External Search Engine Needed:** Frozen 1B causal LLMs (`Gemma-3-1B` L20 and `Llama-3.2-1B` L10) beat dedicated neural embedders (`all-MiniLM-L6-v2`), `BM25`, and `Hybrid RRF` with **zero retrieval training**.
- **Gets *Better* Under Scale:** As distractors grow 45× (`112 → 5,000` cards), `BM25` collapses **-16 pts**, while our `self_maxsim` router stays flat at **95.3% Recall@1** (`3.96 ms` search on Apple Silicon).
- **Zero-Training Cross-Family Portability:** First demonstration of token-level memory transfer across both model scale *and* tokenizer families (`Gemma-3 → Llama-3`), lifting hard indirect clinical vignette recall **11×** over single-vector alignment (**88.0% vs. 8.0%**).

---

### Key Results (MacBook Pro Apple Silicon, `bfloat16`)

- **+9.1 pts higher overall accuracy** than Top-3 Hybrid RAG (**76.6% vs. 67.5%**, up from **1.1%** zero-shot; **94.6%** on direct drug facts).
- **+10 to +34 pts higher exact dosage fidelity** (**90.8% vs. 80.7%** concise prompt; **100% on dosing questions**).
- **2.27× faster Time-to-First-Token** (**23.1 ms** vs. **52.6 ms** for Hybrid RAG Top-3, including just **4.4 ms** to stitch cached memory).
- **2× better Refusal F1** (**0.816 vs. 0.396**) on out-of-KB drugs, **90% instant hot-swap deletion**, and **0.0% catastrophic forgetting**.

```mermaid
xychart-beta
    title "End-to-End Clinical Performance (%) — Base vs. Hybrid RAG vs. Ours (Arm 6)"
    x-axis ["Overall Acc", "Dosage Fidelity", "B1 Dosing", "B3 Vignettes", "Refusal F1 (x100)"]
    y-axis "Score (%)" 0 --> 100
    bar [1.1, 0.0, 0.0, 0.0, 10.8]
    bar [67.5, 80.7, 87.1, 52.0, 39.6]
    bar [76.6, 90.8, 100.0, 60.0, 81.6]
```
*Bars left-to-right: Base Zero-Shot (`Gemma-3-1B-IT`) · Arm 1 Hybrid RAG (Top-3) · **Arm 6 Lossless KV-Bank (`self_maxsim`, zero external retriever)**.*

```mermaid
xychart-beta
    title "Scaling to 5,000 Cards: Top-1 Retrieval Accuracy (Recall@1 %)"
    x-axis ["112", "500", "1000", "5000"]
    y-axis "Recall@1 (%)" 75 --> 100
    line [93.8, 95.3, 95.3, 95.3]
    line [95.6, 94.5, 93.8, 92.0]
    line [94.5, 93.4, 90.5, 78.5]
```
*Top line: **Ours (`self_maxsim` L20, 95.3% at M=5,000)** · Middle: Hybrid RRF (92.0%) · Bottom: BM25 (78.5%).*

---

### Why This Matters & Where You Can Use It

This turns any small laptop model into a **private, instantaneously editable knowledge engine**:
- **Hospitals & Clinics:** On-device clinical assistants updated daily with FDA approvals and hospital formularies — zero patient data sent to the cloud.
- **Legal, Finance & Compliance:** Inject new regulations in milliseconds and delete revoked policies cleanly with zero hallucinated leftovers.
- **Offline Edge & Field Devices:** Technical manuals and troubleshooting logs searchable with zero external vector database.

---

### Try It Live on Your Mac (Side-by-Side Chat UI)

Clone the repo ([github.com/johnyquest7/evolving](https://github.com/johnyquest7/evolving)) and launch the local playground comparing **Base `Gemma-3-1B`** vs. **Evolving Arm 6** side-by-side:

```bash
git clone https://github.com/johnyquest7/evolving.git && cd evolving
bash scripts/setup_mac_m5.sh
export HF_TOKEN="your_huggingface_token"
bash scripts/launch_chat.sh
```

**Prompts to try:**
- *2025 FDA Dosing:* `"What is the FDA-approved recommended dosage and administration for Nereus (tradipitant)?"`
- *Hospital Override:* `"Under Hospital Protocol v2026, what is the first-line medication and exact dose for uncomplicated community-acquired pneumonia?"`
- *Indirect Vignette (never names the drug!):* `"A 44-year-old man recovering from abdominoplasty needs a 2025 FDA-approved oral non-opioid NaV1.8 blocker. Which drug and schedule should be prescribed?"`

**Test live ~40 ms learning & instant deletion:** In the left sidebar, click **Demo Drug** (prefills a fictional 2026 cardiac drug, *CardioNova*, `45 mg twice daily`) → click **+ Inject into KV-Bank** → press **Send**. Watch Base refuse while Arm 6 answers with exact renal dosing — then click **Delete card & test unlearning** and ask again!

---

### Credits & Acknowledgments

This work builds directly on **KBLaM** (Microsoft Research), **Plato's Key** (Stanford Hazy Research), **ColBERT** late-interaction MaxSim (Khattab & Zaharia), **Gemma 3 & MedGemma** (Google DeepMind), **Llama 3.2** (Meta), and **openFDA** drug labeling data. Designed, engineered, and iteratively debugged with **Gemini 4 Neon** and **Antigravity**.
