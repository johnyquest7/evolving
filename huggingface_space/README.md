---
title: Plato-KBLaM · MedEvolve-KB
emoji: 🧬
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
suggested_hardware: t4-small
pinned: false
short_description: Teach a frozen 1B Gemma LLM new 2025-2026 FDA drugs in 40 ms
---

# Plato-KBLaM (`MedEvolve-KB`) — Live Side-by-Side Playground

Compare **Base `google/gemma-3-1b-it` (Zero-Shot)** side-by-side against **Arm 6 (Self-Routed Lossless KV-Bank, `self_maxsim` L20)** on **92 real post-cutoff 2025–2026 FDA novel drug approvals** and **20 hospital protocol overrides** — with **zero external search model**, **zero fine-tuning**, **live ~40 ms drug injection**, and **1-click unlearning**.

### Quick 30-Second Test
1. Click **`Nereus Exact Dose`** or **`Indirect Pain Vignette`** in the left sidebar to see Base fail while Arm 6 retrieves the exact 2025 FDA drug and dose using Layer-20 `self_maxsim`.
2. Click **`Prefill Demo`** (`CardioNova`) → **`+ Inject into KV-Bank`** → **`Send`** to teach the frozen model a brand-new drug in milliseconds.
3. Expand **`Routed Card`** → click **`Unlearn Card`** → re-ask the same question to verify instant O(1) deletion.

### Space Configuration
Because `google/gemma-3-1b-it` is a gated Hugging Face model, add your Hugging Face read token (with accepted Gemma-3 terms) as **`HF_TOKEN`** under **Settings → Variables and secrets**.

Full code, benchmarks, and paper tables: [github.com/johnyquest7/evolving](https://github.com/johnyquest7/evolving)
