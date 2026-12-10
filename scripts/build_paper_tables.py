#!/usr/bin/env python3
"""Step 5: Consolidate Stage 0-4 + Scaling JSON results into Paper Tables (Markdown + LaTeX) & Plots.

Reads whichever result files currently exist under `--results-dir` (gracefully skipping arms
that have not yet been run) and generates:
  - `paper_tables.md`: Unified Markdown report covering Table 1 (all 7 arms), Table 2 (Gate 1
    zero-training retrieval), Table 3 (M=112..5000 scaling curve & TTFT), and Table 4 (Gate 4
    cross-family portability).
  - `table1_main_arms.tex`: Publication-ready LaTeX `booktabs` table for Table 1.
  - `fig_scaling_curve.png` / `.pdf`: Scaling plots (when `scaling_summary.json` is present).

Usage:
    python scripts/build_paper_tables.py --results-dir results --output-dir results/paper
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional


def _load_json(path: Path) -> Optional[dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _pct(val: Optional[float], digits: int = 1) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.{digits}f}%"


def _pct_tex(val: Optional[float], digits: int = 1) -> str:
    if val is None:
        return "--"
    return f"{val * 100:.{digits}f}\\%"


def _num(val: Optional[float], digits: int = 3) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}"


def _extract_arm_row(
    label: str,
    metrics: dict[str, Any],
    *,
    baseline_anchor_acc: Optional[float] = None,
    anchor_after: Optional[float] = None,
    hot_swap_rev: Optional[float] = None,
    latency_sec: Optional[float] = None,
) -> dict[str, Any]:
    buckets = metrics.get("by_bucket", {})
    b1_direct = buckets.get("B1_direct", {}).get("accuracy")
    b1_dosing = buckets.get("B1_dosing", {}).get("accuracy")
    b1_mech = buckets.get("B1_mechanism", {}).get("accuracy")
    b2 = buckets.get("B2_override", {}).get("accuracy")
    b3 = buckets.get("B3_vignette", {}).get("accuracy")

    forgetting_drop: Optional[float] = None
    if baseline_anchor_acc is not None and anchor_after is not None:
        forgetting_drop = round(max(0.0, baseline_anchor_acc - anchor_after), 4)

    return {
        "arm": label,
        "overall_acc": metrics.get("answerable_accuracy"),
        "dose_acc": metrics.get("exact_numeric_fidelity"),
        "b1_direct": b1_direct,
        "b1_dosing": b1_dosing,
        "b1_mech": b1_mech,
        "b2_override": b2,
        "b3_vignette": b3,
        "refusal_f1": metrics.get("refusal_f1"),
        "hot_swap_rev": hot_swap_rev,
        "forgetting_drop": forgetting_drop,
        "latency_sec": latency_sec,
    }


def collect_main_arm_rows(results_dir: Path) -> tuple[list[dict[str, Any]], Optional[float]]:
    rows: list[dict[str, Any]] = []
    baseline_anchor: Optional[float] = None

    # Stage 0: Arm 0 (Zero-Shot) & Arm 1 (Hybrid RAG)
    s0 = _load_json(results_dir / "stage0_baseline" / "stage0_summary.json")
    if s0 is not None:
        baseline_anchor = s0.get("established_anchor_baseline_acc")
        if "arm0_zeroshot" in s0:
            rows.append(
                _extract_arm_row(
                    "Arm 0: Zero-Shot (Gemma-3-1B-IT)",
                    s0["arm0_zeroshot"],
                    baseline_anchor_acc=baseline_anchor,
                    anchor_after=baseline_anchor,
                    latency_sec=s0["arm0_zeroshot"].get("mean_latency_sec"),
                )
            )
        if "arm1_hybrid_rag" in s0:
            rows.append(
                _extract_arm_row(
                    f"Arm 1: Hybrid RAG (Top-{s0['arm1_hybrid_rag'].get('top_k', 3)})",
                    s0["arm1_hybrid_rag"],
                    baseline_anchor_acc=baseline_anchor,
                    anchor_after=baseline_anchor,
                    latency_sec=s0["arm1_hybrid_rag"].get("mean_latency_sec"),
                )
            )

    # Stage 3: Arms 2-5 (LoRA, Classic KBLaM, Plato-KBLaM-1, Plato-KBLaM-4)
    s3_dir = results_dir / "stage3_train"
    arm_labels = [
        ("lora", "Arm 2: LoRA Fine-Tuning"),
        ("classic_kblam", "Arm 3: Classic KBLaM (MiniLM)"),
        ("plato_kblam_1", "Arm 4: Plato-KBLaM (1-slot)"),
        ("plato_kblam_4", "Arm 5: Plato-KBLaM (4-slot)"),
    ]
    for stem, label in arm_labels:
        data = _load_json(s3_dir / f"{stem}_summary.json")
        if data is not None and "metrics" in data:
            rows.append(
                _extract_arm_row(
                    label,
                    data["metrics"],
                    baseline_anchor_acc=baseline_anchor,
                    anchor_after=data.get("established_anchor_acc_after"),
                    hot_swap_rev=data.get("hot_swap_deletion_reversion_rate"),
                    latency_sec=data.get("mean_query_latency_sec"),
                )
            )

    # Stage 2: Arm 6 (Lossless Rectangular KV-Bank variants)
    s2_dir = results_dir / "stage2_kvbank"
    if s2_dir.exists():
        for p in sorted(s2_dir.glob("gate2_*_summary.json")):
            data = _load_json(p)
            if data is None or "metrics" not in data:
                continue
            # Skip legacy pre-79e4eef debug summaries that lack router/top_k metadata
            if "router" not in data or "top_k" not in data:
                continue
            router = data["router"]
            top_k = data["top_k"]
            adap = data.get("adaptive_ratio", 0.0)
            n_dist = data.get("num_distractors", 0)
            cfg_parts = [f"K={top_k}"]
            if adap and adap > 1.0:
                cfg_parts.append(f"adap={adap:g}")
            if n_dist:
                cfg_parts.append(f"+{n_dist}d")
            label = f"Arm 6: KV-Bank ({router}, {', '.join(cfg_parts)})"
            rows.append(
                _extract_arm_row(
                    label,
                    data["metrics"],
                    baseline_anchor_acc=baseline_anchor,
                    anchor_after=data.get("established_anchor_acc_after"),
                    hot_swap_rev=data.get("hot_swap_deletion_reversion_rate"),
                    latency_sec=data.get("mean_query_latency_sec"),
                )
            )

    return rows, baseline_anchor


def render_table1_markdown(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No Stage 0 / Stage 2 / Stage 3 summary files found yet._\n"
    lines = [
        "| Arm | Overall Acc | Dosage Fidelity | B1 Direct | B1 Dosing | B1 Mech | B2 Override | B3 Vignettes | Refusal F1 | Hot-Swap Rev | Forgetting Drop | Latency (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['arm']} | {_pct(r['overall_acc'])} | {_pct(r['dose_acc'])} | "
            f"{_pct(r['b1_direct'])} | {_pct(r['b1_dosing'])} | {_pct(r['b1_mech'])} | "
            f"{_pct(r['b2_override'])} | {_pct(r['b3_vignette'])} | {_num(r['refusal_f1'])} | "
            f"{_pct(r['hot_swap_rev'])} | {_pct(r['forgetting_drop'])} | "
            f"{_num(r['latency_sec'], 3) if r['latency_sec'] is not None else '—'} |"
        )
    return "\n".join(lines) + "\n"


def render_table1_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Overall} & \textbf{Dosage} & \textbf{B2 Over.} & \textbf{B3 Vig.} & \textbf{Ref. F1} & \textbf{Del. Rev.} & \textbf{Forget $\downarrow$} & \textbf{Lat. (s)} \\",
        r"\midrule",
    ]
    for r in rows:
        arm_tex = r["arm"].replace("_", r"\_")
        lat_str = f"{r['latency_sec']:.3f}" if r["latency_sec"] is not None else "--"
        f1_str = f"{r['refusal_f1']:.3f}" if r["refusal_f1"] is not None else "--"
        lines.append(
            f"{arm_tex} & {_pct_tex(r['overall_acc'])} & {_pct_tex(r['dose_acc'])} & "
            f"{_pct_tex(r['b2_override'])} & {_pct_tex(r['b3_vignette'])} & "
            f"{f1_str} & {_pct_tex(r['hot_swap_rev'])} & {_pct_tex(r['forgetting_drop'])} & {lat_str} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{End-to-end MedEvolve-KB clinical accuracy, exact numeric dosage fidelity, hot-swap deletion reversibility, and catastrophic forgetting across all evaluation arms.}",
            r"\label{tab:main_arms}",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines) + "\n"


def render_gate1_markdown(g1: Optional[dict[str, Any]]) -> str:
    if g1 is None:
        return "_No `results/stage1_gate/gate1_summary.json` found yet._\n"
    lines = [
        "| Retriever | Overall R@1 | Overall R@5 | Overall MRR | B2 R@5 | B3 Vig R@1 | B3 Vig R@5 | B3 MRR |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    combined: dict[str, dict[str, Any]] = {}
    for k, v in g1.get("maxsim_comparison", {}).items():
        if k.endswith("_sharp"):
            combined[k] = v
    for k in ("bm25", "dense_minilm", "plato_zero_shot_pca256_centered", "random_orthogonal_control"):
        if k in g1.get("retrieval_comparison", {}):
            combined[k] = g1["retrieval_comparison"][k]

    for name, bd in combined.items():
        ov = bd.get("overall", {})
        b2 = bd.get("B2_override", {})
        b3 = bd.get("B3_vignette", {})
        lines.append(
            f"| `{name}` | {_pct(ov.get('recall@1'))} | {_pct(ov.get('recall@5'))} | "
            f"{_num(ov.get('mrr'))} | {_pct(b2.get('recall@5'))} | "
            f"{_pct(b3.get('recall@1'))} | {_pct(b3.get('recall@5'))} | {_num(b3.get('mrr'))} |"
        )
    return "\n".join(lines) + "\n"


def render_scaling_markdown(sc: Optional[dict[str, Any]]) -> str:
    if sc is None:
        return "_No `results/stage2_scaling/scaling_summary.json` found yet._\n"
    lines = [
        "| M (Cards) | Retriever | Overall R@1 | Overall R@5 | B3 Vig R@1 | B3 Vig R@5 | RAM (MB) | Search (ms) | Total Query (ms) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m_str, entry in sc.get("scaling_by_m", {}).items():
        for name, r in entry.get("retrievers", {}).items():
            ov = r["metrics"].get("overall", {})
            b3 = r["metrics"].get("B3_vignette", {})
            search_ms = r.get("search_only_ms_mean")
            lines.append(
                f"| {m_str} | `{name}` | {_pct(ov.get('recall@1'))} | {_pct(ov.get('recall@5'))} | "
                f"{_pct(b3.get('recall@1'))} | {_pct(b3.get('recall@5'))} | "
                f"{r.get('index_ram_mb', 0.0):.2f} | "
                f"{f'{search_ms:.2f}' if search_ms is not None else '—'} | "
                f"{r.get('total_query_ms_mean', 0.0):.2f} |"
            )
    ttft = sc.get("ttft_profile")
    if ttft:
        st1 = ttft.get("arm6_kvbank_k1_stitch_ms_mean")
        st3 = ttft.get("arm6_kvbank_k3_stitch_ms_mean")
        st1_note = f" (cache stitch: `{st1} ms`)" if st1 is not None else ""
        st3_note = f" (cache stitch: `{st3} ms`)" if st3 is not None else ""
        lines.extend(
            [
                "",
                "**TTFT Latency Profile (Arm 1 Hybrid RAG vs. Arm 6 Shared-Prefix KV-Bank):**",
                f"- Arm 1 RAG (K=1): `{ttft.get('arm1_rag_k1_ttft_ms_mean')} ms` | Arm 1 RAG (K=3): `{ttft.get('arm1_rag_k3_ttft_ms_mean')} ms`",
                f"- Arm 6 KV-Bank (K=1): `{ttft.get('arm6_kvbank_k1_ttft_ms_mean')} ms`{st1_note} (**{ttft.get('speedup_kvbank_k1_vs_rag_k3')}×** vs RAG K=3)",
                f"- Arm 6 KV-Bank (K=3): `{ttft.get('arm6_kvbank_k3_ttft_ms_mean')} ms`{st3_note} (**{ttft.get('speedup_kvbank_k3_vs_rag_k3')}×** vs RAG K=3)",
                f"- KV-Bank footprint: `{ttft.get('kv_bank_mb_per_card')} MB/card` (`{ttft.get('kv_index_ms_per_card')} ms/card` index time)",
            ]
        )
    return "\n".join(lines) + "\n"


def render_gate4_markdown(g4: Optional[dict[str, Any]]) -> str:
    if g4 is None:
        return "_No `results/stage4_portability/gate4_portability_summary.json` found yet._\n"
    lines: list[str] = []
    ms = g4.get("token_level_maxsim_portability")
    if ms:
        lines.append(
            f"**Chain:** `{ms.get('chain')}` | **Calibration:** `{ms.get('calibration_mode')}` "
            f"(`N = {ms.get('calibration_pairs')}`) | **Port time:** `{g4.get('zero_retraining_port_time_sec')} s`\n"
        )
        lines.extend(
            [
                "| Method | Overall R@1 | Overall R@5 | Overall MRR | B2 R@5 | B3 Vig R@1 | B3 Vig R@5 |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for label, key in [
            ("Target Self-MaxSim (`sharp`)", "target_self_maxsim_sharp"),
            (f"Chained Plato-MaxSim (`{ms.get('best_rank')}`, `sharp`)", "plato_chained_best_maxsim_sharp"),
            ("Random Orthogonal Control", "random_control_maxsim_sharp"),
        ]:
            bd = ms.get(key, {})
            ov = bd.get("overall", {})
            b2 = bd.get("B2_override", {})
            b3 = bd.get("B3_vignette", {})
            lines.append(
                f"| {label} | {_pct(ov.get('recall@1'))} | {_pct(ov.get('recall@5'))} | "
                f"{_num(ov.get('mrr'))} | {_pct(b2.get('recall@5'))} | "
                f"{_pct(b3.get('recall@1'))} | {_pct(b3.get('recall@5'))} |"
            )
    leg = g4.get("legacy_single_vec_portability")
    if leg:
        ov = leg.get("chained_retrieval_overall", {})
        b3 = leg.get("chained_retrieval_B3_vignette", {})
        lines.append(
            f"\n_Legacy single-vector chained Procrustes (`{leg.get('chain')}`):_ "
            f"Overall R@1={_pct(ov.get('recall@1'))}, R@5={_pct(ov.get('recall@5'))}, "
            f"B3 R@5={_pct(b3.get('recall@5'))}"
        )
    return "\n".join(lines) + "\n"


def plot_scaling_curves(sc: dict[str, Any], out_dir: Path) -> Optional[Path]:
    """Generate a 3-panel publication figure from `scaling_summary.json` if matplotlib is available."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    scaling_by_m = sc.get("scaling_by_m", {})
    if not scaling_by_m:
        return None

    ms = sorted(int(k) for k in scaling_by_m.keys())
    retriever_names = list(next(iter(scaling_by_m.values()))["retrievers"].keys())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=160)
    styles = {
        "bm25": ("#64748b", "--", "s"),
        "dense_minilm": ("#2563eb", "-.", "^"),
        "hybrid_rrf": ("#0ea5e9", ":", "D"),
    }

    for name in retriever_names:
        if name.startswith("self_maxsim"):
            color, ls, mk = "#16a34a", "-", "o"
        elif name.startswith("plato_maxsim"):
            color, ls, mk = "#9333ea", "-", "P"
        else:
            color, ls, mk = styles.get(name, ("#334155", "-", "o"))

        ov_r5 = [scaling_by_m[str(m)]["retrievers"][name]["metrics"]["overall"]["recall@5"] * 100.0 for m in ms]
        b3_r5 = [
            scaling_by_m[str(m)]["retrievers"][name]["metrics"].get("B3_vignette", {}).get("recall@5", 0.0) * 100.0
            for m in ms
        ]
        lat_ms = [scaling_by_m[str(m)]["retrievers"][name]["total_query_ms_mean"] for m in ms]

        axes[0].plot(ms, ov_r5, label=name, color=color, linestyle=ls, marker=mk, linewidth=2)
        axes[1].plot(ms, b3_r5, label=name, color=color, linestyle=ls, marker=mk, linewidth=2)
        axes[2].plot(ms, lat_ms, label=name, color=color, linestyle=ls, marker=mk, linewidth=2)

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(ms)
        ax.set_xticklabels([str(m) for m in ms])
        ax.set_xlabel("KB Size M (Cards)")
        ax.grid(True, alpha=0.3)

    axes[0].set_title("Overall Recall@5 vs. KB Size")
    axes[0].set_ylabel("Recall@5 (%)")
    axes[0].set_ylim(0, 105)

    axes[1].set_title("B3 Indirect Vignette Recall@5 vs. KB Size")
    axes[1].set_ylabel("Recall@5 (%)")
    axes[1].set_ylim(0, 105)

    axes[2].set_title("Mean Total Query Routing Latency")
    axes[2].set_ylabel("Latency (ms)")

    axes[0].legend(loc="lower left", fontsize=8, frameon=True)
    fig.tight_layout()

    png_path = out_dir / "fig_scaling_curve.png"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(out_dir / "fig_scaling_curve.pdf", bbox_inches="tight")
    plt.close(fig)
    return png_path


def build_paper_tables(results_dir: str | Path = "results", output_dir: str | Path = "results/paper") -> dict[str, Any]:
    res_dir = Path(results_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, baseline_anchor = collect_main_arm_rows(res_dir)
    g1 = _load_json(res_dir / "stage1_gate" / "gate1_summary.json")
    sc = _load_json(res_dir / "stage2_scaling" / "scaling_summary.json")
    g4 = _load_json(res_dir / "stage4_portability" / "gate4_portability_summary.json")

    md_sections = [
        "# Plato-KBLaM (`MedEvolve-KB`) — Consolidated Paper Results\n",
        "## Table 1: End-to-End QA Comparison Across All Arms\n",
        render_table1_markdown(rows),
        "## Table 2: Gate 1 Zero-Training Internal Retrieval Diagnostic\n",
        render_gate1_markdown(g1),
        "## Table 3: KB Scaling Curve (`M = 112 -> 5,000`) & TTFT Speedup\n",
        render_scaling_markdown(sc),
        "## Table 4: Gate 4 Cross-Family Platonic Portability (`MedGemma-4B -> Gemma-3-1B -> Llama-3.2-1B`)\n",
        render_gate4_markdown(g4),
    ]
    md_text = "\n".join(md_sections)
    md_path = out_dir / "paper_tables.md"
    md_path.write_text(md_text, encoding="utf-8")

    tex_path = out_dir / "table1_main_arms.tex"
    tex_path.write_text(render_table1_latex(rows), encoding="utf-8")

    fig_path = plot_scaling_curves(sc, out_dir) if sc is not None else None
    print(f"[Paper] Wrote {md_path} ({len(rows)} arms), {tex_path}" + (f", {fig_path}" if fig_path else ""))
    return {
        "n_arms": len(rows),
        "baseline_anchor_acc": baseline_anchor,
        "markdown_path": str(md_path),
        "latex_path": str(tex_path),
        "figure_path": str(fig_path) if fig_path else None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build consolidated Markdown/LaTeX paper tables and scaling figures.")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--output-dir", default="results/paper")
    args = p.parse_args()
    build_paper_tables(results_dir=args.results_dir, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
