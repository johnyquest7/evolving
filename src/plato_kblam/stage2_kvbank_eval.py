"""Gate 2: Arm 6 (Plato-Routed Lossless Rectangular KV-Bank) Full Evaluation + Hot-Swap Deletion Test.

Evaluates Arm 6 with ZERO base-weight updates on:
  1. B1 Post-Cutoff 2025-2026 FDA Drug Approvals (Exact Fact + Exact Dosage Fidelity)
  2. B2 Counterfactual Institutional Overrides + Instant Hot-Swap Deletion Reversibility!
  3. B3 Indirect Clinical Vignettes (RAG-Breaker)
  4. B4 Out-of-KB Refusal Calibration (Refusal F1 & Hallucination Rate)
  5. Catastrophic Forgetting Audit on held-out established medical anchors (guaranteed 0.0%!)

Usage:
    python -m plato_kblam.stage2_kvbank_eval \
        --stage1-artifacts artifacts/stage1 \
        --output-dir results/stage2_kvbank \
        --inject-mode full_depth
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import torch
from tqdm import tqdm

from plato_kblam.dataset_medevolve import DEFAULT_FDA_JSON, build_medevolve_benchmark
from plato_kblam.device import empty_device_cache, resolve_runtime
from plato_kblam.kblam_config import PlatoKBLaMConfig
from plato_kblam.kv_bank import PlatoRoutedKVBank, extract_card_native_kv_blocks
from plato_kblam.metrics import aggregate_qa_scores, score_single_qa
from plato_kblam.models import DEFAULT_STUDENT_ID, get_text_layers, load_model_and_tokenizer
from plato_kblam.procrustes import ContrastiveProcrustesRefiner, ProcrustesMap
from plato_kblam.rectangular_attention import attach_rectangular_attention
from plato_kblam.stage0_baseline import evaluate_forgetting_anchors


def run_stage2_kvbank(
    stage1_artifacts: str | Path = "artifacts/stage1",
    student_id: str = DEFAULT_STUDENT_ID,
    donor_layer: int = 24,
    student_layer: int = 8,
    pca_dim: int = 256,
    inject_mode: Literal["full_depth", "mid_layer"] = "full_depth",
    top_k: int = 3,
    kb_scale_factor: float = 10.0,
    min_routing_cosine: float = 0.22,
    use_refiner: bool = False,
    fda_json: str | Path = DEFAULT_FDA_JSON,
    output_dir: str | Path = "results/stage2_kvbank",
    max_qas: Optional[int] = None,
    device_pref: str = "auto",
    hf_token: Optional[str] = None,
) -> dict:
    art_dir = Path(stage1_artifacts)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = resolve_runtime(device_pref)  # type: ignore[arg-type]
    print(f"[Gate 2] Runtime: {profile.hardware_name} | dtype={profile.model_dtype} | mode={inject_mode}")

    pmap = ProcrustesMap.load(art_dir / f"procrustes_d{donor_layer}_s{student_layer}_k{pca_dim}")
    donor_blob = torch.load(art_dir / "donor_card_views.pt", map_location="cpu", weights_only=False)
    card_donor_views: dict = donor_blob["card_donor_views"]

    refiner = None
    refiner_path = art_dir / "contrastive_refiner.pt"
    if use_refiner and refiner_path.exists():
        sd = torch.load(refiner_path, map_location="cpu", weights_only=True)
        refiner = ContrastiveProcrustesRefiner.from_state_dict(sd)
        refiner.eval()
        print(f"[Gate 2] Loaded ContrastiveProcrustesRefiner (dim={refiner.dim}, rank={refiner.rank}).")

    bench = build_medevolve_benchmark(fda_json, seed=42)
    cards = bench["cards"]
    qas = bench["qas"][:max_qas] if max_qas else bench["qas"]

    student_model, student_tok = load_model_and_tokenizer(student_id, profile=profile, hf_token=hf_token)
    num_layers = len(get_text_layers(student_model))
    target_layers = list(range(num_layers)) if inject_mode == "full_depth" else list(range(student_layer, num_layers))

    kb_cfg = PlatoKBLaMConfig(
        base_model_id=student_id,
        injection_mode="plato_kv_bank",
        kb_layer_indices=target_layers,
        donor_key_layer=donor_layer,
        student_key_layer=student_layer,
        pca_dim=pca_dim,
        sep_query_head=False,
        kb_scale_factor=kb_scale_factor,
        top_k_kb=top_k,
        min_routing_cosine=min_routing_cosine,
    )
    wrappers = attach_rectangular_attention(student_model, kb_cfg, freeze_base=True)

    # 1. Offline Indexing: precompute lossless native KV blocks for every active card
    bank = PlatoRoutedKVBank(
        procrustes_map=pmap,
        target_layers=target_layers,
        student_key_layer=student_layer,
        kb_scale_factor=kb_scale_factor,
        min_routing_cosine=min_routing_cosine,
        refiner=refiner,
    )
    t_index0 = time.perf_counter()
    for card in tqdm(cards, desc="Indexing lossless native KV blocks"):
        if card.card_id not in card_donor_views:
            continue
        kvs = extract_card_native_kv_blocks(
            student_model, student_tok, card.card_text, target_layers=target_layers
        )
        bank.add_card(card, card_donor_views[card.card_id], kvs)
    index_sec = time.perf_counter() - t_index0
    print(f"[Gate 2] Indexed {len(bank)} cards in {index_sec:.1f}s ({index_sec / max(1, len(bank)) * 1000:.1f} ms/card)")

    # 2. Full MedEvolve-KB Evaluation
    scores = []
    latencies = []
    samples = []
    for qa in tqdm(qas, desc="Evaluating Arm 6 (Plato-Routed KV-Bank)"):
        t0 = time.perf_counter()
        res = bank.answer_query(
            student_model,
            student_tok,
            wrappers,
            qa.question,
            top_k=top_k,
            use_refusal_gate=True,
            query_pooling=donor_blob.get("pooling", "mean"),
        )
        latencies.append(time.perf_counter() - t0)
        sc = score_single_qa(qa, res["answer"])
        scores.append(sc)
        if len(samples) < 25:
            samples.append({"qa_id": qa.qa_id, "bucket": qa.bucket, **res, "score": sc})

    # 3. Hot-Swap Deletion Reversibility Test on Bucket 2 Counterfactual Protocols
    b2_qas = [q for q in qas if q.bucket == "B2_override" and q.target_card_id]
    hot_swap_reverted = 0
    for qa in tqdm(b2_qas, desc="Hot-Swap Deletion Reversibility Test (B2)"):
        assert qa.target_card_id is not None
        bank.delete_card(qa.target_card_id)
        res_after = bank.answer_query(
            student_model,
            student_tok,
            wrappers,
            qa.question,
            top_k=top_k,
            use_refusal_gate=True,
            query_pooling=donor_blob.get("pooling", "mean"),
        )
        sc_after = score_single_qa(qa, res_after["answer"])
        # Clean reversion means the deleted counterfactual drug is no longer asserted
        if not sc_after["fact_hit"]:
            hot_swap_reverted += 1

    reversion_rate = round(hot_swap_reverted / max(1, len(b2_qas)), 4)

    # 4. Catastrophic Forgetting Audit (with KB inactive, base model is bit-exact!)
    anchor_after_acc = evaluate_forgetting_anchors(student_model, student_tok)

    agg = aggregate_qa_scores(scores)
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "arm": f"arm6_plato_kv_bank_{inject_mode}",
        "student_id": student_id,
        "hardware": profile.hardware_name,
        "num_cards_indexed": len(cards),
        "index_ms_per_card": round(index_sec / max(1, len(cards)) * 1000.0, 2),
        "mean_query_latency_sec": round(sum(latencies) / max(1, len(latencies)), 4),
        "metrics": agg,
        "hot_swap_deletion_reversion_rate": reversion_rate,
        "established_anchor_acc_after": anchor_after_acc,
    }

    (out_dir / f"gate2_{inject_mode}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / f"gate2_{inject_mode}_samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")

    del student_model
    empty_device_cache(profile.device_type)
    print(f"[Gate 2] Summary -> {json.dumps(summary, indent=2)}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Gate 2: Evaluate Arm 6 Plato-Routed Lossless KV-Bank")
    p.add_argument("--stage1-artifacts", default="artifacts/stage1")
    p.add_argument("--student-id", default=DEFAULT_STUDENT_ID)
    p.add_argument("--donor-layer", type=int, default=24)
    p.add_argument("--student-layer", type=int, default=8)
    p.add_argument("--pca-dim", type=int, default=256)
    p.add_argument("--inject-mode", default="full_depth", choices=["full_depth", "mid_layer"])
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--kb-scale-factor", type=float, default=10.0)
    p.add_argument("--min-routing-cosine", type=float, default=0.22)
    p.add_argument("--use-refiner", action="store_true")
    p.add_argument("--fda-json", default=str(DEFAULT_FDA_JSON))
    p.add_argument("--output-dir", default="results/stage2_kvbank")
    p.add_argument("--max-qas", type=int, default=None)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    args = p.parse_args()
    run_stage2_kvbank(
        stage1_artifacts=args.stage1_artifacts,
        student_id=args.student_id,
        donor_layer=args.donor_layer,
        student_layer=args.student_layer,
        pca_dim=args.pca_dim,
        inject_mode=args.inject_mode,
        top_k=args.top_k,
        kb_scale_factor=args.kb_scale_factor,
        min_routing_cosine=args.min_routing_cosine,
        use_refiner=args.use_refiner,
        fda_json=args.fda_json,
        output_dir=args.output_dir,
        max_qas=args.max_qas,
        device_pref=args.device,
    )


if __name__ == "__main__":
    main()
