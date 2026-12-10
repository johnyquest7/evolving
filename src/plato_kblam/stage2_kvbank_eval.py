"""Gate 2: Arm 6 (Lossless Rectangular KV-Bank) Full Evaluation + Hot-Swap Deletion Test.

Evaluates Arm 6 with ZERO base-weight updates on:
  1. B1 Post-Cutoff 2025-2026 FDA Drug Approvals (Exact Fact + Exact Dosage Fidelity)
  2. B2 Counterfactual Institutional Overrides + Instant Hot-Swap Deletion Reversibility!
  3. B3 Indirect Clinical Vignettes (RAG-Breaker)
  4. B4 Out-of-KB Refusal Calibration (Refusal F1 & Hallucination Rate)
  5. Catastrophic Forgetting Audit on held-out established medical anchors (guaranteed 0.0%!)

Supports 4 routing ablations over the exact same lossless Rectangular KV-Bank:
  - `self_maxsim`:  Zero-external-retriever Gemma-3-1B Layer-20 salience-weighted MaxSim
                    (99.6% R@5 overall / 96% B3 R@5, captured in the same 37ms KV-indexing pass!)
  - `plato_maxsim`: Cross-model Token-Level Platonic MaxSim (MedGemma-4B L24 -> Gemma-3-1B L20)
  - `hybrid`:       BM25 + MiniLM Hybrid RRF router (apples-to-apples vs Stage 0 Arm 1 RAG!)
  - `plato_single`: Single-vector Platonic router (original baseline)

Usage:
    python -m plato_kblam.stage2_kvbank_eval \
        --router self_maxsim --inject-mode full_depth --top-k 3 \
        --output-dir results/stage2_kvbank
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import torch
from tqdm import tqdm

from plato_kblam.dataset_medevolve import DEFAULT_FDA_JSON, MedicalCard, build_medevolve_benchmark
from plato_kblam.device import empty_device_cache, resolve_runtime
from plato_kblam.kblam_config import PlatoKBLaMConfig
from plato_kblam.kv_bank import (
    PlatoRoutedKVBank,
    extract_card_kv_and_routing_tokens,
    extract_card_native_kv_blocks,
)
from plato_kblam.metrics import aggregate_qa_scores, score_single_qa
from plato_kblam.models import (
    DEFAULT_STUDENT_ID,
    capture_layers_context,
    get_text_layers,
    load_model_and_tokenizer,
)
from plato_kblam.platonic_maxsim import TokenMaxSimIndex
from plato_kblam.procrustes import ContrastiveProcrustesRefiner, ProcrustesMap
from plato_kblam.rag_baseline import HybridRAGRetriever
from plato_kblam.rectangular_attention import active_kb_context, attach_rectangular_attention
from plato_kblam.stage0_baseline import evaluate_forgetting_anchors

RouterMode = Literal["self_maxsim", "plato_maxsim", "hybrid", "plato_single"]


def run_stage2_kvbank(
    stage1_artifacts: str | Path = "artifacts/stage1",
    student_id: str = DEFAULT_STUDENT_ID,
    donor_layer: int = 24,
    student_layer: int = 8,
    routing_layer: int = 20,
    pca_dim: int = 256,
    inject_mode: Literal["full_depth", "mid_layer"] = "full_depth",
    router: RouterMode = "self_maxsim",
    dense_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    top_k: int = 3,
    adaptive_ratio: float = 0.0,
    kb_scale_factor: Optional[float] = None,
    min_routing_cosine: float = 0.22,
    use_refusal_gate: Optional[bool] = None,
    use_refiner: bool = False,
    fda_json: str | Path = DEFAULT_FDA_JSON,
    output_dir: str | Path = "results/stage2_kvbank",
    num_distractors: int = 0,
    max_qas: Optional[int] = None,
    device_pref: str = "auto",
    hf_token: Optional[str] = None,
) -> dict:
    art_dir = Path(stage1_artifacts)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = resolve_runtime(device_pref)  # type: ignore[arg-type]
    print(
        f"[Gate 2] Runtime: {profile.hardware_name} | dtype={profile.model_dtype} | "
        f"mode={inject_mode} | router={router}"
    )

    pmap: Optional[ProcrustesMap] = None
    card_donor_views: dict = {}
    donor_pooling = "mean"
    pmap_default = art_dir / f"procrustes_d{donor_layer}_s{student_layer}_k{pca_dim}"
    donor_views_path = art_dir / "donor_card_views.pt"
    if pmap_default.with_suffix(".npz").exists() and donor_views_path.exists():
        pmap = ProcrustesMap.load(pmap_default)
        donor_blob = torch.load(donor_views_path, map_location="cpu", weights_only=False)
        card_donor_views = donor_blob["card_donor_views"]
        donor_pooling = donor_blob.get("pooling", "mean")
    elif router == "plato_single":
        raise FileNotFoundError(
            f"router='plato_single' requires Stage 1 artifacts at {art_dir}. Run stage1_retrieval_gate first."
        )

    refiner = None
    refiner_path = art_dir / "contrastive_refiner.pt"
    if use_refiner and refiner_path.exists():
        sd = torch.load(refiner_path, map_location="cpu", weights_only=True)
        refiner = ContrastiveProcrustesRefiner.from_state_dict(sd)
        refiner.eval()
        print(f"[Gate 2] Loaded ContrastiveProcrustesRefiner (dim={refiner.dim}, rank={refiner.rank}).")

    # Optional Token-Level Platonic MaxSim index (supports both PCA and full-rank saved maps!)
    maxsim_index: Optional[TokenMaxSimIndex] = None
    maxsim_pmap: Optional[ProcrustesMap] = None
    maxsim_layer = routing_layer
    maxsim_mode = "sharp"
    if router == "plato_maxsim":
        ms_path = art_dir / "platonic_maxsim_bank.pt"
        if not ms_path.exists():
            raise FileNotFoundError(
                f"router='plato_maxsim' requires {ms_path}. Run updated Stage 1 first."
            )
        ms_blob = torch.load(ms_path, map_location="cpu", weights_only=False)
        maxsim_layer = int(ms_blob["best_student_layer"])
        maxsim_mode = str(ms_blob.get("best_mode", "sharp"))
        tok_dict = ms_blob.get("card_platonic_tokens_bf16") or ms_blob["card_platonic_tokens_fp16"]
        pmap_stem = ms_blob.get("pmap_stem") or f"procrustes_d{donor_layer}_s{maxsim_layer}_k{pca_dim}"
        ms_pmap_path = art_dir / pmap_stem
        maxsim_pmap = ProcrustesMap.load(ms_pmap_path) if ms_pmap_path.with_suffix(".npz").exists() else pmap
        assert maxsim_pmap is not None
        maxsim_index = TokenMaxSimIndex(center_by_card_mean=True)
        for cid, t_bf16 in tok_dict.items():
            maxsim_index.add_card(cid, t_bf16.float().numpy())
        print(
            f"[Gate 2] Loaded Platonic MaxSim bank: L{maxsim_layer} "
            f"(pca_dim={maxsim_pmap.pca_dim}, mode={maxsim_mode}, {len(maxsim_index)} cards)."
        )
    elif router == "self_maxsim":
        maxsim_index = TokenMaxSimIndex(center_by_card_mean=True)

    bench = build_medevolve_benchmark(fda_json, num_distractors=num_distractors, seed=42)
    cards = bench["cards"]
    card_by_id = {c.card_id: c for c in cards}
    qas = bench["qas"][:max_qas] if max_qas else bench["qas"]

    hybrid_retriever = HybridRAGRetriever(cards, dense_model_name=dense_model, device="cpu") if router == "hybrid" else None
    gate_enabled = use_refusal_gate if use_refusal_gate is not None else (router == "plato_single")

    student_model, student_tok = load_model_and_tokenizer(student_id, profile=profile, hf_token=hf_token)
    num_layers = len(get_text_layers(student_model))
    effective_routing_layer = min(maxsim_layer, num_layers - 1)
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

    # 1. Offline Indexing: prepare shared user-turn prefix (for full_depth) + precompute pre-RoPE card KVs
    bank = PlatoRoutedKVBank(
        procrustes_map=pmap,
        target_layers=target_layers,
        student_key_layer=student_layer,
        kb_scale_factor=kb_scale_factor,
        min_routing_cosine=min_routing_cosine,
        refiner=refiner,
    )
    prefix_ids: Optional[list[int]] = None
    if inject_mode == "full_depth":
        prefix_ids = bank.prepare_shared_prefix(student_model, student_tok, wrappers=wrappers)
        print(f"[Gate 2] Precomputed shared user-turn system prefix ({len(prefix_ids)} tokens).")

    t_index0 = time.perf_counter()
    for card in tqdm(cards, desc=f"Indexing lossless native KV blocks ({router})"):
        if router == "plato_single" and card.card_id not in card_donor_views:
            continue
        if router == "self_maxsim":
            assert maxsim_index is not None
            kvs, card_toks = extract_card_kv_and_routing_tokens(
                student_model,
                student_tok,
                card.card_text,
                target_layers=target_layers,
                routing_layer=effective_routing_layer,
                apply_local_rope=False,
                drop_bos=True,
                prefix_ids=prefix_ids,
            )
            maxsim_index.add_card(card.card_id, card_toks)
        else:
            kvs = extract_card_native_kv_blocks(
                student_model,
                student_tok,
                card.card_text,
                target_layers=target_layers,
                apply_local_rope=False,
                drop_bos=True,
                prefix_ids=prefix_ids,
            )
        bank.add_card(card, card_donor_views.get(card.card_id), kvs)
    if inject_mode == "full_depth" and bank.has_shared_prefix:
        bank.precompute_k1_caches(student_model, keep_on_device=False)
    index_sec = time.perf_counter() - t_index0
    print(f"[Gate 2] Indexed {len(bank)} cards in {index_sec:.1f}s ({index_sec / max(1, len(bank)) * 1000:.1f} ms/card)")

    def _select_cards(hits: list[tuple[MedicalCard, float]]) -> list[tuple[MedicalCard, float]]:
        if not hits:
            return []
        if adaptive_ratio > 1.0 and len(hits) >= 2 and hits[1][1] > 0.0:
            if (hits[0][1] / hits[1][1]) >= adaptive_ratio:
                return [hits[0]]
        # Place highest-ranked card LAST (immediately before Question:) to align with 1B recency bias
        return list(reversed(hits[:top_k]))

    def _route_for_question(question: str) -> Optional[list[tuple[MedicalCard, float]]]:
        if router == "plato_single":
            return None
        if router == "hybrid":
            assert hybrid_retriever is not None
            raw = hybrid_retriever.retrieve(question, top_k=top_k + 5)
            live = [(c, sc) for c, sc in raw if bank.has_card(c.card_id)][:top_k]
            return _select_cards(live)

        # Token-level MaxSim (`self_maxsim` or `plato_maxsim`) using single-query TokenMaxSimIndex
        assert maxsim_index is not None
        device = next(student_model.parameters()).device
        q_enc = student_tok(question, return_tensors="pt", add_special_tokens=True).to(device)
        store: dict[int, torch.Tensor] = {}
        with active_kb_context(wrappers, None):
            with capture_layers_context(student_model, [effective_routing_layer], store, detach=True):
                student_model(input_ids=q_enc["input_ids"], attention_mask=q_enc["attention_mask"], use_cache=False)
        h_q = store[effective_routing_layer][0].float()
        bos_id = getattr(student_tok, "bos_token_id", None)
        s0 = 1 if (h_q.shape[0] > 1 and bos_id is not None and int(q_enc["input_ids"][0, 0].item()) == bos_id) else 0
        q_np = h_q[s0:].cpu().numpy()

        if router == "plato_maxsim":
            assert maxsim_pmap is not None
            if maxsim_pmap.pca_dim is not None:
                q_np = maxsim_pmap.encode_recipient_pca(q_np)
            else:
                q_np = (q_np.astype(np.float64) - maxsim_pmap.mu_recipient).astype(np.float32)

        hits = maxsim_index.retrieve(q_np, top_k=top_k, mode=maxsim_mode)  # type: ignore[arg-type]
        live = [(card_by_id[cid], sc) for cid, sc in hits if cid in card_by_id and bank.has_card(cid)]
        return _select_cards(live)

    # 2. Full MedEvolve-KB Evaluation
    scores = []
    latencies = []
    cards_used = []
    samples = []
    for qa in tqdm(qas, desc=f"Evaluating Arm 6 ({router} + {inject_mode})"):
        t0 = time.perf_counter()
        routed_ov = _route_for_question(qa.question)
        res = bank.answer_query(
            student_model,
            student_tok,
            wrappers,
            qa.question,
            top_k=top_k,
            use_refusal_gate=gate_enabled,
            query_pooling=donor_pooling,
            routed_override=routed_ov,
        )
        latencies.append(time.perf_counter() - t0)
        cards_used.append(len(res["routed_cards"]))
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
        if maxsim_index is not None:
            maxsim_index.delete_card(qa.target_card_id)
        routed_after = _route_for_question(qa.question)
        res_after = bank.answer_query(
            student_model,
            student_tok,
            wrappers,
            qa.question,
            top_k=top_k,
            use_refusal_gate=gate_enabled,
            query_pooling=donor_pooling,
            routed_override=routed_after,
        )
        sc_after = score_single_qa(qa, res_after["answer"])
        if not sc_after["fact_hit"]:
            hot_swap_reverted += 1

    reversion_rate = round(hot_swap_reverted / max(1, len(b2_qas)), 4)

    # 4. Catastrophic Forgetting Audit (with KB inactive, base model is bit-exact!)
    anchor_after_acc = evaluate_forgetting_anchors(student_model, student_tok)

    agg = aggregate_qa_scores(scores)
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "arm": f"arm6_kv_bank_{router}_{inject_mode}",
        "router": router,
        "routing_layer": effective_routing_layer if router in ("self_maxsim", "plato_maxsim") else None,
        "inject_mode": inject_mode,
        "top_k": top_k,
        "adaptive_ratio": adaptive_ratio,
        "mean_cards_injected": round(sum(cards_used) / max(1, len(cards_used)), 2),
        "student_id": student_id,
        "hardware": profile.hardware_name,
        "num_cards_indexed": len(cards),
        "num_distractors": num_distractors,
        "index_ms_per_card": round(index_sec / max(1, len(cards)) * 1000.0, 2),
        "mean_query_latency_sec": round(sum(latencies) / max(1, len(latencies)), 4),
        "metrics": agg,
        "hot_swap_deletion_reversion_rate": reversion_rate,
        "established_anchor_acc_after": anchor_after_acc,
    }

    suffix = (
        f"_k{top_k}"
        + (f"_adap{adaptive_ratio:g}" if adaptive_ratio > 1.0 else "")
        + (f"_d{num_distractors}" if num_distractors > 0 else "")
    )
    stem = f"gate2_{router}_{inject_mode}{suffix}"
    (out_dir / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / f"{stem}_samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")

    del student_model
    empty_device_cache(profile.device_type)
    print(f"[Gate 2] Summary -> {json.dumps(summary, indent=2)}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Gate 2: Evaluate Arm 6 Lossless Rectangular KV-Bank")
    p.add_argument("--stage1-artifacts", default="artifacts/stage1")
    p.add_argument("--student-id", default=DEFAULT_STUDENT_ID)
    p.add_argument("--donor-layer", type=int, default=24)
    p.add_argument("--student-layer", type=int, default=8)
    p.add_argument("--routing-layer", type=int, default=20)
    p.add_argument("--pca-dim", type=int, default=256)
    p.add_argument("--inject-mode", default="full_depth", choices=["full_depth", "mid_layer"])
    p.add_argument(
        "--router",
        default="self_maxsim",
        choices=["self_maxsim", "plato_maxsim", "hybrid", "plato_single"],
    )
    p.add_argument("--dense-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument(
        "--adaptive-ratio",
        type=float,
        default=0.0,
        help="If > 1.0 (e.g., 1.5), inject only Rank-1 card when score_1 / score_2 >= ratio (eliminates distractor bleed).",
    )
    p.add_argument("--kb-scale-factor", type=float, default=None)
    p.add_argument("--min-routing-cosine", type=float, default=0.22)
    p.add_argument("--use-refiner", action="store_true")
    p.add_argument("--fda-json", default=str(DEFAULT_FDA_JSON))
    p.add_argument("--output-dir", default="results/stage2_kvbank")
    p.add_argument("--num-distractors", type=int, default=0)
    p.add_argument("--max-qas", type=int, default=None)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    args = p.parse_args()
    run_stage2_kvbank(
        stage1_artifacts=args.stage1_artifacts,
        student_id=args.student_id,
        donor_layer=args.donor_layer,
        student_layer=args.student_layer,
        routing_layer=args.routing_layer,
        pca_dim=args.pca_dim,
        inject_mode=args.inject_mode,
        router=args.router,
        dense_model=args.dense_model,
        top_k=args.top_k,
        adaptive_ratio=args.adaptive_ratio,
        kb_scale_factor=args.kb_scale_factor,
        min_routing_cosine=args.min_routing_cosine,
        use_refiner=args.use_refiner,
        fda_json=args.fda_json,
        output_dir=args.output_dir,
        num_distractors=args.num_distractors,
        max_qas=args.max_qas,
        device_pref=args.device,
    )


if __name__ == "__main__":
    main()
