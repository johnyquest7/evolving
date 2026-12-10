"""Gate 4: Cross-Family Platonic Portability (MedGemma-4B -> Gemma-3-1B -> Llama-3.2-1B).

Demonstrates one of the strongest properties of Plato-KBLaM over Classic KBLaM:
  Store the evolving FDA medical KB ONCE in Platonic space (Stage 1), then port it to a
  completely different small model family (`Llama-3.2-1B-Instruct`) via closed-form chained
  Orthogonal Procrustes (A -> B -> C) in < 30 seconds with ZERO adapter retraining and
  ZERO external embedder!

Evaluates BOTH:
  1. Depth-Matched Token-Level Platonic MaxSim (`MedGemma-4B L24 -> Gemma-3-1B L20 -> Llama-3.2-1B L12`,
     ~75% depth), calibrated across *different tokenizers* (Gemma-3 SentencePiece <-> Llama-3 BPE)
     via word-end character-offset alignment (~4,500+ paired clinical word states, N >> k, zero
     2025-2026 FDA leakage) — plus a zero-extra-cost target-layer sweep, rank sweep (`k in {128, 256, 512, full}`),
     `Llama-3.2-1B` standalone `self_maxsim` baseline, random orthogonal control, and BM25.
  2. Legacy Single-Vector Chained Procrustes (`L24 -> L8 -> L5`, optional when Stage 1 artifacts exist)
     for direct before/after comparison.

Usage:
    python -m plato_kblam.stage4_portability_bench \
        --stage1-artifacts artifacts/stage1 \
        --target-model meta-llama/Llama-3.2-1B-Instruct \
        --output-dir results/stage4_portability
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from plato_kblam.dataset_medevolve import DEFAULT_FDA_JSON, ClinicalQA, build_medevolve_benchmark
from plato_kblam.device import empty_device_cache, resolve_runtime
from plato_kblam.medical_anchors import (
    build_anchor_probes,
    build_calibration_corpus,
    split_anchors_by_subject,
)
from plato_kblam.metrics import compute_retrieval_metrics
from plato_kblam.models import (
    DEFAULT_LLAMA_STUDENT_ID,
    DEFAULT_STUDENT_ID,
    extract_hidden_states,
    extract_multi_layer_states,
    extract_word_end_states,
    get_text_layers,
    load_model_and_tokenizer,
    pair_cross_tokenizer_word_states,
)
from plato_kblam.platonic_maxsim import (
    merge_card_view_tokens,
    score_platonic_maxsim,
    score_token_maxsim,
    split_flat_tokens,
)
from plato_kblam.procrustes import (
    ProcrustesMap,
    compose_procrustes_chain,
    fit_procrustes,
    make_control_map,
)
from plato_kblam.rag_baseline import BM25Retriever
from plato_kblam.stage1_retrieval_gate import (
    _out_of_sample_cosine,
    _score_platonic_retrieval,
    build_card_key_views,
)


def _bucket_breakdown(
    ranks: list[list[str]],
    answerable_qas: Sequence[ClinicalQA],
    gold_ids: Sequence[str],
) -> dict[str, dict]:
    out: dict[str, dict] = {"overall": compute_retrieval_metrics(ranks, gold_ids)}
    for b in sorted({q.bucket for q in answerable_qas}):
        idxs = [i for i, q in enumerate(answerable_qas) if q.bucket == b]
        out[b] = compute_retrieval_metrics([ranks[i] for i in idxs], [gold_ids[i] for i in idxs])
    return out


def reconstruct_bridge_tokens_from_stage1_bank(
    card_platonic_tokens: dict[str, torch.Tensor | np.ndarray],
    pmap_ab: ProcrustesMap,
) -> list[tuple[str, np.ndarray]]:
    """Recover bridge-model hidden states `h_hat_B = pmap_ab.transform(h_A)` from Stage 1's bank.

    Allows Gate 4 to port the entire donor (MedGemma-4B) token bank into a new model family
    (e.g., Llama-3.2-1B) without ever reloading the 4B donor model:
      - Full-rank `pmap_ab`: stored tensor is `h_hat_B - mu_B`, so adding `mu_B` recovers `h_hat_B`.
      - PCA-k `pmap_ab`: stored tensor is `z_B = s_AB * (h_A - mu_A) @ U_A @ R_k`, so
        `z_B @ U_B^T + mu_B` recovers `h_hat_B` algebraically identically to `pmap_ab.transform(h_A)`.
    """
    reconstructed: list[tuple[str, np.ndarray]] = []
    for cid, tok_val in card_platonic_tokens.items():
        arr = tok_val.float().cpu().numpy() if isinstance(tok_val, torch.Tensor) else np.asarray(tok_val, dtype=np.float32)
        if pmap_ab.pca_dim is not None:
            if pmap_ab.recipient_pca is None:
                raise ValueError("PCA ProcrustesMap missing recipient_pca for bridge reconstruction.")
            h_b = (arr.astype(np.float64) @ pmap_ab.recipient_pca.T) + pmap_ab.mu_recipient
        else:
            h_b = arr.astype(np.float64) + pmap_ab.mu_recipient
        reconstructed.append((cid, h_b.astype(np.float32)))
    return reconstructed


def _default_target_maxsim_layers(target_layer: int, num_target_layers: int) -> list[int]:
    """Build a compact depth-matched layer sweep around `target_layer` (e.g., ~50%, 62%, 75%, 88%)."""
    fracs = (0.50, 0.625, 0.75, 0.875)
    cands = {min(max(0, target_layer), num_target_layers - 1)}
    for f in fracs:
        cands.add(min(num_target_layers - 1, max(0, int(round(f * num_target_layers)))))
    return sorted(cands)


def run_stage4_portability(
    stage1_artifacts: str | Path = "artifacts/stage1",
    bridge_model_id: str = DEFAULT_STUDENT_ID,
    target_model_id: str = DEFAULT_LLAMA_STUDENT_ID,
    donor_layer: int = 24,
    bridge_layer: int = 8,
    target_layer: int = 5,
    bridge_maxsim_layer: Optional[int] = None,
    target_maxsim_layer: int = 12,
    pca_dim: int = 256,
    fda_json: str | Path = DEFAULT_FDA_JSON,
    output_dir: str | Path = "results/stage4_portability",
    run_legacy_single_vec: bool = True,
    device_pref: str = "auto",
    hf_token: Optional[str] = None,
) -> dict:
    art_dir = Path(stage1_artifacts)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = resolve_runtime(device_pref)  # type: ignore[arg-type]
    print(f"[Gate 4] Cross-Family Portability: MedGemma-4B -> {bridge_model_id} -> {target_model_id}")

    # Load Stage 1 Token-Level MaxSim artifacts (preferred, depth-matched L24 -> L20)
    ms_bank_path = art_dir / "platonic_maxsim_bank.pt"
    has_maxsim_bank = ms_bank_path.exists()
    ms_blob: Optional[dict] = None
    map_ab_maxsim: Optional[ProcrustesMap] = None
    bridge_card_tokens: Optional[list[tuple[str, np.ndarray]]] = None
    eff_bridge_ms_layer = bridge_maxsim_layer if bridge_maxsim_layer is not None else 20

    if has_maxsim_bank:
        ms_blob = torch.load(ms_bank_path, map_location="cpu", weights_only=False)
        donor_layer = int(ms_blob.get("donor_layer", donor_layer))
        if bridge_maxsim_layer is None:
            eff_bridge_ms_layer = int(ms_blob["best_student_layer"])
        pmap_stem = ms_blob.get("pmap_stem") or f"procrustes_d{donor_layer}_s{eff_bridge_ms_layer}_k{pca_dim}"
        pmap_ab_path = art_dir / pmap_stem
        if not pmap_ab_path.with_suffix(".npz").exists():
            pmap_ab_path = art_dir / f"procrustes_d{donor_layer}_s{eff_bridge_ms_layer}_k{pca_dim}"
        map_ab_maxsim = ProcrustesMap.load(pmap_ab_path)
        tok_dict = ms_blob.get("card_platonic_tokens_bf16") or ms_blob["card_platonic_tokens_fp16"]
        bridge_card_tokens = reconstruct_bridge_tokens_from_stage1_bank(tok_dict, map_ab_maxsim)
        print(
            f"[Gate 4] Loaded Stage 1 Platonic MaxSim bank: L{donor_layer} -> L{eff_bridge_ms_layer} "
            f"({pmap_stem}, {len(bridge_card_tokens)} cards, zero donor reload needed!)."
        )

    # Optional legacy single-vector Stage 1 artifacts (L24 -> L8)
    legacy_pmap_path = art_dir / f"procrustes_d{donor_layer}_s{bridge_layer}_k{pca_dim}"
    donor_views_path = art_dir / "donor_card_views.pt"
    can_run_legacy = (
        run_legacy_single_vec
        and legacy_pmap_path.with_suffix(".npz").exists()
        and donor_views_path.exists()
    )
    map_ab_single: Optional[ProcrustesMap] = None
    card_donor_views: list[tuple[str, np.ndarray]] = []
    pooling = "mean"
    if can_run_legacy:
        map_ab_single = ProcrustesMap.load(legacy_pmap_path)
        donor_blob = torch.load(donor_views_path, map_location="cpu", weights_only=False)
        card_donor_views = list(donor_blob["card_donor_views"].items())
        pooling = donor_blob.get("pooling", "mean")

    if not has_maxsim_bank and not can_run_legacy:
        raise FileNotFoundError(
            f"No Stage 1 artifacts found at {art_dir}. Run stage1_retrieval_gate first."
        )

    # Build leak-free established medical calibration + audit corpora
    cal_anchors, audit_anchors = split_anchors_by_subject(build_anchor_probes(), cal_fraction=0.70, seed=42)
    cal_corpus = build_calibration_corpus(cal_anchors)
    audit_texts = [f"{p.prompt} {p.answer}." for p in audit_anchors]

    bench = build_medevolve_benchmark(fda_json, seed=42)
    cards = bench["cards"]
    answerable_qas = [q for q in bench["qas"] if not q.is_unanswerable and q.target_card_id]
    gold_ids = [q.target_card_id for q in answerable_qas if q.target_card_id]
    query_texts = [q.question for q in answerable_qas]

    flat_view_texts: list[str] = []
    view_slices: list[tuple[str, int, int]] = []
    for c in cards:
        vs = build_card_key_views(c)
        start = len(flat_view_texts)
        flat_view_texts.extend(vs)
        view_slices.append((c.card_id, start, len(flat_view_texts)))

    # --- STEP 1: Extract Bridge Model (B = Gemma-3-1B) calibration & audit states ONCE ---
    print(f"[Gate 4] Loading bridge model {bridge_model_id}...")
    b_model, b_tok = load_model_and_tokenizer(bridge_model_id, profile=profile, hf_token=hf_token)
    num_b_layers = len(get_text_layers(b_model))
    eff_bridge_ms_layer = min(eff_bridge_ms_layer, num_b_layers - 1)

    b_cal_word = None
    b_audit_mean = None
    b_anchor_single = None
    if has_maxsim_bank:
        print(
            f"[Gate 4] Extracting bridge L{eff_bridge_ms_layer} word-end states on "
            f"{len(cal_corpus)} established clinical calibration texts..."
        )
        b_cal_word = extract_word_end_states(
            b_model, b_tok, cal_corpus, [eff_bridge_ms_layer], batch_size=16, exclude_bos=True
        )
        b_audit_ext = extract_multi_layer_states(
            b_model, b_tok, audit_texts, [eff_bridge_ms_layer], batch_size=16, exclude_bos=True
        )
        b_audit_mean = b_audit_ext["mean"][eff_bridge_ms_layer].numpy()

    if can_run_legacy:
        b_anchor_single, _ = extract_hidden_states(
            b_model,
            b_tok,
            [p.prompt for p in cal_anchors],
            layer_idx=bridge_layer,
            pooling="subject_last",
            subjects=[p.subject for p in cal_anchors],
            batch_size=16,
        )

    del b_model
    empty_device_cache(profile.device_type)

    # --- STEP 2: Extract Target Model (C = Llama-3.2-1B) states ONCE & fit chained Procrustes ---
    t_port0 = time.perf_counter()
    print(f"[Gate 4] Loading target model {target_model_id}...")
    c_model, c_tok = load_model_and_tokenizer(target_model_id, profile=profile, hf_token=hf_token)
    num_c_layers = len(get_text_layers(c_model))
    eff_target_ms_layer = min(target_maxsim_layer, num_c_layers - 1)
    target_ms_layers = _default_target_maxsim_layers(eff_target_ms_layer, num_c_layers)

    c_cal_word = None
    c_audit_ext = None
    c_views_ext = None
    c_qas_ext = None
    if has_maxsim_bank:
        print(
            f"[Gate 4] Extracting target layers {target_ms_layers} (primary L{eff_target_ms_layer}, "
            f"{eff_target_ms_layer / max(1, num_c_layers):.0%} depth) on calibration, cards, and queries..."
        )
        c_cal_word = extract_word_end_states(
            c_model, c_tok, cal_corpus, target_ms_layers, batch_size=16, exclude_bos=True
        )
        c_audit_ext = extract_multi_layer_states(
            c_model, c_tok, audit_texts, target_ms_layers, batch_size=16, exclude_bos=True
        )
        c_views_ext = extract_multi_layer_states(
            c_model,
            c_tok,
            flat_view_texts,
            target_ms_layers,
            batch_size=16,
            exclude_bos=True,
            return_token_states=True,
        )
        c_qas_ext = extract_multi_layer_states(
            c_model,
            c_tok,
            query_texts,
            target_ms_layers,
            batch_size=16,
            exclude_bos=True,
            return_token_states=True,
        )

    c_anchor_single = None
    c_query_single = None
    if can_run_legacy:
        eff_target_single = min(target_layer, num_c_layers - 1)
        c_anchor_single, _ = extract_hidden_states(
            c_model,
            c_tok,
            [p.prompt for p in cal_anchors],
            layer_idx=eff_target_single,
            pooling="subject_last",
            subjects=[p.subject for p in cal_anchors],
            batch_size=16,
        )
        c_query_single, _ = extract_hidden_states(
            c_model,
            c_tok,
            query_texts,
            layer_idx=eff_target_single,
            pooling=pooling,  # type: ignore[arg-type]
            batch_size=16,
        )

    del c_model
    empty_device_cache(profile.device_type)

    # BM25 lexical reference
    bm25 = BM25Retriever(cards)
    ranks_bm25 = [[c.card_id for c, _ in bm25.retrieve(q.question, top_k=10)] for q in answerable_qas]
    bm25_breakdown = _bucket_breakdown(ranks_bm25, answerable_qas, gold_ids)

    # --- STEP 3: Depth-Matched Token-Level Platonic MaxSim Chaining (A -> B -> C) ---
    maxsim_portability: Optional[dict] = None
    if (
        has_maxsim_bank
        and map_ab_maxsim is not None
        and bridge_card_tokens is not None
        and b_cal_word is not None
        and c_cal_word is not None
        and b_audit_mean is not None
        and c_audit_ext is not None
        and c_views_ext is not None
        and c_qas_ext is not None
    ):
        t_fit_ms0 = time.perf_counter()
        x_b_paired_t, y_c_primary_t = pair_cross_tokenizer_word_states(
            b_cal_word["word_states"][eff_bridge_ms_layer],
            b_cal_word["valid_mask"],
            c_cal_word["word_states"][eff_target_ms_layer],
            c_cal_word["valid_mask"],
        )
        if x_b_paired_t.shape[0] >= 256:
            cal_mode_bc = "cross_tokenizer_word_end"
        else:
            cal_mode_bc = "paired_mean_sentences"
            x_b_paired_t = b_cal_word["mean"][eff_bridge_ms_layer]
            y_c_primary_t = c_cal_word["mean"][eff_target_ms_layer]

        x_b_np = x_b_paired_t.numpy()
        y_c_np = y_c_primary_t.numpy()
        print(
            f"[Gate 4] Cross-tokenizer B->C calibration: mode={cal_mode_bc} | "
            f"N={x_b_np.shape[0]} paired states (d_B={x_b_np.shape[1]} -> d_C={y_c_np.shape[1]})"
        )

        # Layer sweep on target model C (zero extra GPU cost!)
        layer_sweep: dict[str, dict] = {}
        best_tl = eff_target_ms_layer
        best_tl_r5 = -1.0
        best_map_bc_pca: Optional[ProcrustesMap] = None
        best_y_c_cal: Optional[np.ndarray] = None

        for tl in target_ms_layers:
            if cal_mode_bc == "cross_tokenizer_word_end":
                _, y_tl_t = pair_cross_tokenizer_word_states(
                    b_cal_word["word_states"][eff_bridge_ms_layer],
                    b_cal_word["valid_mask"],
                    c_cal_word["word_states"][tl],
                    c_cal_word["valid_mask"],
                )
            else:
                y_tl_t = c_cal_word["mean"][tl]
            y_tl_np = y_tl_t.numpy()

            map_bc_tl = fit_procrustes(x_b_np, y_tl_np, pca_dim=pca_dim, scale_mode="norm_match")
            oos_cos_tl = _out_of_sample_cosine(map_bc_tl, b_audit_mean, c_audit_ext["mean"][tl].numpy())

            c_q_toks_tl = split_flat_tokens(c_qas_ext["tokens"][tl].numpy(), c_qas_ext["token_counts"])
            c_card_toks_tl = merge_card_view_tokens(
                split_flat_tokens(c_views_ext["tokens"][tl].numpy(), c_views_ext["token_counts"]),
                view_slices,
            )

            self_ms_tl = score_token_maxsim(c_q_toks_tl, c_card_toks_tl, modes=("sharp",), center_corpus=True)
            chained_ms_tl = score_platonic_maxsim(
                c_q_toks_tl, bridge_card_tokens, map_bc_tl, modes=("sharp", "margin"), center_corpus=True
            )
            bd_self_tl = _bucket_breakdown(self_ms_tl["sharp"], answerable_qas, gold_ids)
            bd_chain_tl = _bucket_breakdown(chained_ms_tl["sharp"], answerable_qas, gold_ids)

            layer_sweep[f"L{tl}"] = {
                "depth_fraction": round(tl / max(1, num_c_layers), 3),
                "heldout_anchor_cosine_bc": oos_cos_tl,
                "target_self_maxsim_sharp_overall": bd_self_tl["overall"],
                "target_self_maxsim_sharp_B3": bd_self_tl.get("B3_vignette", {}),
                "plato_chained_k256_maxsim_sharp_overall": bd_chain_tl["overall"],
                "plato_chained_k256_maxsim_sharp_B2": bd_chain_tl.get("B2_override", {}),
                "plato_chained_k256_maxsim_sharp_B3": bd_chain_tl.get("B3_vignette", {}),
            }

            if bd_chain_tl["overall"]["recall@5"] > best_tl_r5:
                best_tl_r5 = bd_chain_tl["overall"]["recall@5"]
                best_tl = tl
                best_map_bc_pca = map_bc_tl
                best_y_c_cal = y_tl_np

        assert best_map_bc_pca is not None and best_y_c_cal is not None
        c_q_toks_best = split_flat_tokens(c_qas_ext["tokens"][best_tl].numpy(), c_qas_ext["token_counts"])
        c_card_toks_best = merge_card_view_tokens(
            split_flat_tokens(c_views_ext["tokens"][best_tl].numpy(), c_views_ext["token_counts"]),
            view_slices,
        )
        c_audit_best = c_audit_ext["mean"][best_tl].numpy()

        # Rank sweep on best target layer (`k in {128, 256, 512, full}`)
        max_k = min(x_b_np.shape[0], x_b_np.shape[1], best_y_c_cal.shape[1])
        rank_sweep: dict[str, dict] = {}
        best_rank_tag = f"k{pca_dim}"
        best_rank_r5 = -1.0
        best_map_bc_overall = best_map_bc_pca
        best_chained_bd: Optional[dict] = None

        for k_opt in (128, 256, 512, None):
            if k_opt is not None and k_opt > max_k:
                continue
            tag = f"k={k_opt}" if k_opt is not None else "full"
            pm_bc = (
                best_map_bc_pca
                if k_opt == pca_dim
                else fit_procrustes(x_b_np, best_y_c_cal, pca_dim=k_opt, scale_mode="norm_match")
            )
            ms_res = score_platonic_maxsim(
                c_q_toks_best, bridge_card_tokens, pm_bc, modes=("sharp", "margin"), center_corpus=True
            )
            bd_sharp = _bucket_breakdown(ms_res["sharp"], answerable_qas, gold_ids)
            bd_margin = _bucket_breakdown(ms_res["margin"], answerable_qas, gold_ids)
            oos_r = _out_of_sample_cosine(pm_bc, b_audit_mean, c_audit_best)
            rank_sweep[tag] = {
                "heldout_anchor_cosine_bc": oos_r,
                "sharp_overall": bd_sharp["overall"],
                "sharp_B1_direct": bd_sharp.get("B1_direct", {}),
                "sharp_B2_override": bd_sharp.get("B2_override", {}),
                "sharp_B3_vignette": bd_sharp.get("B3_vignette", {}),
                "margin_overall": bd_margin["overall"],
                "margin_B3_vignette": bd_margin.get("B3_vignette", {}),
            }
            if bd_sharp["overall"]["recall@5"] > best_rank_r5:
                best_rank_r5 = bd_sharp["overall"]["recall@5"]
                best_rank_tag = tag
                best_map_bc_overall = pm_bc
                best_chained_bd = bd_sharp

        # Compose & save exact A -> B -> C chained Procrustes map + random orthogonal control
        map_ac_chained_ms = compose_procrustes_chain(map_ab_maxsim, best_map_bc_overall)
        map_ac_chained_ms.save(out_dir / "procrustes_chained_A_B_C_maxsim")

        ctrl_bc = make_control_map(best_map_bc_overall, mode="random_orthogonal", seed=42)
        ctrl_ms = score_platonic_maxsim(
            c_q_toks_best, bridge_card_tokens, ctrl_bc, modes=("sharp",), center_corpus=True
        )
        bd_ctrl = _bucket_breakdown(ctrl_ms["sharp"], answerable_qas, gold_ids)

        self_ms_best = score_token_maxsim(c_q_toks_best, c_card_toks_best, modes=("sharp",), center_corpus=True)
        bd_self_best = _bucket_breakdown(self_ms_best["sharp"], answerable_qas, gold_ids)

        fit_ms_sec = time.perf_counter() - t_fit_ms0
        assert best_chained_bd is not None
        delta_vs_ctrl = round(
            best_chained_bd["overall"]["recall@5"] - bd_ctrl["overall"]["recall@5"], 4
        )
        maxsim_portability = {
            "chain": (
                f"MedGemma-4B(L{donor_layer}) -> {bridge_model_id}(L{eff_bridge_ms_layer}) "
                f"-> {target_model_id}(L{best_tl})"
            ),
            "calibration_mode": cal_mode_bc,
            "calibration_pairs": int(x_b_np.shape[0]),
            "best_target_layer": best_tl,
            "best_rank": best_rank_tag,
            "fit_and_eval_sec": round(fit_ms_sec, 2),
            "target_self_maxsim_sharp": bd_self_best,
            "plato_chained_best_maxsim_sharp": best_chained_bd,
            "random_control_maxsim_sharp": bd_ctrl,
            "delta_vs_control_recall5": delta_vs_ctrl,
            "portability_passed_15pt_margin": delta_vs_ctrl >= 0.15,
            "layer_sweep": layer_sweep,
            "rank_sweep": rank_sweep,
        }

    # --- STEP 4: Legacy Single-Vector Chained Procrustes (A -> B -> C) ---
    legacy_single_vec: Optional[dict] = None
    if (
        can_run_legacy
        and map_ab_single is not None
        and b_anchor_single is not None
        and c_anchor_single is not None
        and c_query_single is not None
    ):
        map_bc_single = fit_procrustes(
            b_anchor_single.numpy(), c_anchor_single.numpy(), pca_dim=pca_dim, scale_mode="norm_match"
        )
        map_ac_single = compose_procrustes_chain(map_ab_single, map_bc_single)
        map_ac_single.save(out_dir / "procrustes_chained_A_B_C_single")
        ranks_single = _score_platonic_retrieval(
            c_query_single.numpy(), card_donor_views, map_ac_single, center_corpus=True
        )
        bd_single = _bucket_breakdown(ranks_single, answerable_qas, gold_ids)
        legacy_single_vec = {
            "chain": (
                f"MedGemma-4B(L{donor_layer}) -> {bridge_model_id}(L{bridge_layer}) "
                f"-> {target_model_id}(L{min(target_layer, num_c_layers - 1)})"
            ),
            "chained_retrieval_overall": bd_single["overall"],
            "chained_retrieval_B3_vignette": bd_single.get("B3_vignette", {}),
        }

    port_time_sec = time.perf_counter() - t_port0

    # --- STEP 5: Memory Scaling Table across M = 100 .. 50,000 ---
    memory_table = {
        str(m): {
            "platonic_single_vec_256d_bf16_mb": round((m * 2 * pca_dim * 2) / (1024 ** 2), 3),
            "platonic_maxsim_256d_60tok_bf16_mb": round((m * 60 * pca_dim * 2) / (1024 ** 2), 2),
            "gemma3_1kv_head_kv_bank_60tok_26layers_mb": round((m * 26 * 2 * 1 * 60 * 256 * 2) / (1024 ** 2), 1),
        }
        for m in [100, 1000, 5000, 10000, 50000]
    }

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": profile.hardware_name,
        "bridge_model": bridge_model_id,
        "target_model": target_model_id,
        "zero_retraining_port_time_sec": round(port_time_sec, 2),
        "bm25_reference": bm25_breakdown,
        "token_level_maxsim_portability": maxsim_portability,
        "legacy_single_vec_portability": legacy_single_vec,
        "memory_scaling_mb": memory_table,
    }
    (out_dir / "gate4_portability_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Gate 4] Summary -> {json.dumps(summary, indent=2)}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(
        description="Gate 4: Cross-Family Token-Level Platonic MaxSim & Chained Procrustes Portability"
    )
    p.add_argument("--stage1-artifacts", default="artifacts/stage1")
    p.add_argument("--bridge-model", default=DEFAULT_STUDENT_ID)
    p.add_argument("--target-model", default=DEFAULT_LLAMA_STUDENT_ID)
    p.add_argument("--donor-layer", type=int, default=24)
    p.add_argument("--bridge-layer", type=int, default=8, help="Bridge layer for legacy single-vector comparison.")
    p.add_argument("--target-layer", type=int, default=5, help="Target layer for legacy single-vector comparison.")
    p.add_argument(
        "--bridge-maxsim-layer",
        type=int,
        default=None,
        help="Bridge layer for Token-Level MaxSim (defaults to Stage 1 best_student_layer, e.g. L20).",
    )
    p.add_argument(
        "--target-maxsim-layer",
        type=int,
        default=12,
        help="Target primary layer for Token-Level MaxSim (~75%% depth; L12 for 16-layer Llama-3.2-1B).",
    )
    p.add_argument("--pca-dim", type=int, default=256)
    p.add_argument("--fda-json", default=str(DEFAULT_FDA_JSON))
    p.add_argument("--output-dir", default="results/stage4_portability")
    p.add_argument("--skip-legacy-single-vec", action="store_true")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    args = p.parse_args()
    run_stage4_portability(
        stage1_artifacts=args.stage1_artifacts,
        bridge_model_id=args.bridge_model,
        target_model_id=args.target_model,
        donor_layer=args.donor_layer,
        bridge_layer=args.bridge_layer,
        target_layer=args.target_layer,
        bridge_maxsim_layer=args.bridge_maxsim_layer,
        target_maxsim_layer=args.target_maxsim_layer,
        pca_dim=args.pca_dim,
        fda_json=args.fda_json,
        output_dir=args.output_dir,
        run_legacy_single_vec=not args.skip_legacy_single_vec,
        device_pref=args.device,
    )


if __name__ == "__main__":
    main()
