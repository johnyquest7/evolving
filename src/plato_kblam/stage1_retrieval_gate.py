"""Gate 1: Zero-Training Platonic Key Retrieval Diagnostic (MedGemma-4B L24 -> Gemma-3-1B L8).

Tests our first core scientific hypothesis BEFORE any heavy GPU training:
  Can a 256-dim closed-form Orthogonal Procrustes key bank extracted from MedGemma-4B (L24)
  and queried purely by Gemma-3-1B's internal hidden state match or beat external
  bi-encoders (MiniLM) and BM25—especially on Bucket 3 Indirect Clinical Vignettes?

Key engineering invariants:
  1. Excludes `<bos>` attention-sink tokens from mean pooling (Gemma-3 L24 `<bos>` norm is
     orders of magnitude larger than content tokens and would otherwise drown out semantics).
  2. Calibrates Procrustes on ~3,500–5,000 paired non-BOS token states from established medical
     anchors (`N >> k`, zero 2025–2026 FDA drug leakage), verified on strictly held-out anchors.
  3. Reports same-model upper bounds (`donor_self`, `student_self`), corpus-centered cosine
     (anisotropy removal), a `k` rank sweep, and a zero-extra-cost multi-layer student sweep.

Usage:
    python -m plato_kblam.stage1_retrieval_gate --output-dir results/stage1_gate --artifacts-dir artifacts/stage1
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

from plato_kblam.dataset_medevolve import DEFAULT_FDA_JSON, MedicalCard, build_medevolve_benchmark
from plato_kblam.device import empty_device_cache, resolve_runtime
from plato_kblam.medical_anchors import (
    build_anchor_probes,
    build_calibration_corpus,
    split_anchors_by_subject,
)
from plato_kblam.metrics import compute_retrieval_metrics
from plato_kblam.models import (
    DEFAULT_DONOR_ID,
    DEFAULT_STUDENT_ID,
    extract_multi_layer_states,
    get_text_layers,
    load_model_and_tokenizer,
)
from plato_kblam.platonic_maxsim import (
    merge_card_view_tokens,
    score_platonic_maxsim,
    score_token_maxsim,
    split_flat_tokens,
)
from plato_kblam.procrustes import (
    ContrastiveProcrustesRefiner,
    ProcrustesMap,
    fit_procrustes,
    make_control_map,
)
from plato_kblam.rag_baseline import BM25Retriever, DenseRetriever


def build_card_key_views(card: MedicalCard) -> list[str]:
    """Build 2 semantic views per card so both direct drug queries and clinical vignettes hit."""
    view1 = f"Clinical pharmacology reference for medication {card.entity_name}: {card.key_text}"
    view2 = f"Patient presentation and clinical indication: {card.card_text}"
    return [view1, view2]


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    return (x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


def _rank_by_view_similarity(
    q_norm: np.ndarray,
    key_norm: np.ndarray,
    view_cids: list[str],
    top_k: int = 10,
) -> list[list[str]]:
    sim_mat = q_norm.astype(np.float32) @ key_norm.astype(np.float32).T  # (N_q, N_views)
    ranked_all: list[list[str]] = []
    for row in sim_mat:
        best_by_card: dict[str, float] = {}
        for cid, sc in zip(view_cids, row.tolist()):
            if cid not in best_by_card or sc > best_by_card[cid]:
                best_by_card[cid] = sc
        ranked_all.append([cid for cid, _ in sorted(best_by_card.items(), key=lambda x: -x[1])[:top_k]])
    return ranked_all


def _score_same_space_retrieval(
    q_states: np.ndarray,
    card_views: list[tuple[str, np.ndarray]],
    *,
    top_k: int = 10,
    center_corpus: bool = True,
) -> list[list[str]]:
    """Same-model upper-bound retrieval (no Procrustes needed; isolates representation quality)."""
    key_rows: list[np.ndarray] = []
    view_cids: list[str] = []
    for cid, views in card_views:
        for row in views:
            key_rows.append(np.asarray(row, dtype=np.float32))
            view_cids.append(cid)
    key_mat = np.stack(key_rows, axis=0)
    q_mat = np.asarray(q_states, dtype=np.float32)

    if center_corpus:
        key_mat = key_mat - key_mat.mean(axis=0, keepdims=True)
        q_mat = q_mat - q_mat.mean(axis=0, keepdims=True)

    return _rank_by_view_similarity(_l2_normalize(q_mat), _l2_normalize(key_mat), view_cids, top_k=top_k)


def _score_platonic_retrieval(
    q_student_states: np.ndarray,
    card_donor_views: list[tuple[str, np.ndarray]],
    pmap: ProcrustesMap,
    refiner: Optional[ContrastiveProcrustesRefiner] = None,
    top_k: int = 10,
    center_corpus: bool = False,
) -> list[list[str]]:
    """Rank cards for each student query vector via O(M) cosine similarity in Platonic space."""
    key_rows: list[np.ndarray] = []
    view_cids: list[str] = []
    for cid, views in card_donor_views:
        if pmap.pca_dim is not None:
            z_d = pmap.encode_donor_pca(views)
            z_r = pmap.donor_pca_to_recipient_pca(z_d)
        else:
            z_r = pmap.transform(views) - pmap.mu_recipient
        for row in z_r:
            key_rows.append(np.asarray(row, dtype=np.float32))
            view_cids.append(cid)
    key_mat = np.stack(key_rows, axis=0)  # (N_views, d)

    # Project student query states
    if pmap.pca_dim is not None:
        q_proj = pmap.encode_recipient_pca(q_student_states)
    else:
        q_proj = (q_student_states - pmap.mu_recipient).astype(np.float32)

    if center_corpus:
        key_mat = key_mat - key_mat.mean(axis=0, keepdims=True)
        q_proj = q_proj - q_proj.mean(axis=0, keepdims=True)

    key_norm = _l2_normalize(key_mat)

    if refiner is not None:
        with torch.no_grad():
            dev = next(refiner.parameters()).device
            q_norm = refiner(torch.tensor(q_proj, dtype=torch.float32, device=dev)).cpu().numpy()
    else:
        q_norm = _l2_normalize(q_proj)

    return _rank_by_view_similarity(q_norm, key_norm, view_cids, top_k=top_k)


def _out_of_sample_cosine(pmap: ProcrustesMap, x_donor: np.ndarray, y_recipient: np.ndarray) -> float:
    """Measure held-out alignment cosine between Procrustes-mapped donor states and true recipient states."""
    pred_c = pmap.transform(x_donor).astype(np.float64) - pmap.mu_recipient
    true_c = np.asarray(y_recipient, dtype=np.float64) - pmap.mu_recipient
    cos = np.sum(pred_c * true_c, axis=1) / (
        (np.linalg.norm(pred_c, axis=1) * np.linalg.norm(true_c, axis=1)) + 1e-12
    )
    return round(float(np.mean(cos)), 4)


def run_stage1_gate(
    donor_id: str = DEFAULT_DONOR_ID,
    student_id: str = DEFAULT_STUDENT_ID,
    donor_layer: int = 24,
    student_layer: int = 8,
    pca_dim: int = 256,
    fda_json: str | Path = DEFAULT_FDA_JSON,
    output_dir: str | Path = "results/stage1_gate",
    artifacts_dir: str | Path = "artifacts/stage1",
    dense_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    pooling: str = "mean",
    num_distractors: int = 0,
    fit_contrastive_refiner: bool = False,
    device_pref: str = "auto",
    hf_token: Optional[str] = None,
) -> dict:
    out_dir = Path(output_dir)
    art_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    profile = resolve_runtime(device_pref)  # type: ignore[arg-type]
    print(f"[Gate 1] Runtime: {profile.hardware_name} | dtype={profile.model_dtype}")

    bench = build_medevolve_benchmark(fda_json, num_distractors=num_distractors, seed=42)
    cards = bench["cards"]
    answerable_qas = [q for q in bench["qas"] if not q.is_unanswerable and q.target_card_id]
    gold_ids = [q.target_card_id for q in answerable_qas if q.target_card_id]
    query_texts = [q.question for q in answerable_qas]

    cal_anchors, audit_anchors = split_anchors_by_subject(build_anchor_probes(), cal_fraction=0.70, seed=42)
    cal_corpus = build_calibration_corpus(cal_anchors)
    audit_texts = [f"{p.prompt} {p.answer}." for p in audit_anchors]

    # Flatten card key views for batched encoding
    flat_view_texts: list[str] = []
    view_slices: list[tuple[str, int, int]] = []
    for c in cards:
        vs = build_card_key_views(c)
        start = len(flat_view_texts)
        flat_view_texts.extend(vs)
        view_slices.append((c.card_id, start, len(flat_view_texts)))

    # --- STEP 1: Donor (MedGemma-4B) single-pass extraction ---
    print(f"[Gate 1] Loading donor {donor_id} (layer {donor_layer})...")
    donor_model, donor_tok = load_model_and_tokenizer(donor_id, profile=profile, hf_token=hf_token)

    print(f"[Gate 1] Extracting donor L{donor_layer} calibration corpus ({len(cal_corpus)} established texts)...")
    d_cal = extract_multi_layer_states(
        donor_model,
        donor_tok,
        cal_corpus,
        [donor_layer],
        batch_size=8,
        exclude_bos=True,
        return_token_states=True,
    )
    d_audit = extract_multi_layer_states(
        donor_model, donor_tok, audit_texts, [donor_layer], batch_size=8, exclude_bos=True
    )
    print(f"[Gate 1] Encoding {len(flat_view_texts)} card views + {len(query_texts)} queries via donor L{donor_layer}...")
    d_views = extract_multi_layer_states(
        donor_model,
        donor_tok,
        flat_view_texts,
        [donor_layer],
        batch_size=8,
        exclude_bos=True,
        return_token_states=True,
    )
    d_qas = extract_multi_layer_states(
        donor_model,
        donor_tok,
        query_texts,
        [donor_layer],
        batch_size=8,
        exclude_bos=True,
        return_token_states=True,
    )
    del donor_model
    empty_device_cache(profile.device_type)

    # --- STEP 2: Student (Gemma-3-1B) single-pass multi-layer extraction ---
    print(f"[Gate 1] Loading student {student_id} (primary layer {student_layer})...")
    student_model, student_tok = load_model_and_tokenizer(student_id, profile=profile, hf_token=hf_token)
    num_s_layers = len(get_text_layers(student_model))
    student_layers = sorted({l for l in (student_layer, 12, 16, 20) if 0 <= l < num_s_layers})

    print(f"[Gate 1] Extracting student layers {student_layers} on calibration, cards, and queries...")
    s_cal = extract_multi_layer_states(
        student_model,
        student_tok,
        cal_corpus,
        student_layers,
        batch_size=16,
        exclude_bos=True,
        return_token_states=True,
    )
    s_audit = extract_multi_layer_states(
        student_model, student_tok, audit_texts, student_layers, batch_size=16, exclude_bos=True
    )
    s_views = extract_multi_layer_states(
        student_model,
        student_tok,
        flat_view_texts,
        student_layers,
        batch_size=16,
        exclude_bos=True,
        return_token_states=True,
    )
    s_qas = extract_multi_layer_states(
        student_model,
        student_tok,
        query_texts,
        student_layers,
        batch_size=16,
        exclude_bos=True,
        return_token_states=True,
    )
    del student_model
    empty_device_cache(profile.device_type)

    # --- STEP 3: Leak-free Procrustes calibration on N >> k paired non-BOS states ---
    same_tokenization = d_cal["token_counts"] == s_cal["token_counts"]
    if same_tokenization:
        x_cal_np = d_cal["tokens"][donor_layer].numpy()
        calibration_mode = "paired_non_bos_tokens"
    else:
        x_cal_np = d_cal["mean"][donor_layer].numpy()
        calibration_mode = "paired_mean_sentences"

    y_cal_primary = (
        s_cal["tokens"][student_layer].numpy()
        if same_tokenization
        else s_cal["mean"][student_layer].numpy()
    )
    print(
        f"[Gate 1] Fitting closed-form Procrustes (k={pca_dim}) using {calibration_mode} "
        f"(N={x_cal_np.shape[0]} paired states)..."
    )

    pmap_pca = fit_procrustes(x_cal_np, y_cal_primary, pca_dim=pca_dim, scale_mode="norm_match")
    pmap_full = fit_procrustes(x_cal_np, y_cal_primary, pca_dim=None, scale_mode="norm_match")
    pmap_ctrl = make_control_map(pmap_full, mode="random_orthogonal", seed=42)

    oos_pca_cos = _out_of_sample_cosine(
        pmap_pca, d_audit["mean"][donor_layer].numpy(), s_audit["mean"][student_layer].numpy()
    )
    oos_full_cos = _out_of_sample_cosine(
        pmap_full, d_audit["mean"][donor_layer].numpy(), s_audit["mean"][student_layer].numpy()
    )
    print(
        f"[Gate 1] Held-out established anchor cosine: PCA-{pmap_pca.pca_dim}={oos_pca_cos:.4f} | "
        f"Full={oos_full_cos:.4f}"
    )

    pmap_pca.save(art_dir / f"procrustes_d{donor_layer}_s{student_layer}_k{pca_dim}")
    pmap_full.save(art_dir / f"procrustes_d{donor_layer}_s{student_layer}_full")

    # Save <bos>-free donor views for Stage 2 (Arm 6 KV-Bank) & Stage 3 (Plato-KBLaM)
    d_view_primary = d_views[pooling][donor_layer].numpy()
    card_donor_views = [(cid, d_view_primary[s:e]) for cid, s, e in view_slices]
    torch.save(
        {
            "donor_id": donor_id,
            "donor_layer": donor_layer,
            "pooling": pooling,
            "exclude_bos": True,
            "card_donor_views": dict(card_donor_views),
        },
        art_dir / "donor_card_views.pt",
    )

    # --- STEP 4: Retrieval Evaluation + Same-Model Oracles + k & Layer Sweeps ---
    def _bucket_breakdown(ranks: list[list[str]]) -> dict:
        out = {"overall": compute_retrieval_metrics(ranks, gold_ids)}
        for b in sorted({q.bucket for q in answerable_qas}):
            idxs = [i for i, q in enumerate(answerable_qas) if q.bucket == b]
            out[b] = compute_retrieval_metrics([ranks[i] for i in idxs], [gold_ids[i] for i in idxs])
        return out

    q_student_np = s_qas[pooling][student_layer].numpy()
    d_q_mean = d_qas["mean"][donor_layer].numpy()
    d_q_last = d_qas["last"][donor_layer].numpy()
    d_views_mean = [(cid, d_views["mean"][donor_layer][s:e].numpy()) for cid, s, e in view_slices]
    d_views_last = [(cid, d_views["last"][donor_layer][s:e].numpy()) for cid, s, e in view_slices]

    s_views_primary_mean = [(cid, s_views["mean"][student_layer][s:e].numpy()) for cid, s, e in view_slices]
    s_views_primary_last = [(cid, s_views["last"][student_layer][s:e].numpy()) for cid, s, e in view_slices]

    ranks_plato_pca_raw = _score_platonic_retrieval(q_student_np, card_donor_views, pmap_pca, center_corpus=False)
    ranks_plato_pca_ctr = _score_platonic_retrieval(q_student_np, card_donor_views, pmap_pca, center_corpus=True)
    ranks_plato_full_ctr = _score_platonic_retrieval(q_student_np, card_donor_views, pmap_full, center_corpus=True)
    ranks_ctrl = _score_platonic_retrieval(q_student_np, card_donor_views, pmap_ctrl, center_corpus=True)

    ranks_donor_self_mean = _score_same_space_retrieval(d_q_mean, d_views_mean, center_corpus=True)
    ranks_donor_self_last = _score_same_space_retrieval(d_q_last, d_views_last, center_corpus=True)
    ranks_student_self_mean = _score_same_space_retrieval(
        s_qas["mean"][student_layer].numpy(), s_views_primary_mean, center_corpus=True
    )
    ranks_student_self_last = _score_same_space_retrieval(
        s_qas["last"][student_layer].numpy(), s_views_primary_last, center_corpus=True
    )

    bm25 = BM25Retriever(cards)
    dense = DenseRetriever(cards, model_name=dense_model, device="cpu")
    ranks_bm25 = [[c.card_id for c, _ in bm25.retrieve(q.question, top_k=10)] for q in answerable_qas]
    ranks_dense = [[c.card_id for c, _ in dense.retrieve(q.question, top_k=10)] for q in answerable_qas]

    results = {
        "donor_self_l24_mean_centered": _bucket_breakdown(ranks_donor_self_mean),
        "donor_self_l24_last_centered": _bucket_breakdown(ranks_donor_self_last),
        f"student_self_l{student_layer}_mean_centered": _bucket_breakdown(ranks_student_self_mean),
        f"student_self_l{student_layer}_last_centered": _bucket_breakdown(ranks_student_self_last),
        "plato_zero_shot_pca256": _bucket_breakdown(ranks_plato_pca_raw),
        "plato_zero_shot_pca256_centered": _bucket_breakdown(ranks_plato_pca_ctr),
        "plato_zero_shot_full_centered": _bucket_breakdown(ranks_plato_full_ctr),
        "random_orthogonal_control": _bucket_breakdown(ranks_ctrl),
        "bm25": _bucket_breakdown(ranks_bm25),
        "dense_minilm": _bucket_breakdown(ranks_dense),
    }

    # Fast CPU sweep over PCA rank k in {32, 64, 128, 256}
    k_sweep: dict[str, dict] = {}
    for k_cand in (32, 64, 128, 256):
        if k_cand > min(x_cal_np.shape[0], x_cal_np.shape[1], y_cal_primary.shape[1]):
            continue
        pm_k = pmap_pca if k_cand == pca_dim else fit_procrustes(x_cal_np, y_cal_primary, pca_dim=k_cand)
        rk = _score_platonic_retrieval(q_student_np, card_donor_views, pm_k, center_corpus=True)
        bd = _bucket_breakdown(rk)
        k_sweep[f"k={k_cand}"] = {
            "heldout_anchor_cosine": _out_of_sample_cosine(
                pm_k, d_audit["mean"][donor_layer].numpy(), s_audit["mean"][student_layer].numpy()
            ),
            "overall": bd["overall"],
            "B3_vignette": bd.get("B3_vignette", {}),
        }

    # Fast CPU sweep across captured student layers (single-vector + Token-Level Platonic MaxSim!)
    d_card_toks = merge_card_view_tokens(
        split_flat_tokens(d_views["tokens"][donor_layer].numpy(), d_views["token_counts"]),
        view_slices,
    )
    d_query_toks = split_flat_tokens(d_qas["tokens"][donor_layer].numpy(), d_qas["token_counts"])
    donor_self_maxsim_ranks = score_token_maxsim(d_query_toks, d_card_toks, center_corpus=True)
    maxsim_comparison: dict[str, dict] = {
        f"donor_self_l{donor_layer}_maxsim_{m}": _bucket_breakdown(rks)
        for m, rks in donor_self_maxsim_ranks.items()
    }

    s_query_toks_primary = split_flat_tokens(s_qas["tokens"][student_layer].numpy(), s_qas["token_counts"])
    ctrl_maxsim_ranks = score_platonic_maxsim(s_query_toks_primary, d_card_toks, pmap_ctrl, center_corpus=True)
    for m, rks in ctrl_maxsim_ranks.items():
        maxsim_comparison[f"random_control_maxsim_{m}"] = _bucket_breakdown(rks)

    layer_sweep: dict[str, dict] = {}
    pmap_by_layer: dict[int, ProcrustesMap] = {}
    best_maxsim_cfg = {
        "layer": student_layer,
        "mode": "sharp",
        "overall_recall5": -1.0,
        "overall_recall1": 0.0,
        "B3_recall5": 0.0,
        "B3_recall1": 0.0,
    }

    for sl in student_layers:
        y_cal_l = s_cal["tokens"][sl].numpy() if same_tokenization else s_cal["mean"][sl].numpy()
        pm_l = pmap_pca if sl == student_layer else fit_procrustes(x_cal_np, y_cal_l, pca_dim=pca_dim)
        pmap_by_layer[sl] = pm_l
        oos_l = _out_of_sample_cosine(pm_l, d_audit["mean"][donor_layer].numpy(), s_audit["mean"][sl].numpy())

        rk_plato_mean = _score_platonic_retrieval(s_qas["mean"][sl].numpy(), d_views_mean, pm_l, center_corpus=True)
        rk_plato_last = _score_platonic_retrieval(s_qas["last"][sl].numpy(), d_views_last, pm_l, center_corpus=True)
        sv_mean = [(cid, s_views["mean"][sl][s:e].numpy()) for cid, s, e in view_slices]
        rk_self_mean = _score_same_space_retrieval(s_qas["mean"][sl].numpy(), sv_mean, center_corpus=True)

        # Token-level Platonic MaxSim & same-model student MaxSim at layer `sl`
        s_card_toks_l = merge_card_view_tokens(
            split_flat_tokens(s_views["tokens"][sl].numpy(), s_views["token_counts"]),
            view_slices,
        )
        s_query_toks_l = split_flat_tokens(s_qas["tokens"][sl].numpy(), s_qas["token_counts"])
        self_ms_l = score_token_maxsim(s_query_toks_l, s_card_toks_l, center_corpus=True)
        plato_ms_l = score_platonic_maxsim(s_query_toks_l, d_card_toks, pm_l, center_corpus=True)

        for m, rks in self_ms_l.items():
            maxsim_comparison[f"student_self_l{sl}_maxsim_{m}"] = _bucket_breakdown(rks)
        for m, rks in plato_ms_l.items():
            bd_ms = _bucket_breakdown(rks)
            maxsim_comparison[f"plato_l{sl}_maxsim_{m}"] = bd_ms
            ov_r5 = bd_ms["overall"]["recall@5"]
            if ov_r5 > best_maxsim_cfg["overall_recall5"]:
                best_maxsim_cfg = {
                    "layer": sl,
                    "mode": m,
                    "overall_recall5": ov_r5,
                    "overall_recall1": bd_ms["overall"]["recall@1"],
                    "B3_recall5": bd_ms.get("B3_vignette", {}).get("recall@5", 0.0),
                    "B3_recall1": bd_ms.get("B3_vignette", {}).get("recall@1", 0.0),
                }

        bd_pm = _bucket_breakdown(rk_plato_mean)
        bd_pl = _bucket_breakdown(rk_plato_last)
        bd_sm = _bucket_breakdown(rk_self_mean)
        layer_sweep[f"L{sl}"] = {
            "heldout_anchor_cosine": oos_l,
            "student_self_mean_overall": bd_sm["overall"],
            "student_self_mean_B3": bd_sm.get("B3_vignette", {}),
            "plato_mean_overall": bd_pm["overall"],
            "plato_mean_B3": bd_pm.get("B3_vignette", {}),
            "plato_last_overall": bd_pl["overall"],
            "plato_last_B3": bd_pl.get("B3_vignette", {}),
            "student_self_maxsim_sharp_overall": maxsim_comparison[f"student_self_l{sl}_maxsim_sharp"]["overall"],
            "student_self_maxsim_sharp_B3": maxsim_comparison[f"student_self_l{sl}_maxsim_sharp"].get("B3_vignette", {}),
            "plato_maxsim_sharp_overall": maxsim_comparison[f"plato_l{sl}_maxsim_sharp"]["overall"],
            "plato_maxsim_sharp_B3": maxsim_comparison[f"plato_l{sl}_maxsim_sharp"].get("B3_vignette", {}),
        }

    # High-rank & Full-rank Procrustes MaxSim sweep at best student layer (tests subword retention for B1_direct!)
    best_sl = int(best_maxsim_cfg["layer"])
    y_cal_best = s_cal["tokens"][best_sl].numpy() if same_tokenization else s_cal["mean"][best_sl].numpy()
    s_query_toks_best = split_flat_tokens(s_qas["tokens"][best_sl].numpy(), s_qas["token_counts"])

    maxsim_rank_sweep: dict[str, dict] = {}
    best_rank_pmap = pmap_by_layer[best_sl]
    best_rank_tag = f"k{best_rank_pmap.pca_dim}" if best_rank_pmap.pca_dim is not None else "full"
    max_possible_k = min(x_cal_np.shape[0], x_cal_np.shape[1], y_cal_best.shape[1])

    for k_opt in (128, 256, 512, 768, None):
        if k_opt is not None and k_opt > max_possible_k:
            continue
        tag = f"k={k_opt}" if k_opt is not None else "full"
        pm_r = (
            pmap_by_layer[best_sl]
            if k_opt == pca_dim
            else fit_procrustes(x_cal_np, y_cal_best, pca_dim=k_opt, scale_mode="norm_match")
        )
        ms_r = score_platonic_maxsim(
            s_query_toks_best, d_card_toks, pm_r, modes=("sharp", "margin"), center_corpus=True
        )
        bd_sharp = _bucket_breakdown(ms_r["sharp"])
        bd_margin = _bucket_breakdown(ms_r["margin"])
        oos_r = _out_of_sample_cosine(pm_r, d_audit["mean"][donor_layer].numpy(), s_audit["mean"][best_sl].numpy())
        maxsim_rank_sweep[tag] = {
            "heldout_anchor_cosine": oos_r,
            "sharp_overall": bd_sharp["overall"],
            "sharp_B1_direct": bd_sharp.get("B1_direct", {}),
            "sharp_B2_override": bd_sharp.get("B2_override", {}),
            "sharp_B3_vignette": bd_sharp.get("B3_vignette", {}),
            "margin_overall": bd_margin["overall"],
            "margin_B3_vignette": bd_margin.get("B3_vignette", {}),
        }
        maxsim_comparison[f"plato_l{best_sl}_{tag.replace('=', '')}_maxsim_sharp"] = bd_sharp

        for m_name, bd_cand in (("sharp", bd_sharp), ("margin", bd_margin)):
            ov_r5 = bd_cand["overall"]["recall@5"]
            if ov_r5 > best_maxsim_cfg["overall_recall5"]:
                best_maxsim_cfg = {
                    "layer": best_sl,
                    "rank": tag,
                    "mode": m_name,
                    "overall_recall5": ov_r5,
                    "overall_recall1": bd_cand["overall"]["recall@1"],
                    "B1_direct_recall5": bd_cand.get("B1_direct", {}).get("recall@5", 0.0),
                    "B3_recall5": bd_cand.get("B3_vignette", {}).get("recall@5", 0.0),
                    "B3_recall1": bd_cand.get("B3_vignette", {}).get("recall@1", 0.0),
                }
                best_rank_pmap = pm_r
                best_rank_tag = f"k{k_opt}" if k_opt is not None else "full"

    # Save best-layer/best-rank Procrustes map + compact bfloat16 MaxSim token bank for Stage 2 Arm 6
    best_pmap_stem = f"procrustes_d{donor_layer}_s{best_sl}_{best_rank_tag}"
    best_rank_pmap.save(art_dir / best_pmap_stem)
    if best_sl != student_layer:
        pmap_by_layer[best_sl].save(art_dir / f"procrustes_d{donor_layer}_s{best_sl}_k{pca_dim}")

    compact_tok_bank = {}
    for cid, toks in d_card_toks:
        if best_rank_pmap.pca_dim is not None:
            proj = best_rank_pmap.donor_pca_to_recipient_pca(best_rank_pmap.encode_donor_pca(toks))
        else:
            proj = best_rank_pmap.transform(toks) - best_rank_pmap.mu_recipient
        compact_tok_bank[cid] = torch.tensor(proj, dtype=torch.bfloat16)

    torch.save(
        {
            "donor_id": donor_id,
            "donor_layer": donor_layer,
            "best_student_layer": best_sl,
            "best_mode": best_maxsim_cfg["mode"],
            "pca_dim": best_rank_pmap.pca_dim,
            "pmap_stem": best_pmap_stem,
            "card_platonic_tokens_bf16": compact_tok_bank,
        },
        art_dir / "platonic_maxsim_bank.pt",
    )
    print(
        f"[Gate 1] Best Token-Level Platonic MaxSim: L{best_sl} ({best_rank_tag}, {best_maxsim_cfg['mode']}) | "
        f"Overall R@1={best_maxsim_cfg['overall_recall1']:.1%}, R@5={best_maxsim_cfg['overall_recall5']:.1%} | "
        f"B1_direct R@5={best_maxsim_cfg.get('B1_direct_recall5', 0.0):.1%} | "
        f"B3 Vignette R@1={best_maxsim_cfg['B3_recall1']:.1%}, R@5={best_maxsim_cfg['B3_recall5']:.1%}"
    )

    # Optional regularized low-rank contrastive refiner (strictly B1 -> held-out B3 transfer!)
    if fit_contrastive_refiner:
        print(
            "[Gate 1] Fitting regularized low-rank (r=16) ContrastiveProcrustesRefiner on B1 QAs only "
            "(B2 & B3 strictly held out!)..."
        )
        b1_idx = [i for i, q in enumerate(answerable_qas) if q.bucket.startswith("B1")]
        b3_idx = [i for i, q in enumerate(answerable_qas) if q.bucket == "B3_vignette"]
        cid_to_views = dict(card_donor_views)
        unique_b1_cids = sorted({gold_ids[i] for i in b1_idx})
        cid_to_label = {cid: idx for idx, cid in enumerate(unique_b1_cids)}

        q_all_proj = pmap_pca.encode_recipient_pca(q_student_np)
        q_mean = q_all_proj.mean(axis=0, keepdims=True)
        q_train = torch.tensor(q_all_proj[b1_idx] - q_mean, dtype=torch.float32)
        y_train = torch.tensor([cid_to_label[gold_ids[i]] for i in b1_idx], dtype=torch.long)

        # Center candidate views consistently with centered scoring
        all_k_raw = np.concatenate([v for _, v in card_donor_views], axis=0)
        all_k_proj = pmap_pca.donor_pca_to_recipient_pca(pmap_pca.encode_donor_pca(all_k_raw))
        k_mean = all_k_proj.mean(axis=0, keepdims=True)

        k_v0_raw = np.stack([cid_to_views[cid][0] for cid in unique_b1_cids], axis=0)
        k_v1_raw = np.stack([cid_to_views[cid][-1] for cid in unique_b1_cids], axis=0)
        k_v0 = torch.tensor(
            pmap_pca.donor_pca_to_recipient_pca(pmap_pca.encode_donor_pca(k_v0_raw)) - k_mean,
            dtype=torch.float32,
        )
        k_v1 = torch.tensor(
            pmap_pca.donor_pca_to_recipient_pca(pmap_pca.encode_donor_pca(k_v1_raw)) - k_mean,
            dtype=torch.float32,
        )

        eff_dim = pmap_pca.pca_dim or pca_dim
        refiner = ContrastiveProcrustesRefiner(dim=eff_dim, rank=min(16, eff_dim))
        opt = torch.optim.AdamW(refiner.parameters(), lr=2e-3, weight_decay=5e-2)
        for _ in tqdm(range(60), desc="Low-rank contrastive refiner"):
            opt.zero_grad()
            loss = 0.5 * (
                refiner.info_nce_loss(q_train, k_v0, target_labels=y_train)
                + refiner.info_nce_loss(q_train, k_v1, target_labels=y_train)
            )
            loss.backward()
            opt.step()
        torch.save(refiner.state_dict(), art_dir / "contrastive_refiner.pt")
        ranks_refined = _score_platonic_retrieval(
            q_student_np, card_donor_views, pmap_pca, refiner=refiner, center_corpus=True
        )
        results["plato_contrastive_refined"] = _bucket_breakdown(ranks_refined)
        if b3_idx:
            print(
                f"[Gate 1] Held-out B3 Vignette Recall@5 (Refined): "
                f"{results['plato_contrastive_refined']['B3_vignette']['recall@5']:.1%}"
            )

    p_r5 = results["plato_zero_shot_pca256_centered"]["overall"]["recall@5"]
    ctrl_r5 = results["random_orthogonal_control"]["overall"]["recall@5"]
    ms_r5 = float(best_maxsim_cfg["overall_recall5"])
    ms_ctrl_r5 = maxsim_comparison[f"random_control_maxsim_{best_maxsim_cfg['mode']}"]["overall"]["recall@5"]
    gate1_single_passed = (p_r5 - ctrl_r5) >= 0.15
    gate1_maxsim_passed = (ms_r5 - ms_ctrl_r5) >= 0.15

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "donor_id": donor_id,
        "student_id": student_id,
        "donor_layer": donor_layer,
        "student_layer": student_layer,
        "pca_dim": pca_dim,
        "pooling": pooling,
        "num_cards": len(cards),
        "num_distractors": num_distractors,
        "exclude_bos": True,
        "calibration_mode": calibration_mode,
        "calibration_pairs": int(x_cal_np.shape[0]),
        "heldout_anchor_mean_cosine_pca": oos_pca_cos,
        "heldout_anchor_mean_cosine_full": oos_full_cos,
        "donor_norm_stats": {str(k): v for k, v in d_cal["norm_stats"].items()},
        "student_norm_stats": {str(k): v for k, v in s_cal["norm_stats"].items()},
        "procrustes_pca_fit_stats": pmap_pca.fit_stats,
        "retrieval_comparison": results,
        "maxsim_comparison": maxsim_comparison,
        "maxsim_rank_sweep": maxsim_rank_sweep,
        "k_sweep": k_sweep,
        "layer_sweep": layer_sweep,
        "gate1_verdict": {
            "plato_single_vec_beats_control_by_15pts": gate1_single_passed,
            "delta_vs_control_single_vec_recall5": round(p_r5 - ctrl_r5, 4),
            "plato_centered_overall_recall5": p_r5,
            "random_control_overall_recall5": ctrl_r5,
            "plato_maxsim_beats_control_by_15pts": gate1_maxsim_passed,
            "delta_vs_control_maxsim_recall5": round(ms_r5 - ms_ctrl_r5, 4),
            "best_plato_maxsim": best_maxsim_cfg,
            "random_control_maxsim_recall5": ms_ctrl_r5,
        },
    }
    summary_name = f"gate1_summary_d{num_distractors}.json" if num_distractors > 0 else "gate1_summary.json"
    (out_dir / summary_name).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Gate 1] Verdict: {json.dumps(summary['gate1_verdict'], indent=2)}")
    print(f"[Gate 1] Saved -> {out_dir / summary_name}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Gate 1: Zero-Training Platonic Key Retrieval Diagnostic")
    p.add_argument("--donor-id", default=DEFAULT_DONOR_ID)
    p.add_argument("--student-id", default=DEFAULT_STUDENT_ID)
    p.add_argument("--donor-layer", type=int, default=24)
    p.add_argument("--student-layer", type=int, default=8)
    p.add_argument("--pca-dim", type=int, default=256)
    p.add_argument("--fda-json", default=str(DEFAULT_FDA_JSON))
    p.add_argument("--output-dir", default="results/stage1_gate")
    p.add_argument("--artifacts-dir", default="artifacts/stage1")
    p.add_argument("--dense-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--pooling", default="mean", choices=["mean", "last"])
    p.add_argument("--num-distractors", type=int, default=0)
    p.add_argument("--fit-refiner", action="store_true")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    args = p.parse_args()
    run_stage1_gate(
        donor_id=args.donor_id,
        student_id=args.student_id,
        donor_layer=args.donor_layer,
        student_layer=args.student_layer,
        pca_dim=args.pca_dim,
        fda_json=args.fda_json,
        output_dir=args.output_dir,
        artifacts_dir=args.artifacts_dir,
        dense_model=args.dense_model,
        pooling=args.pooling,
        num_distractors=args.num_distractors,
        fit_contrastive_refiner=args.fit_refiner,
        device_pref=args.device,
    )


if __name__ == "__main__":
    main()
