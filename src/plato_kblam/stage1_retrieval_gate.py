"""Gate 1: Zero-Training Platonic Key Retrieval Diagnostic (MedGemma-4B L24 -> Gemma-3-1B L8).

Tests our first core scientific hypothesis BEFORE any heavy GPU training:
  Can a 256-dim closed-form Orthogonal Procrustes key bank extracted from MedGemma-4B (L24)
  and queried purely by Gemma-3-1B's internal Layer-8 hidden state match or beat external
  bi-encoders (MiniLM) and BM25—especially on Bucket 3 Indirect Clinical Vignettes?

Runs cleanly on MacBook Pro M5 Pro (128 GB MPS) or RTX 3090 (24 GB CUDA, loads donor then student
sequentially to stay well under 12 GB VRAM!).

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
from plato_kblam.medical_anchors import build_anchor_probes, first_token_matches, split_anchors_by_subject
from plato_kblam.metrics import compute_retrieval_metrics
from plato_kblam.models import (
    DEFAULT_DONOR_ID,
    DEFAULT_STUDENT_ID,
    extract_hidden_states,
    load_model_and_tokenizer,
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


def _score_platonic_retrieval(
    q_student_states: np.ndarray,
    card_donor_views: list[tuple[str, np.ndarray]],
    pmap: ProcrustesMap,
    refiner: Optional[ContrastiveProcrustesRefiner] = None,
    top_k: int = 10,
) -> list[list[str]]:
    """Rank cards for each student query vector via O(M) cosine similarity in Platonic space."""
    # Project card donor views into recipient space (PCA k-dim if available)
    key_rows = []
    view_cids = []
    for cid, views in card_donor_views:
        if pmap.pca_dim is not None:
            z_d = pmap.encode_donor_pca(views)
            z_r = pmap.donor_pca_to_recipient_pca(z_d)
        else:
            z_r = pmap.transform(views) - pmap.mu_recipient
        norms = np.linalg.norm(z_r, axis=1, keepdims=True) + 1e-12
        for row in z_r / norms:
            key_rows.append(row.astype(np.float32))
            view_cids.append(cid)
    key_mat = np.stack(key_rows, axis=0)  # (N_views, d)

    # Project student query states
    if pmap.pca_dim is not None:
        q_proj = pmap.encode_recipient_pca(q_student_states)
    else:
        q_proj = (q_student_states - pmap.mu_recipient).astype(np.float32)

    if refiner is not None:
        with torch.no_grad():
            dev = next(refiner.parameters()).device
            q_proj = refiner(torch.tensor(q_proj, dtype=torch.float32, device=dev)).cpu().numpy()
    else:
        q_proj = q_proj / (np.linalg.norm(q_proj, axis=1, keepdims=True) + 1e-12)

    sim_mat = q_proj.astype(np.float32) @ key_mat.T  # (N_q, N_views)
    ranked_all: list[list[str]] = []
    for row in sim_mat:
        best_by_card: dict[str, float] = {}
        for cid, sc in zip(view_cids, row.tolist()):
            if cid not in best_by_card or sc > best_by_card[cid]:
                best_by_card[cid] = sc
        ranked_all.append([cid for cid, _ in sorted(best_by_card.items(), key=lambda x: -x[1])[:top_k]])
    return ranked_all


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

    bench = build_medevolve_benchmark(fda_json, seed=42)
    cards = bench["cards"]
    answerable_qas = [q for q in bench["qas"] if not q.is_unanswerable and q.target_card_id]
    gold_ids = [q.target_card_id for q in answerable_qas if q.target_card_id]

    cal_anchors, _ = split_anchors_by_subject(build_anchor_probes(), cal_fraction=0.70, seed=42)

    # Flatten card key views for batched donor encoding
    flat_view_texts: list[str] = []
    view_slices: list[tuple[str, int, int]] = []
    for c in cards:
        vs = build_card_key_views(c)
        start = len(flat_view_texts)
        flat_view_texts.extend(vs)
        view_slices.append((c.card_id, start, len(flat_view_texts)))

    # --- STEP 1: Donor (MedGemma-4B) extraction (sequential load keeps RTX 3090 VRAM < 12 GB!) ---
    print(f"[Gate 1] Loading donor {donor_id} (layer {donor_layer})...")
    donor_model, donor_tok = load_model_and_tokenizer(donor_id, profile=profile, hf_token=hf_token)

    d_anchor_states, d_anchor_logits = extract_hidden_states(
        donor_model,
        donor_tok,
        [p.prompt for p in cal_anchors],
        layer_idx=donor_layer,
        pooling="subject_last",
        subjects=[p.subject for p in cal_anchors],
        batch_size=8,
        return_next_logits=True,
    )
    assert d_anchor_logits is not None
    d_correct = [
        first_token_matches(donor_tok.decode([tid], skip_special_tokens=True), p.answer, p.aliases)
        for tid, p in zip(d_anchor_logits.argmax(dim=-1).tolist(), cal_anchors)
    ]

    print(f"[Gate 1] Encoding {len(flat_view_texts)} card views via donor L{donor_layer}...")
    d_view_states, _ = extract_hidden_states(
        donor_model,
        donor_tok,
        flat_view_texts,
        layer_idx=donor_layer,
        pooling=pooling,  # type: ignore[arg-type]
        batch_size=8,
    )
    del donor_model
    empty_device_cache(profile.device_type)

    # --- STEP 2: Student (Gemma-3-1B) extraction ---
    print(f"[Gate 1] Loading student {student_id} (layer {student_layer})...")
    student_model, student_tok = load_model_and_tokenizer(student_id, profile=profile, hf_token=hf_token)

    s_anchor_states, s_anchor_logits = extract_hidden_states(
        student_model,
        student_tok,
        [p.prompt for p in cal_anchors],
        layer_idx=student_layer,
        pooling="subject_last",
        subjects=[p.subject for p in cal_anchors],
        batch_size=16,
        return_next_logits=True,
    )
    assert s_anchor_logits is not None
    s_correct = [
        first_token_matches(student_tok.decode([tid], skip_special_tokens=True), p.answer, p.aliases)
        for tid, p in zip(s_anchor_logits.argmax(dim=-1).tolist(), cal_anchors)
    ]

    print(f"[Gate 1] Extracting student L{student_layer} states for {len(answerable_qas)} clinical queries...")
    s_query_states, _ = extract_hidden_states(
        student_model,
        student_tok,
        [q.question for q in answerable_qas],
        layer_idx=student_layer,
        pooling=pooling,  # type: ignore[arg-type]
        batch_size=16,
    )
    del student_model
    empty_device_cache(profile.device_type)

    # --- STEP 3: Closed-form Orthogonal Procrustes fit on shared clinical anchors ---
    shared_idx = [i for i in range(len(cal_anchors)) if d_correct[i] and s_correct[i]]
    if len(shared_idx) < 40:
        shared_idx = list(range(len(cal_anchors)))
    print(f"[Gate 1] Fitting closed-form Procrustes (k={pca_dim}) on {len(shared_idx)} shared medical anchors...")

    pmap_pca = fit_procrustes(
        d_anchor_states[shared_idx].numpy(),
        s_anchor_states[shared_idx].numpy(),
        pca_dim=pca_dim,
        scale_mode="norm_match",
    )
    pmap_full = fit_procrustes(
        d_anchor_states[shared_idx].numpy(),
        s_anchor_states[shared_idx].numpy(),
        pca_dim=None,
        scale_mode="norm_match",
    )
    pmap_ctrl = make_control_map(pmap_full, mode="random_orthogonal", seed=42)

    pmap_pca.save(art_dir / f"procrustes_d{donor_layer}_s{student_layer}_k{pca_dim}")
    pmap_full.save(art_dir / f"procrustes_d{donor_layer}_s{student_layer}_full")

    # Save donor views for instant reuse in Stage 2 (Arm 6 KV-Bank) & Stage 3 (Plato-KBLaM)!
    card_donor_views = [
        (cid, d_view_states[s:e].numpy()) for cid, s, e in view_slices
    ]
    torch.save(
        {
            "donor_id": donor_id,
            "donor_layer": donor_layer,
            "pooling": pooling,
            "card_donor_views": dict(card_donor_views),
        },
        art_dir / "donor_card_views.pt",
    )

    # --- STEP 4: Evaluate Retrieval (Zero-Training Plato vs Controls vs BM25 vs MiniLM) ---
    q_np = s_query_states.numpy()
    ranks_plato_pca = _score_platonic_retrieval(q_np, card_donor_views, pmap_pca)
    ranks_plato_full = _score_platonic_retrieval(q_np, card_donor_views, pmap_full)
    ranks_ctrl = _score_platonic_retrieval(q_np, card_donor_views, pmap_ctrl)

    bm25 = BM25Retriever(cards)
    dense = DenseRetriever(cards, model_name=dense_model, device="cpu")
    ranks_bm25 = [[c.card_id for c, _ in bm25.retrieve(q.question, top_k=10)] for q in answerable_qas]
    ranks_dense = [[c.card_id for c, _ in dense.retrieve(q.question, top_k=10)] for q in answerable_qas]

    def _bucket_breakdown(ranks: list[list[str]]) -> dict:
        out = {"overall": compute_retrieval_metrics(ranks, gold_ids)}
        for b in sorted({q.bucket for q in answerable_qas}):
            idxs = [i for i, q in enumerate(answerable_qas) if q.bucket == b]
            out[b] = compute_retrieval_metrics([ranks[i] for i in idxs], [gold_ids[i] for i in idxs])
        return out

    results = {
        "plato_zero_shot_pca256": _bucket_breakdown(ranks_plato_pca),
        "plato_zero_shot_full": _bucket_breakdown(ranks_plato_full),
        "random_orthogonal_control": _bucket_breakdown(ranks_ctrl),
        "bm25": _bucket_breakdown(ranks_bm25),
        "dense_minilm": _bucket_breakdown(ranks_dense),
    }

    # Optional lightweight 256x256 contrastive refiner (strictly B1->B3 zero-shot vignette transfer!)
    if fit_contrastive_refiner:
        print("[Gate 1] Fitting lightweight 256x256 ContrastiveProcrustesRefiner on B1 direct QAs only (B3 held out!)...")
        b1_idx = [i for i, q in enumerate(answerable_qas) if q.bucket.startswith("B1")]
        b3_idx = [i for i, q in enumerate(answerable_qas) if q.bucket == "B3_vignette"]
        cid_to_views = dict(card_donor_views)
        unique_b1_cids = sorted({gold_ids[i] for i in b1_idx})
        cid_to_label = {cid: idx for idx, cid in enumerate(unique_b1_cids)}

        q_train = torch.tensor(pmap_pca.encode_recipient_pca(q_np[b1_idx]), dtype=torch.float32)
        y_train = torch.tensor([cid_to_label[gold_ids[i]] for i in b1_idx], dtype=torch.long)

        # Build unique candidate key banks for both View 0 (entity/key) and View 1 (clinical card text)
        # so multiple QAs referencing the same drug never act as false negatives against each other.
        k_v0_raw = np.stack([cid_to_views[cid][0] for cid in unique_b1_cids], axis=0)
        k_v1_raw = np.stack([cid_to_views[cid][-1] for cid in unique_b1_cids], axis=0)
        k_v0 = torch.tensor(
            pmap_pca.donor_pca_to_recipient_pca(pmap_pca.encode_donor_pca(k_v0_raw)),
            dtype=torch.float32,
        )
        k_v1 = torch.tensor(
            pmap_pca.donor_pca_to_recipient_pca(pmap_pca.encode_donor_pca(k_v1_raw)),
            dtype=torch.float32,
        )

        refiner = ContrastiveProcrustesRefiner(dim=pmap_pca.pca_dim or pca_dim)
        opt = torch.optim.AdamW(refiner.parameters(), lr=3e-3, weight_decay=1e-2)
        for _ in tqdm(range(150), desc="Contrastive 256x256 refiner"):
            opt.zero_grad()
            loss = 0.5 * (
                refiner.info_nce_loss(q_train, k_v0, target_labels=y_train)
                + refiner.info_nce_loss(q_train, k_v1, target_labels=y_train)
            )
            loss.backward()
            opt.step()
        torch.save(refiner.state_dict(), art_dir / "contrastive_refiner.pt")
        ranks_refined = _score_platonic_retrieval(q_np, card_donor_views, pmap_pca, refiner=refiner)
        results["plato_contrastive_refined"] = _bucket_breakdown(ranks_refined)
        if b3_idx:
            print(
                f"[Gate 1] Held-out B3 Vignette Recall@5 (Refined): "
                f"{results['plato_contrastive_refined']['B3_vignette']['recall@5']:.1%}"
            )

    p_r5 = results["plato_zero_shot_pca256"]["overall"]["recall@5"]
    ctrl_r5 = results["random_orthogonal_control"]["overall"]["recall@5"]
    gate1_passed = (p_r5 - ctrl_r5) >= 0.15

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "donor_id": donor_id,
        "student_id": student_id,
        "donor_layer": donor_layer,
        "student_layer": student_layer,
        "pca_dim": pca_dim,
        "pooling": pooling,
        "shared_calibration_anchors": len(shared_idx),
        "procrustes_pca_fit_stats": pmap_pca.fit_stats,
        "retrieval_comparison": results,
        "gate1_verdict": {
            "plato_beats_random_control_by_15pts": gate1_passed,
            "delta_vs_control_recall5": round(p_r5 - ctrl_r5, 4),
        },
    }
    (out_dir / "gate1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Gate 1] Verdict: {json.dumps(summary['gate1_verdict'], indent=2)}")
    print(f"[Gate 1] Saved -> {out_dir / 'gate1_summary.json'}")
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
        fit_contrastive_refiner=args.fit_refiner,
        device_pref=args.device,
    )


if __name__ == "__main__":
    main()
