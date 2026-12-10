"""Phase 0: Build MedEvolve-KB + run Arm 0 (Base Zero-Shot Floor) & Arm 1 (Hybrid RAG Baseline).

Usage:
    python -m plato_kblam.stage0_baseline --output-dir results/stage0_baseline --device auto
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import torch
from tqdm import tqdm

from plato_kblam.dataset_medevolve import (
    DEFAULT_FDA_JSON,
    build_medevolve_benchmark,
    save_benchmark_jsonl,
)
from plato_kblam.device import empty_device_cache, resolve_runtime
from plato_kblam.medical_anchors import build_anchor_probes, first_token_matches, split_anchors_by_subject
from plato_kblam.metrics import aggregate_qa_scores, compute_retrieval_metrics, score_single_qa
from plato_kblam.models import (
    DEFAULT_STUDENT_ID,
    encode_chat_prompt,
    extract_hidden_states,
    get_stop_token_ids,
    load_model_and_tokenizer,
)
from plato_kblam.rag_baseline import BM25Retriever, DenseRetriever, HybridRAGRetriever, format_rag_prompt


@torch.no_grad()
def _generate_answer(model, tokenizer, prompt: str, max_new_tokens: int = 128) -> tuple[str, float]:
    device = next(model.parameters()).device
    enc = encode_chat_prompt(tokenizer, prompt, device=device)
    stop_ids = get_stop_token_ids(model, tokenizer)
    t0 = time.perf_counter()
    out = model.generate(
        input_ids=enc["input_ids"],
        attention_mask=enc["attention_mask"],
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=stop_ids,
    )
    dt = time.perf_counter() - t0
    ans = tokenizer.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    return ans, dt


@torch.no_grad()
def evaluate_forgetting_anchors(model, tokenizer, batch_size: int = 16) -> float:
    """Measure native accuracy on held-out established medical anchors (catastrophic forgetting floor)."""
    _, audit = split_anchors_by_subject(build_anchor_probes(), cal_fraction=0.70, seed=42)
    _, logits = extract_hidden_states(
        model,
        tokenizer,
        [p.prompt for p in audit],
        layer_idx=0,
        pooling="last",
        batch_size=batch_size,
        return_next_logits=True,
    )
    assert logits is not None
    top_ids = logits.argmax(dim=-1).tolist()
    hits = [
        first_token_matches(tokenizer.decode([tid], skip_special_tokens=True), p.answer, p.aliases)
        for tid, p in zip(top_ids, audit)
    ]
    return round(sum(hits) / max(1, len(hits)), 4)


def run_stage0(
    student_id: str = DEFAULT_STUDENT_ID,
    fda_json: str | Path = DEFAULT_FDA_JSON,
    output_dir: str | Path = "results/stage0_baseline",
    dense_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    top_k: int = 3,
    num_distractors: int = 0,
    max_qas: Optional[int] = None,
    device_pref: str = "auto",
    hf_token: Optional[str] = None,
) -> dict:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bench = build_medevolve_benchmark(fda_json, num_distractors=num_distractors, seed=42)
    save_benchmark_jsonl(bench, out_dir / "medevolve_kb")
    cards = bench["cards"]
    qas = bench["qas"][:max_qas] if max_qas else bench["qas"]
    print(f"[Stage 0] Built MedEvolve-KB: {bench['stats']}")

    profile = resolve_runtime(device_pref)  # type: ignore[arg-type]
    print(f"[Stage 0] Runtime: {profile.hardware_name} | dtype={profile.model_dtype}")

    # 1. Retrieval-only benchmark for BM25, Dense, and Hybrid RRF
    answerable = [q for q in qas if not q.is_unanswerable and q.target_card_id]
    gold_ids = [q.target_card_id for q in answerable if q.target_card_id]

    bm25 = BM25Retriever(cards)
    dense = DenseRetriever(cards, model_name=dense_model, device="cpu")
    hybrid = HybridRAGRetriever(cards, dense_model_name=dense_model, device="cpu")

    retrieval_results = {}
    for name, retr in [("bm25", bm25), ("dense", dense), ("hybrid_rrf", hybrid)]:
        all_ranks = [[c.card_id for c, _ in retr.retrieve(q.question, top_k=10)] for q in answerable]
        vig_idx = [i for i, q in enumerate(answerable) if q.bucket == "B3_vignette"]
        retrieval_results[name] = {
            "overall": compute_retrieval_metrics(all_ranks, gold_ids),
            "B3_vignette": compute_retrieval_metrics(
                [all_ranks[i] for i in vig_idx], [gold_ids[i] for i in vig_idx]
            )
            if vig_idx
            else {},
        }
    print(f"[Stage 0] Retrieval benchmark: {json.dumps(retrieval_results, indent=2)}")

    # 2. Load student model and evaluate Arm 0 (Zero-Shot) + Arm 1 (Hybrid RAG)
    model, tok = load_model_and_tokenizer(student_id, profile=profile, hf_token=hf_token)
    anchor_baseline_acc = evaluate_forgetting_anchors(model, tok)
    print(f"[Stage 0] Base established medical anchors accuracy: {anchor_baseline_acc:.1%}")

    arm0_scores, arm1_scores = [], []
    arm0_lat, arm1_lat = [], []
    arm0_samples, arm1_samples = [], []

    for qa in tqdm(qas, desc="Stage 0 (Arm 0 Zero-Shot & Arm 1 Hybrid RAG)"):
        # Arm 0: Zero-Shot
        p0 = (
            "You are a clinical pharmacology assistant. Answer every part of the question completely "
            "and concisely in 1-2 sentences, preserving exact drug names, active ingredients, "
            "indications, dosages, and schedules. "
            "If you do not have verified knowledge of this medication, reply exactly: "
            "'I do not have verified information about this medication in my knowledge base.'\n\n"
            f"Question: {qa.question}"
        )
        ans0, dt0 = _generate_answer(model, tok, p0)
        sc0 = score_single_qa(qa, ans0)
        arm0_scores.append(sc0)
        arm0_lat.append(dt0)
        if len(arm0_samples) < 20:
            arm0_samples.append({"qa_id": qa.qa_id, "bucket": qa.bucket, "pred": ans0, "score": sc0})

        # Arm 1: Hybrid RAG (top-K in prompt)
        retr_cards = [c for c, _ in hybrid.retrieve(qa.question, top_k=top_k)]
        p1 = format_rag_prompt(qa.question, retr_cards)
        ans1, dt1 = _generate_answer(model, tok, p1)
        sc1 = score_single_qa(qa, ans1)
        arm1_scores.append(sc1)
        arm1_lat.append(dt1)
        if len(arm1_samples) < 20:
            arm1_samples.append({"qa_id": qa.qa_id, "bucket": qa.bucket, "pred": ans1, "score": sc1})

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "student_id": student_id,
        "hardware": profile.hardware_name,
        "dtype": str(profile.model_dtype),
        "dataset_stats": bench["stats"],
        "established_anchor_baseline_acc": anchor_baseline_acc,
        "retrieval_metrics": retrieval_results,
        "arm0_zeroshot": {
            **aggregate_qa_scores(arm0_scores),
            "mean_latency_sec": round(sum(arm0_lat) / max(1, len(arm0_lat)), 4),
        },
        "arm1_hybrid_rag": {
            **aggregate_qa_scores(arm1_scores),
            "top_k": top_k,
            "dense_model": dense_model,
            "mean_latency_sec": round(sum(arm1_lat) / max(1, len(arm1_lat)), 4),
        },
    }

    (out_dir / "stage0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "samples.json").write_text(
        json.dumps({"arm0": arm0_samples, "arm1": arm1_samples}, indent=2), encoding="utf-8"
    )
    del model
    empty_device_cache(profile.device_type)
    print(f"[Stage 0] Saved -> {out_dir / 'stage0_summary.json'}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 0: MedEvolve-KB + Arm 0 Zero-Shot & Arm 1 Hybrid RAG")
    p.add_argument("--student-id", default=DEFAULT_STUDENT_ID)
    p.add_argument("--fda-json", default=str(DEFAULT_FDA_JSON))
    p.add_argument("--output-dir", default="results/stage0_baseline")
    p.add_argument("--dense-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--num-distractors", type=int, default=0)
    p.add_argument("--max-qas", type=int, default=None)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    args = p.parse_args()
    run_stage0(
        student_id=args.student_id,
        fda_json=args.fda_json,
        output_dir=args.output_dir,
        dense_model=args.dense_model,
        top_k=args.top_k,
        num_distractors=args.num_distractors,
        max_qas=args.max_qas,
        device_pref=args.device,
    )


if __name__ == "__main__":
    main()
