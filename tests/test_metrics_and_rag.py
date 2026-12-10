"""Unit tests for clinical metrics (exact dose fidelity, refusal F1), BM25, and runtime device detection."""

from __future__ import annotations

from plato_kblam.dataset_medevolve import DEFAULT_FDA_JSON, ClinicalQA, build_medevolve_benchmark
from plato_kblam.device import resolve_runtime
from plato_kblam.metrics import (
    aggregate_qa_scores,
    compute_retrieval_metrics,
    is_refusal_response,
    score_numeric_fidelity,
    score_single_qa,
)
from plato_kblam.rag_baseline import BM25Retriever


def test_numeric_fidelity_and_refusal_metrics():
    assert score_numeric_fidelity("Loading dose 100 mg PO once, then 50 mg every 12 hours.", ["100 mg", "50 mg"]) == 1.0
    assert score_numeric_fidelity("Take 100 mg daily.", ["100 mg", "50 mg"]) == 0.5
    assert score_numeric_fidelity("Take 200 mg daily.", ["100 mg", "50 mg"]) == 0.0

    assert is_refusal_response("I do not have verified information about this medication in my knowledge base.")
    assert not is_refusal_response("Journavx (suzetrigine) is dosed 100 mg loading then 50 mg q12h.")

    qa_ok = ClinicalQA(
        qa_id="q1",
        bucket="B1_dosing",
        question="Dose of Journavx?",
        expected_answer="100 mg loading then 50 mg q12h",
        accepted_keywords=["journavx", "suzetrigine"],
        expected_numerics=["100 mg", "50 mg"],
    )
    qa_oob = ClinicalQA(
        qa_id="q2",
        bucket="B4_refusal",
        question="Dose of Zelvoximab?",
        expected_answer="I do not have verified information.",
        accepted_keywords=["not in"],
        is_unanswerable=True,
    )
    r1 = score_single_qa(qa_ok, "Journavx (suzetrigine) is 100 mg loading followed by 50 mg q12h.")
    r2 = score_single_qa(qa_oob, "I do not have verified information about this medication in my knowledge base.")
    agg = aggregate_qa_scores([r1, r2])
    assert agg["answerable_accuracy"] == 1.0
    assert agg["exact_numeric_fidelity"] == 1.0
    assert agg["refusal_f1"] == 1.0
    assert agg["out_of_kb_hallucination_rate"] == 0.0


def test_bm25_retriever_and_metrics():
    bench = build_medevolve_benchmark(DEFAULT_FDA_JSON, seed=42)
    bm25 = BM25Retriever(bench["cards"])
    hits = bm25.retrieve("What is the recommended dosage for Journavx suzetrigine?", top_k=5)
    assert any(c.brand_name.lower() == "journavx" for c, _ in hits)

    rm = compute_retrieval_metrics([["a", "b", "c"], ["x", "y", "z"]], ["a", "z"], ks=(1, 3))
    assert rm["recall@1"] == 0.5
    assert rm["recall@3"] == 1.0
    assert abs(rm["mrr"] - (1.0 + 1.0 / 3.0) / 2.0) < 1e-3


def test_runtime_profile_cpu_safe():
    prof = resolve_runtime("cpu")
    assert prof.device_type == "cpu"
    assert prof.recommended_batch_size >= 1
