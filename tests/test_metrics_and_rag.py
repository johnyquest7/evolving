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


def test_b1_dosing_concise_answer_and_unicode_normalization():
    qa_dose = ClinicalQA(
        qa_id="b1_dose_test",
        bucket="B1_dosing",
        question="What is the FDA-approved recommended dosage for Voyxact (sibeprenlimab-szsi)?",
        expected_answer="400 mg injected subcutaneously once every 4 weeks.",
        accepted_keywords=["voyxact", "sibeprenlimab-szsi"],
        expected_numerics=["400 mg", "4 weeks"],
    )
    # Concise correct dose without repeating drug name must pass
    ok = score_single_qa(qa_dose, "400 mg injected subcutaneously once every 4 weeks.")
    assert ok["fact_hit"] is True
    assert ok["correct"] is True
    assert ok["numeric_fidelity"] == 1.0

    # Wrong dose echoing drug name must fail
    wrong = score_single_qa(qa_dose, "Voyxact (sibeprenlimab-szsi) is 10 mg daily.")
    assert wrong["fact_hit"] is False
    assert wrong["correct"] is False
    assert wrong["numeric_fidelity"] == 0.0

    # Non-breaking hyphen and general comma normalization
    qa_moa = ClinicalQA(
        qa_id="b1_moa_test",
        bucket="B1_mechanism",
        question="MoA of Exdensur?",
        expected_answer="IL-5 antagonist",
        accepted_keywords=["il-5"],
    )
    assert score_single_qa(qa_moa, "Depemokimab is an IL\u20115 antagonist.")["correct"] is True
    assert score_numeric_fidelity("Take 1,500 mg twice daily for 5 days.", ["1500 mg", "5 days"]) == 1.0


def test_chat_prompt_encoding_no_double_bos_and_stop_tokens():
    import torch
    from plato_kblam.models import (
        encode_chat_prompt,
        format_chat_prompt,
        get_primary_turn_end_token_id,
        get_stop_token_ids,
    )

    class MockGemma3Tokenizer:
        bos_token = "<bos>"
        eos_token_id = 1
        unk_token_id = 3
        chat_template = "mock"

        def get_vocab(self):
            return {"<bos>": 2, "<eos>": 1, "<end_of_turn>": 106}

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            assert not tokenize and add_generation_prompt
            return f"<bos><start_of_turn>user\n{messages[0]['content']}<end_of_turn>\n<start_of_turn>model\n"

        def __call__(self, text, return_tensors="pt", add_special_tokens=True):
            self.last_add_special_tokens = add_special_tokens
            return {"input_ids": torch.tensor([[2, 10, 11]]), "attention_mask": torch.tensor([[1, 1, 1]])}

    tok = MockGemma3Tokenizer()
    rendered, used = format_chat_prompt(tok, "Question: Dose?")
    assert used is True and rendered.startswith("<bos><start_of_turn>user")

    _ = encode_chat_prompt(tok, "Question: Dose?")
    assert tok.last_add_special_tokens is False  # Prevents double <bos>

    stop_ids = get_stop_token_ids(None, tok)
    assert isinstance(stop_ids, list) and 1 in stop_ids and 106 in stop_ids
    assert get_primary_turn_end_token_id(None, tok) == 106
