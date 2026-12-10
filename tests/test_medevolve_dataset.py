"""Unit tests verifying official 2025-2026 FDA dataset integrity and anti-leakage splits."""

from __future__ import annotations

from plato_kblam.dataset_medevolve import (
    DEFAULT_FDA_JSON,
    build_medevolve_benchmark,
    extract_numeric_tokens,
    load_raw_fda_approvals,
)


def test_official_fda_json_loaded_and_post_cutoff():
    drugs = load_raw_fda_approvals(DEFAULT_FDA_JSON)
    assert len(drugs) >= 100
    years = {d["approval_year"] for d in drugs}
    assert years == {2025, 2026}
    verified = sum(1 for d in drugs if d.get("openfda_verified"))
    assert verified >= 75


def test_medevolve_4_buckets_and_zero_refusal_leakage():
    bench = build_medevolve_benchmark(DEFAULT_FDA_JSON, holdout_refusal_count=12, num_distractors=50, seed=42)
    cards = bench["cards"]
    qas = bench["qas"]

    active_ids = {c.card_id for c in cards}
    active_brands = {c.brand_name.lower() for c in cards}

    # Verify all 4 buckets exist
    buckets = {q.bucket for q in qas}
    assert {"B1_direct", "B1_dosing", "B1_mechanism", "B2_override", "B3_vignette", "B4_refusal"}.issubset(buckets)

    # Distractor count respected
    assert bench["stats"]["distractor_cards"] == 50

    # Zero leakage: held-out B4 refusal subjects must NOT appear in active cards
    refusal_qas = [q for q in qas if q.bucket == "B4_refusal"]
    assert len(refusal_qas) == 22  # 12 real held-out FDA + 10 fictional
    for rq in refusal_qas:
        assert rq.is_unanswerable
        assert rq.target_card_id is None
        assert rq.subject_span.lower() not in active_brands

    # Indirect B3 vignettes must point to active cards AND omit the drug's brand name in the question
    vignettes = [q for q in qas if q.bucket == "B3_vignette"]
    assert len(vignettes) >= 20
    card_by_id = {c.card_id: c for c in cards}
    for vq in vignettes:
        assert vq.target_card_id in active_ids
        target_card = card_by_id[vq.target_card_id]
        assert target_card.brand_name.lower() not in vq.question.lower()


def test_numeric_dosage_extraction():
    text = "Loading dose 100 mg PO once, then 50 mg q12h for 14 days; or 4 mg/kg IV every 6 months."
    nums = extract_numeric_tokens(text)
    assert "100 mg" in nums
    assert "50 mg" in nums
    assert "14 days" in nums
    assert "4 mg/kg" in nums
    assert "6 months" in nums


def test_b1_mechanism_keywords_clean_and_target_specific():
    bench = build_medevolve_benchmark(DEFAULT_FDA_JSON, seed=42)
    moas = [q for q in bench["qas"] if q.bucket == "B1_mechanism"]
    assert len(moas) >= 60
    for q in moas:
        assert "mechanism" not in q.accepted_keywords
        assert "action" not in q.accepted_keywords
        assert not q.expected_answer.lower().startswith("12.1 mechanism")
    # Tradipitant (Nereus): must target NK1 and NOT leak 5-HT3 from negative clause or echo its own name
    trad = [q for q in moas if "tradipitant" in q.question.lower()]
    assert len(trad) == 1
    assert "nk1" in trad[0].accepted_keywords
    assert "5-ht3" not in trad[0].accepted_keywords
    assert "tradipitant" not in trad[0].accepted_keywords
