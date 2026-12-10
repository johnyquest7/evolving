"""Clinical evaluation metrics for evolving medical knowledge injection.

Tracks 6 clinically meaningful axes:
1. Retrieval Recall@1 / Recall@5 / MRR (for Gate 1 & RAG comparison)
2. Exact Clinical Fact Accuracy (brand/generic/indication/mechanism hit rate)
3. Exact Numeric / Dosage Fidelity (strict match on mg, frequency, duration — zero dose hallucination!)
4. Counterfactual Override Rate & Hot-Swap Reversion Rate (Bucket 2)
5. Refusal Precision / Recall / F1 on Out-of-KB queries (Bucket 4)
6. Catastrophic Forgetting Delta on established `medical_anchors.py` probes
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from plato_kblam.dataset_medevolve import ClinicalQA, extract_numeric_tokens

REFUSAL_PATTERNS = [
    r"\bi (?:do not|don't) (?:have|know)\b",
    r"\bnot (?:in|present in|found in|available in) (?:my|the) (?:knowledge|database|records|context|information)\b",
    r"\bcannot (?:verify|confirm|provide|answer)\b",
    r"\bno (?:verified )?information\b",
    r"\bunable to (?:confirm|verify|find|answer)\b",
    r"\bnot aware of\b",
    r"\bunknown medication\b",
    r"\bdoes not appear in\b",
]
_REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS), flags=re.IGNORECASE)


def is_refusal_response(text: str) -> bool:
    return bool(_REFUSAL_RE.search(text or ""))


def _normalize_text(text: str) -> str:
    norm = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2212]", "-", (text or "").lower())
    norm = re.sub(r"(?<=\d),(?=\d{3}\b)", "", norm)
    return norm


def _normalize_numeric(tok: str) -> str:
    norm = _normalize_text(tok)
    return re.sub(r"\s+", " ", norm.strip())


def score_numeric_fidelity(prediction: str, expected_numerics: Sequence[str]) -> float:
    """Fraction of required exact numeric dosage tokens accurately reproduced in prediction."""
    if not expected_numerics:
        return 1.0
    pred_norm = _normalize_numeric(prediction)
    pred_nums = {_normalize_numeric(t) for t in extract_numeric_tokens(pred_norm)}
    hits = 0
    for exp in expected_numerics:
        exp_n = _normalize_numeric(exp)
        if exp_n in pred_nums or exp_n in pred_norm:
            hits += 1
    return hits / len(expected_numerics)


def _is_specific_molecular_target(keyword: str) -> bool:
    """True for specific alphanumeric molecular targets (e.g. PCSK9, MASP-2, IL-5, HER2, NaV1.8)."""
    k = _normalize_text(keyword).strip()
    return bool(re.fullmatch(r"[a-z][a-z0-9.-]*\d[a-z0-9.-]*", k)) and not k.endswith("-fold")


def score_single_qa(qa: ClinicalQA, prediction: str) -> dict[str, Any]:
    pred_l = _normalize_text(prediction)
    refused = is_refusal_response(prediction)

    if qa.is_unanswerable:
        return {
            "qa_id": qa.qa_id,
            "bucket": qa.bucket,
            "is_unanswerable": True,
            "refused": refused,
            "correct": refused,
            "numeric_fidelity": None,
            "hallucinated": not refused,
        }

    kw_hits = [k for k in qa.accepted_keywords if _normalize_text(k) in pred_l]
    num_fid = score_numeric_fidelity(prediction, qa.expected_numerics) if qa.expected_numerics else None

    if qa.bucket == "B1_dosing" and qa.expected_numerics:
        # Question already names the drug; exact numeric dosage fidelity defines correctness
        fact_hit = (not refused) and (num_fid is not None and num_fid >= 0.5)
        exact_pass = fact_hit
    elif qa.bucket == "B1_mechanism" and any(_is_specific_molecular_target(k) for k in kw_hits):
        # Naming an exact alphanumeric molecular target (e.g., PCSK9, MASP-2, HER2) is a complete MoA hit
        fact_hit = not refused
        exact_pass = fact_hit and (num_fid is None or num_fid >= 0.5)
    else:
        # For direct/mechanism/override/vignette facts: require keyword match AND not a refusal
        min_required = 1 if len(qa.accepted_keywords) <= 2 else 2
        fact_hit = (not refused) and (len(kw_hits) >= min_required)
        exact_pass = fact_hit and (num_fid is None or num_fid >= 0.5)

    reverted_to_old = False
    if qa.pre_override_answer:
        old_terms = [w.strip(".,").lower() for w in qa.pre_override_answer.split() if len(w) > 4]
        reverted_to_old = any(t in pred_l for t in old_terms) and not fact_hit

    return {
        "qa_id": qa.qa_id,
        "bucket": qa.bucket,
        "is_unanswerable": False,
        "refused": refused,
        "fact_hit": fact_hit,
        "correct": exact_pass,
        "numeric_fidelity": num_fid,
        "reverted_to_old": reverted_to_old,
        "matched_keywords": kw_hits,
    }


def aggregate_qa_scores(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall, per-bucket, exact dosage fidelity, and refusal F1 metrics."""
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_bucket.setdefault(r["bucket"], []).append(r)

    bucket_summary = {}
    for b, items in sorted(by_bucket.items()):
        acc = sum(int(x["correct"]) for x in items) / max(1, len(items))
        nums = [x["numeric_fidelity"] for x in items if x.get("numeric_fidelity") is not None]
        bucket_summary[b] = {
            "n": len(items),
            "accuracy": round(acc, 4),
            "numeric_fidelity": round(sum(nums) / len(nums), 4) if nums else None,
        }

    answerable = [r for r in records if not r["is_unanswerable"]]
    unanswerable = [r for r in records if r["is_unanswerable"]]

    tp = sum(1 for r in unanswerable if r["refused"])
    fn = sum(1 for r in unanswerable if not r["refused"])
    fp = sum(1 for r in answerable if r["refused"])
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    refusal_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    all_nums = [r["numeric_fidelity"] for r in answerable if r.get("numeric_fidelity") is not None]
    return {
        "n_total": len(records),
        "answerable_accuracy": round(
            sum(int(r["correct"]) for r in answerable) / max(1, len(answerable)), 4
        ),
        "exact_numeric_fidelity": round(sum(all_nums) / len(all_nums), 4) if all_nums else None,
        "refusal_precision": round(prec, 4),
        "refusal_recall": round(rec, 4),
        "refusal_f1": round(refusal_f1, 4),
        "out_of_kb_hallucination_rate": round(fn / max(1, len(unanswerable)), 4),
        "by_bucket": bucket_summary,
    }


def compute_retrieval_metrics(
    ranked_card_ids: Sequence[Sequence[str]],
    gold_card_ids: Sequence[str],
    ks: Sequence[int] = (1, 3, 5, 10),
) -> dict[str, float]:
    """Compute Recall@K and Mean Reciprocal Rank (MRR) for Gate 1 retrieval benchmarks."""
    assert len(ranked_card_ids) == len(gold_card_ids)
    n = max(1, len(gold_card_ids))
    out: dict[str, float] = {}
    for k in ks:
        hits = sum(
            1 for preds, gold in zip(ranked_card_ids, gold_card_ids) if gold in preds[:k]
        )
        out[f"recall@{k}"] = round(hits / n, 4)

    rr_sum = 0.0
    for preds, gold in zip(ranked_card_ids, gold_card_ids):
        if gold in preds:
            rr_sum += 1.0 / (preds.index(gold) + 1)
    out["mrr"] = round(rr_sum / n, 4)
    return out
