"""Step 2: Scaling Curve Benchmark (M = 112 -> 500 -> 1,000 -> 5,000 Distractors).

Evaluates how retrieval accuracy (Overall R@1/R@5/MRR & B3 Indirect Vignettes),
index RAM footprint, per-query routing latency, and end-to-end TTFT latency scale
as the clinical KB grows from 112 real post-cutoff FDA/protocol cards up to 5,000 cards:

  - `bm25`:         Lexical BM25 baseline (external)
  - `dense_minilm`: `all-MiniLM-L6-v2` bi-encoder baseline (external)
  - `hybrid_rrf`:   BM25 + MiniLM Reciprocal Rank Fusion (external)
  - `self_maxsim`:  Gemma-3-1B L20 salience-weighted Token MaxSim (zero external embedder!)
  - `plato_maxsim`: Optional MedGemma-4B L24 -> Gemma-3-1B L20 Platonic MaxSim (zero external embedder!)

Encodes the largest corpus (`M_max`) and queries ONCE, then slices prefixes `[:M]` for
each target size so a full 112 -> 500 -> 1,000 -> 5,000 sweep runs ~4x faster on MPS/CUDA.

Usage:
    # Fast MacBook Pro sweep (BM25 + MiniLM + Hybrid + Self-MaxSim L20 + Arm 6 vs RAG TTFT):
    python -m plato_kblam.stage2_scaling_bench \
        --target-sizes 112 500 1000 5000 \
        --output-dir results/stage2_scaling

    # Include cross-model Plato-MaxSim (MedGemma-4B L24 -> Gemma-3-1B L20):
    python -m plato_kblam.stage2_scaling_bench \
        --target-sizes 112 500 1000 5000 \
        --include-plato \
        --stage1-artifacts artifacts/stage1 \
        --output-dir results/stage2_scaling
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
from tqdm import tqdm

from plato_kblam.dataset_medevolve import DEFAULT_FDA_JSON, MedicalCard, ClinicalQA, build_medevolve_benchmark
from plato_kblam.device import empty_device_cache, resolve_runtime
from plato_kblam.kblam_config import PlatoKBLaMConfig
from plato_kblam.kv_bank import PlatoRoutedKVBank, extract_card_native_kv_blocks
from plato_kblam.metrics import compute_retrieval_metrics
from plato_kblam.models import (
    DEFAULT_DONOR_ID,
    DEFAULT_STUDENT_ID,
    capture_layers_context,
    encode_chat_prompt,
    extract_multi_layer_states,
    get_stop_token_ids,
    get_text_layers,
    load_model_and_tokenizer,
)
from plato_kblam.platonic_maxsim import TokenMaxSimIndex, split_flat_tokens
from plato_kblam.procrustes import ProcrustesMap
from plato_kblam.rag_baseline import BM25Retriever, format_rag_prompt
from plato_kblam.rectangular_attention import active_kb_context, attach_rectangular_attention


def _sync_device(device_type: str) -> None:
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device_type == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()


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


def _estimate_bm25_ram_mb(cards: Sequence[MedicalCard]) -> float:
    # Conservative estimate of tokenized inverted-index + raw card text footprint
    raw_bytes = sum(len(c.card_text.encode("utf-8")) for c in cards)
    return round((raw_bytes * 3.5) / (1024 ** 2), 3)


def _eval_maxsim_at_size(
    card_tokens: Sequence[tuple[str, np.ndarray]],
    query_tokens: Sequence[np.ndarray],
    answerable_qas: Sequence[ClinicalQA],
    gold_ids: Sequence[str],
    *,
    query_encode_ms: float,
    storage_dtype: np.dtype | type = np.float16,
    torch_device: Optional[str] = None,
    top_k: int = 10,
) -> dict:
    """Build a TokenMaxSimIndex over `card_tokens` and measure accuracy, RAM, and search latency."""
    t_idx0 = time.perf_counter()
    idx = TokenMaxSimIndex(
        center_by_card_mean=True,
        storage_dtype=storage_dtype,
        torch_device=torch_device,
    )
    for cid, toks in card_tokens:
        idx.add_card(cid, toks)
    # Trigger packed rebuild inside index-build timer
    _ = idx.num_tokens
    if torch_device:
        _sync_device(torch_device)
    index_build_sec = time.perf_counter() - t_idx0
    ram_mb = idx.memory_bytes() / (1024 ** 2)

    ranks: list[list[str]] = []
    search_ms_list: list[float] = []
    for q_tok in query_tokens:
        t0 = time.perf_counter()
        hits = idx.retrieve(q_tok, top_k=top_k, mode="sharp")
        if torch_device:
            _sync_device(torch_device)
        search_ms_list.append((time.perf_counter() - t0) * 1000.0)
        ranks.append([cid for cid, _ in hits])

    mean_search_ms = float(np.mean(search_ms_list))
    p95_search_ms = float(np.percentile(search_ms_list, 95))
    metrics = _bucket_breakdown(ranks, answerable_qas, gold_ids)
    if torch_device:
        del idx
        empty_device_cache(torch_device)
    return {
        "metrics": metrics,
        "index_build_sec": round(index_build_sec, 4),
        "index_tokens": sum(int(t.shape[0]) for _, t in card_tokens),
        "index_ram_mb": round(ram_mb, 3),
        "search_only_ms_mean": round(mean_search_ms, 3),
        "search_only_ms_p95": round(p95_search_ms, 3),
        "query_encode_ms_mean": round(query_encode_ms, 3),
        "total_query_ms_mean": round(query_encode_ms + mean_search_ms, 3),
    }


def _eval_dense_at_size(
    card_ids: Sequence[str],
    card_embs: np.ndarray,
    query_embs: np.ndarray,
    answerable_qas: Sequence[ClinicalQA],
    gold_ids: Sequence[str],
    *,
    query_encode_ms: float,
    top_k: int = 10,
) -> tuple[dict, list[list[str]]]:
    """Evaluate pre-encoded dense bi-encoder slice `card_embs[:M]`."""
    embs_c = np.ascontiguousarray(card_embs, dtype=np.float32)
    ram_mb = embs_c.nbytes / (1024 ** 2)
    k_eff = min(top_k, len(card_ids))

    ranks: list[list[str]] = []
    search_ms_list: list[float] = []
    for q_emb in query_embs:
        t0 = time.perf_counter()
        scores = embs_c @ q_emb
        top_idx = np.argsort(-scores)[:k_eff]
        search_ms_list.append((time.perf_counter() - t0) * 1000.0)
        ranks.append([card_ids[int(i)] for i in top_idx])

    mean_search_ms = float(np.mean(search_ms_list))
    p95_search_ms = float(np.percentile(search_ms_list, 95))
    metrics = _bucket_breakdown(ranks, answerable_qas, gold_ids)
    res = {
        "metrics": metrics,
        "index_ram_mb": round(ram_mb, 3),
        "search_only_ms_mean": round(mean_search_ms, 3),
        "search_only_ms_p95": round(p95_search_ms, 3),
        "query_encode_ms_mean": round(query_encode_ms, 3),
        "total_query_ms_mean": round(query_encode_ms + mean_search_ms, 3),
    }
    return res, ranks


def _eval_bm25_and_hybrid_at_size(
    cards: Sequence[MedicalCard],
    dense_ranks_pool: Sequence[Sequence[str]],
    dense_query_ms: float,
    dense_ram_mb: float,
    answerable_qas: Sequence[ClinicalQA],
    gold_ids: Sequence[str],
    *,
    top_k: int = 10,
    pool_k: int = 25,
    rrf_k: int = 60,
) -> tuple[dict, dict]:
    """Evaluate BM25 and BM25+Dense Hybrid RRF over `cards`."""
    t_idx0 = time.perf_counter()
    bm25 = BM25Retriever(cards)
    bm25_build_sec = time.perf_counter() - t_idx0
    bm25_ram_mb = _estimate_bm25_ram_mb(cards)

    bm25_ranks: list[list[str]] = []
    hybrid_ranks: list[list[str]] = []
    bm25_ms_list: list[float] = []
    rrf_ms_list: list[float] = []

    for q_idx, qa in enumerate(answerable_qas):
        t0 = time.perf_counter()
        b_hits = bm25.retrieve(qa.question, top_k=pool_k)
        dt_bm25 = (time.perf_counter() - t0) * 1000.0
        bm25_ms_list.append(dt_bm25)
        b_ids = [c.card_id for c, _ in b_hits]
        bm25_ranks.append(b_ids[:top_k])

        t1 = time.perf_counter()
        fused: dict[str, float] = {}
        for r, cid in enumerate(b_ids):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + r + 1)
        for r, cid in enumerate(dense_ranks_pool[q_idx][:pool_k]):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + r + 1)
        ranked = sorted(fused.items(), key=lambda x: -x[1])[:top_k]
        rrf_ms_list.append((time.perf_counter() - t1) * 1000.0)
        hybrid_ranks.append([cid for cid, _ in ranked])

    bm25_mean = float(np.mean(bm25_ms_list))
    bm25_p95 = float(np.percentile(bm25_ms_list, 95))
    rrf_mean = float(np.mean(rrf_ms_list))

    bm25_res = {
        "metrics": _bucket_breakdown(bm25_ranks, answerable_qas, gold_ids),
        "index_build_sec": round(bm25_build_sec, 4),
        "index_ram_mb": bm25_ram_mb,
        "search_only_ms_mean": round(bm25_mean, 3),
        "search_only_ms_p95": round(bm25_p95, 3),
        "total_query_ms_mean": round(bm25_mean, 3),
    }
    hybrid_res = {
        "metrics": _bucket_breakdown(hybrid_ranks, answerable_qas, gold_ids),
        "index_ram_mb": round(bm25_ram_mb + dense_ram_mb, 3),
        "total_query_ms_mean": round(bm25_mean + dense_query_ms + rrf_mean, 3),
    }
    return bm25_res, hybrid_res


def _resolve_plato_pmap(
    stage1_artifacts: Path,
    donor_layer: int,
    routing_layer: int,
    pca_dim: int,
    explicit_pmap: Optional[str] = None,
) -> tuple[ProcrustesMap, str]:
    if explicit_pmap:
        p = Path(explicit_pmap)
        return ProcrustesMap.load(p), p.stem

    ms_bank = stage1_artifacts / "platonic_maxsim_bank.pt"
    if ms_bank.exists():
        blob = torch.load(ms_bank, map_location="cpu", weights_only=False)
        stem = blob.get("pmap_stem")
        if stem and (stage1_artifacts / stem).with_suffix(".npz").exists():
            return ProcrustesMap.load(stage1_artifacts / stem), str(stem)

    for stem in (
        f"procrustes_d{donor_layer}_s{routing_layer}_full",
        f"procrustes_d{donor_layer}_s{routing_layer}_k{pca_dim}",
        f"procrustes_d{donor_layer}_s8_k{pca_dim}",
    ):
        cand = stage1_artifacts / stem
        if cand.with_suffix(".npz").exists():
            return ProcrustesMap.load(cand), stem

    raise FileNotFoundError(
        f"No Procrustes map found in {stage1_artifacts}. Run stage1_retrieval_gate first or pass --plato-pmap."
    )


def _project_donor_tokens_batch(
    donor_tokens_list: Sequence[np.ndarray],
    pmap: ProcrustesMap,
) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for d_toks in donor_tokens_list:
        if pmap.pca_dim is not None:
            z_d = pmap.encode_donor_pca(d_toks)
            z_r = pmap.donor_pca_to_recipient_pca(z_d)
        else:
            z_r = pmap.transform(d_toks) - pmap.mu_recipient
        out.append(z_r.astype(np.float16))
    return out


def _project_student_queries_for_plato(
    student_queries: Sequence[np.ndarray],
    pmap: ProcrustesMap,
) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for q_toks in student_queries:
        if pmap.pca_dim is not None:
            q_r = pmap.encode_recipient_pca(q_toks)
        else:
            q_r = (np.asarray(q_toks, dtype=np.float64) - pmap.mu_recipient).astype(np.float32)
        out.append(q_r)
    return out


@torch.no_grad()
def _profile_ttft_rag_vs_kvbank(
    student_model,
    student_tok,
    cards: Sequence[MedicalCard],
    sample_qas: Sequence[ClinicalQA],
    *,
    device_type: str,
    n_warmup: int = 3,
) -> dict:
    """Measure exact Time-To-First-Token (TTFT, ms) for Arm 1 RAG (K=3) vs Arm 6 KV-Bank (K=1 & K=3)."""
    num_layers = len(get_text_layers(student_model))
    target_layers = list(range(num_layers))
    kb_cfg = PlatoKBLaMConfig(
        base_model_id="profile",
        injection_mode="plato_kv_bank",
        kb_layer_indices=target_layers,
        sep_query_head=False,
    )
    wrappers = attach_rectangular_attention(student_model, kb_cfg, freeze_base=True)

    bank = PlatoRoutedKVBank(procrustes_map=None, target_layers=target_layers)
    prefix_ids = bank.prepare_shared_prefix(student_model, student_tok, wrappers=wrappers)

    # Index only the cards needed for the TTFT sample (gold + 2 extra distractors)
    needed_cards: dict[str, MedicalCard] = {}
    card_by_id = {c.card_id: c for c in cards}
    fallback_cards = list(cards[:5])
    for qa in sample_qas:
        if qa.target_card_id and qa.target_card_id in card_by_id:
            needed_cards[qa.target_card_id] = card_by_id[qa.target_card_id]
    for c in fallback_cards:
        needed_cards[c.card_id] = c

    t_idx0 = time.perf_counter()
    for c in needed_cards.values():
        kvs = extract_card_native_kv_blocks(
            student_model,
            student_tok,
            c.card_text,
            target_layers=target_layers,
            apply_local_rope=False,
            drop_bos=True,
            prefix_ids=prefix_ids,
        )
        bank.add_card(c, None, kvs)
    bank.precompute_k1_caches(student_model, keep_on_device=False)
    _sync_device(device_type)
    kv_index_ms = (time.perf_counter() - t_idx0) * 1000.0 / max(1, len(needed_cards))

    # Measure mean bytes per card KV block
    first_entry = next(iter(bank._entries.values()))
    kv_bytes_per_card = sum(
        int(k.nbytes + v.nbytes) for k, v in first_entry.layer_kvs.values()
    )

    device = next(student_model.parameters()).device
    assert bank._rest_template is not None
    import transformers as _tf

    tf_major = int(str(getattr(_tf, "__version__", "4")).split(".")[0])
    cache_arg_name = "cache" if tf_major >= 5 else "past_key_values"

    rag_k1_ms, rag_k3_ms, kv_k1_ms, kv_k3_ms = [], [], [], []
    kv_k1_stitch_ms, kv_k3_stitch_ms = [], []
    all_needed_list = list(needed_cards.values())

    for i, qa in enumerate(sample_qas):
        gold = card_by_id.get(qa.target_card_id or "", all_needed_list[0])
        others = [c for c in all_needed_list if c.card_id != gold.card_id][:2]
        k1_cards = [gold]
        k3_cards = others + [gold]

        # Pre-tokenize identically outside the forward TTFT timer for both RAG and KV-Bank
        enc1 = encode_chat_prompt(student_tok, format_rag_prompt(qa.question, k1_cards), device=device)
        enc3 = encode_chat_prompt(student_tok, format_rag_prompt(qa.question, k3_cards), device=device)
        suffix_str = bank._rest_template.replace("<<<PLATO_KB_QUESTION>>>", qa.question)
        q_ids = torch.tensor(
            [student_tok.encode(suffix_str, add_special_tokens=False)],
            dtype=torch.long,
            device=device,
        )

        # Arm 1 RAG K=1 TTFT (full prompt prefill -> first token logits)
        _sync_device(device_type)
        t0 = time.perf_counter()
        with active_kb_context(wrappers, None):
            out = student_model(
                input_ids=enc1["input_ids"],
                attention_mask=enc1["attention_mask"],
                use_cache=True,
            )
            _ = out.logits[0, -1, :].argmax(dim=-1)
        _sync_device(device_type)
        dt_rag1 = (time.perf_counter() - t0) * 1000.0

        # Arm 1 RAG K=3 TTFT (full 3-card prompt prefill -> first token logits)
        _sync_device(device_type)
        t0 = time.perf_counter()
        with active_kb_context(wrappers, None):
            out = student_model(
                input_ids=enc3["input_ids"],
                attention_mask=enc3["attention_mask"],
                use_cache=True,
            )
            _ = out.logits[0, -1, :].argmax(dim=-1)
        _sync_device(device_type)
        dt_rag3 = (time.perf_counter() - t0) * 1000.0

        # Arm 6 KV-Bank K=1 TTFT (1-shot cache stitch + question-suffix prefill -> first token logits)
        _sync_device(device_type)
        t0 = time.perf_counter()
        cache1, p_len1 = bank.assemble_native_kv_cache([gold.card_id], student_model)
        _sync_device(device_type)
        t_st1 = time.perf_counter()
        mask1 = torch.ones((1, p_len1 + q_ids.shape[1]), dtype=torch.long, device=device)
        with active_kb_context(wrappers, None):
            out = student_model(
                input_ids=q_ids,
                attention_mask=mask1,
                use_cache=True,
                **{cache_arg_name: cache1},
            )
            _ = out.logits[0, -1, :].argmax(dim=-1)
        _sync_device(device_type)
        dt_kv1 = (time.perf_counter() - t0) * 1000.0
        dt_st1 = (t_st1 - t0) * 1000.0

        # Arm 6 KV-Bank K=3 TTFT (batched-RoPE cache stitch + question-suffix prefill -> first token logits)
        _sync_device(device_type)
        t0 = time.perf_counter()
        cache3, p_len3 = bank.assemble_native_kv_cache([c.card_id for c in k3_cards], student_model)
        _sync_device(device_type)
        t_st3 = time.perf_counter()
        mask3 = torch.ones((1, p_len3 + q_ids.shape[1]), dtype=torch.long, device=device)
        with active_kb_context(wrappers, None):
            out = student_model(
                input_ids=q_ids,
                attention_mask=mask3,
                use_cache=True,
                **{cache_arg_name: cache3},
            )
            _ = out.logits[0, -1, :].argmax(dim=-1)
        _sync_device(device_type)
        dt_kv3 = (time.perf_counter() - t0) * 1000.0
        dt_st3 = (t_st3 - t0) * 1000.0

        if i >= n_warmup:
            rag_k1_ms.append(dt_rag1)
            rag_k3_ms.append(dt_rag3)
            kv_k1_ms.append(dt_kv1)
            kv_k3_ms.append(dt_kv3)
            kv_k1_stitch_ms.append(dt_st1)
            kv_k3_stitch_ms.append(dt_st3)

    return {
        "n_measured_queries": len(rag_k3_ms),
        "kv_index_ms_per_card": round(kv_index_ms, 2),
        "kv_bank_mb_per_card": round(kv_bytes_per_card / (1024 ** 2), 4),
        "arm1_rag_k1_ttft_ms_mean": round(float(np.mean(rag_k1_ms)), 2) if rag_k1_ms else None,
        "arm1_rag_k3_ttft_ms_mean": round(float(np.mean(rag_k3_ms)), 2) if rag_k3_ms else None,
        "arm6_kvbank_k1_ttft_ms_mean": round(float(np.mean(kv_k1_ms)), 2) if kv_k1_ms else None,
        "arm6_kvbank_k1_stitch_ms_mean": round(float(np.mean(kv_k1_stitch_ms)), 2) if kv_k1_stitch_ms else None,
        "arm6_kvbank_k3_ttft_ms_mean": round(float(np.mean(kv_k3_ms)), 2) if kv_k3_ms else None,
        "arm6_kvbank_k3_stitch_ms_mean": round(float(np.mean(kv_k3_stitch_ms)), 2) if kv_k3_stitch_ms else None,
        "speedup_kvbank_k1_vs_rag_k3": (
            round(float(np.mean(rag_k3_ms) / max(1e-6, np.mean(kv_k1_ms))), 2)
            if rag_k3_ms and kv_k1_ms
            else None
        ),
        "speedup_kvbank_k3_vs_rag_k3": (
            round(float(np.mean(rag_k3_ms) / max(1e-6, np.mean(kv_k3_ms))), 2)
            if rag_k3_ms and kv_k3_ms
            else None
        ),
    }


def _format_scaling_markdown_table(scaling_by_m: dict[str, dict]) -> str:
    lines = [
        "| M (Cards) | Retriever | Overall R@1 | Overall R@5 | Overall MRR | B3 Vig R@1 | B3 Vig R@5 | RAM (MB) | Search (ms) | Total Query (ms) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m_str, entry in scaling_by_m.items():
        for name, r in entry["retrievers"].items():
            ov = r["metrics"]["overall"]
            b3 = r["metrics"].get("B3_vignette", {})
            search_ms = r.get("search_only_ms_mean", "—")
            lines.append(
                f"| {m_str} | `{name}` | {ov['recall@1']*100:.1f}% | {ov['recall@5']*100:.1f}% | "
                f"{ov['mrr']:.3f} | {b3.get('recall@1', 0.0)*100:.1f}% | {b3.get('recall@5', 0.0)*100:.1f}% | "
                f"{r['index_ram_mb']:.2f} | {search_ms} | {r['total_query_ms_mean']:.2f} |"
            )
    return "\n".join(lines)


def run_scaling_bench(
    target_sizes: Sequence[int] = (112, 500, 1000, 5000),
    student_id: str = DEFAULT_STUDENT_ID,
    donor_id: str = DEFAULT_DONOR_ID,
    routing_layer: int = 20,
    donor_layer: int = 24,
    pca_dim: int = 256,
    include_plato: bool = False,
    stage1_artifacts: str | Path = "artifacts/stage1",
    plato_pmap: Optional[str] = None,
    dense_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    fda_json: str | Path = DEFAULT_FDA_JSON,
    output_dir: str | Path = "results/stage2_scaling",
    batch_size: int = 16,
    profile_ttft: bool = True,
    ttft_queries: int = 20,
    device_pref: str = "auto",
    hf_token: Optional[str] = None,
) -> dict:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    profile = resolve_runtime(device_pref)  # type: ignore[arg-type]

    # Build max-size corpus ONCE so every smaller M is an exact prefix slice!
    base_bench = build_medevolve_benchmark(fda_json, num_distractors=0, seed=42)
    n_base = len(base_bench["cards"])
    sorted_sizes = sorted({max(n_base, int(m)) for m in target_sizes})
    max_m = sorted_sizes[-1]
    max_distractors = max(0, max_m - n_base)

    full_bench = build_medevolve_benchmark(fda_json, num_distractors=max_distractors, seed=42)
    all_cards = full_bench["cards"][:max_m]
    all_card_ids = [c.card_id for c in all_cards]
    all_card_texts = [c.card_text for c in all_cards]
    answerable_qas = [q for q in full_bench["qas"] if not q.is_unanswerable and q.target_card_id]
    gold_ids = [q.target_card_id for q in answerable_qas if q.target_card_id]
    query_texts = [q.question for q in answerable_qas]

    print(
        f"[Scaling] Hardware={profile.hardware_name} | target_sizes={sorted_sizes} "
        f"(base={n_base}, max_distractors={max_distractors}) | queries={len(answerable_qas)}"
    )

    # 1. Pre-encode Dense Bi-Encoder (`all-MiniLM-L6-v2`) ONCE for all M_max cards + queries
    from sentence_transformers import SentenceTransformer

    print(f"[Scaling] Encoding {len(all_cards)} cards + {len(query_texts)} queries with {dense_model}...")
    st_model = SentenceTransformer(dense_model, device="cpu")
    t0 = time.perf_counter()
    dense_card_embs = st_model.encode(
        all_card_texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True
    ).astype(np.float32)
    dense_encode_cards_sec = time.perf_counter() - t0
    dense_query_embs = st_model.encode(
        query_texts, normalize_embeddings=True, convert_to_numpy=True
    ).astype(np.float32)

    # Measure realistic single-query MiniLM encoding latency (after 3 warmup queries)
    dense_q_lat = []
    for i, q_txt in enumerate(query_texts[: min(30, len(query_texts))]):
        tq = time.perf_counter()
        _ = st_model.encode([q_txt], normalize_embeddings=True, convert_to_numpy=True)
        if i >= 3:
            dense_q_lat.append((time.perf_counter() - tq) * 1000.0)
    dense_query_encode_ms = float(np.mean(dense_q_lat)) if dense_q_lat else 0.0
    del st_model

    # 2. Pre-encode Student (`Gemma-3-1B-IT` L20) ONCE for all M_max cards + queries + TTFT probe
    print(f"[Scaling] Loading student {student_id} (routing layer L{routing_layer})...")
    student_model, student_tok = load_model_and_tokenizer(student_id, profile=profile, hf_token=hf_token)
    eff_layer = min(routing_layer, len(get_text_layers(student_model)) - 1)

    print(f"[Scaling] Extracting student L{eff_layer} tokens for {len(all_cards)} cards (fp16)...")
    t_s0 = time.perf_counter()
    student_card_tokens: list[tuple[str, np.ndarray]] = []
    chunk_size = max(batch_size * 8, 128)
    for start in tqdm(range(0, len(all_cards), chunk_size), desc=f"Student L{eff_layer} cards"):
        chunk_cards = all_cards[start : start + chunk_size]
        ext = extract_multi_layer_states(
            student_model,
            student_tok,
            [c.card_text for c in chunk_cards],
            [eff_layer],
            batch_size=batch_size,
            exclude_bos=True,
            return_token_states=True,
        )
        toks_list = split_flat_tokens(ext["tokens"][eff_layer].numpy(), ext["token_counts"])
        for c, t_mat in zip(chunk_cards, toks_list):
            student_card_tokens.append((c.card_id, t_mat.astype(np.float16)))
    student_encode_cards_sec = time.perf_counter() - t_s0

    s_q_ext = extract_multi_layer_states(
        student_model,
        student_tok,
        query_texts,
        [eff_layer],
        batch_size=batch_size,
        exclude_bos=True,
        return_token_states=True,
    )
    student_query_tokens = split_flat_tokens(s_q_ext["tokens"][eff_layer].numpy(), s_q_ext["token_counts"])

    # Time single-query student L20 forward pass (for honest online routing latency)
    dev = next(student_model.parameters()).device
    s_q_lat = []
    with torch.no_grad():
        for i, q_txt in enumerate(query_texts[: min(28, len(query_texts))]):
            q_enc = student_tok(q_txt, return_tensors="pt", add_special_tokens=True).to(dev)
            store: dict[int, torch.Tensor] = {}
            _sync_device(profile.device_type)
            tq = time.perf_counter()
            with capture_layers_context(student_model, [eff_layer], store, detach=True):
                student_model(input_ids=q_enc["input_ids"], attention_mask=q_enc["attention_mask"], use_cache=False)
            _sync_device(profile.device_type)
            if i >= 3:
                s_q_lat.append((time.perf_counter() - tq) * 1000.0)
    student_query_encode_ms = float(np.mean(s_q_lat)) if s_q_lat else 0.0

    # Optional TTFT comparison: Arm 1 RAG (K=1, K=3) vs Arm 6 Shared-Prefix KV-Bank (K=1, K=3)
    ttft_profile: Optional[dict] = None
    if profile_ttft:
        n_ttft = min(len(answerable_qas), max(4, ttft_queries + 3))
        print(f"[Scaling] Profiling Arm 1 RAG vs Arm 6 KV-Bank TTFT ({n_ttft - 3} queries + 3 warmup)...")
        ttft_profile = _profile_ttft_rag_vs_kvbank(
            student_model,
            student_tok,
            all_cards[:n_base],
            answerable_qas[:n_ttft],
            device_type=profile.device_type,
            n_warmup=3,
        )

    del student_model
    empty_device_cache(profile.device_type)

    # 3. Optional Donor (`MedGemma-4B` L24) -> Platonic MaxSim projection for all M_max cards
    plato_card_tokens: Optional[list[tuple[str, np.ndarray]]] = None
    plato_query_tokens: Optional[list[np.ndarray]] = None
    plato_pmap_stem: Optional[str] = None
    if include_plato:
        pmap, plato_pmap_stem = _resolve_plato_pmap(
            Path(stage1_artifacts), donor_layer, eff_layer, pca_dim, explicit_pmap=plato_pmap
        )
        print(f"[Scaling] Loading donor {donor_id} (L{donor_layer}) for Plato-MaxSim ({plato_pmap_stem})...")
        donor_model, donor_tok = load_model_and_tokenizer(donor_id, profile=profile, hf_token=hf_token)
        plato_card_tokens = []
        d_batch = max(4, batch_size // 2)
        d_chunk = max(d_batch * 8, 64)
        for start in tqdm(range(0, len(all_cards), d_chunk), desc=f"Donor L{donor_layer} -> Plato"):
            chunk_cards = all_cards[start : start + d_chunk]
            ext_d = extract_multi_layer_states(
                donor_model,
                donor_tok,
                [c.card_text for c in chunk_cards],
                [donor_layer],
                batch_size=d_batch,
                exclude_bos=True,
                return_token_states=True,
            )
            d_toks = split_flat_tokens(ext_d["tokens"][donor_layer].numpy(), ext_d["token_counts"])
            proj_toks = _project_donor_tokens_batch(d_toks, pmap)
            for c, p_mat in zip(chunk_cards, proj_toks):
                plato_card_tokens.append((c.card_id, p_mat))
        del donor_model
        empty_device_cache(profile.device_type)
        plato_query_tokens = _project_student_queries_for_plato(student_query_tokens, pmap)

    # 4. Sweep across all target sizes M in sorted_sizes
    maxsim_torch_dev = profile.device_type if profile.device_type in ("mps", "cuda") else None
    scaling_by_m: dict[str, dict] = {}
    for m in sorted_sizes:
        print(f"\n[Scaling] === Evaluating M = {m} cards ({m - n_base} distractors) ===")
        cards_m = all_cards[:m]
        cids_m = all_card_ids[:m]

        dense_res, dense_ranks_pool = _eval_dense_at_size(
            cids_m,
            dense_card_embs[:m],
            dense_query_embs,
            answerable_qas,
            gold_ids,
            query_encode_ms=dense_query_encode_ms,
            top_k=25,
        )
        bm25_res, hybrid_res = _eval_bm25_and_hybrid_at_size(
            cards_m,
            dense_ranks_pool,
            dense_query_ms=dense_res["total_query_ms_mean"],
            dense_ram_mb=dense_res["index_ram_mb"],
            answerable_qas=answerable_qas,
            gold_ids=gold_ids,
            top_k=10,
            pool_k=25,
        )
        self_ms_res = _eval_maxsim_at_size(
            student_card_tokens[:m],
            student_query_tokens,
            answerable_qas,
            gold_ids,
            query_encode_ms=student_query_encode_ms,
            storage_dtype=np.float16,
            torch_device=maxsim_torch_dev,
            top_k=10,
        )

        retrievers_m: dict[str, dict] = {
            "bm25": bm25_res,
            "dense_minilm": dense_res,
            "hybrid_rrf": hybrid_res,
            f"self_maxsim_l{eff_layer}": self_ms_res,
        }
        if plato_card_tokens is not None and plato_query_tokens is not None:
            plato_ms_res = _eval_maxsim_at_size(
                plato_card_tokens[:m],
                plato_query_tokens,
                answerable_qas,
                gold_ids,
                query_encode_ms=student_query_encode_ms,
                storage_dtype=np.float16,
                torch_device=maxsim_torch_dev,
                top_k=10,
            )
            retrievers_m[f"plato_maxsim_l{eff_layer}"] = plato_ms_res

        kv_bank_est_mb = (
            round(m * ttft_profile["kv_bank_mb_per_card"], 2)
            if ttft_profile and ttft_profile.get("kv_bank_mb_per_card") is not None
            else None
        )
        scaling_by_m[str(m)] = {
            "num_cards": m,
            "num_distractors": m - n_base,
            "kv_bank_full_ram_mb_est": kv_bank_est_mb,
            "retrievers": retrievers_m,
        }

    md_table = _format_scaling_markdown_table(scaling_by_m)
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": profile.hardware_name,
        "student_id": student_id,
        "routing_layer": eff_layer,
        "donor_id": donor_id if include_plato else None,
        "donor_layer": donor_layer if include_plato else None,
        "plato_pmap_stem": plato_pmap_stem,
        "dense_model": dense_model,
        "base_cards": n_base,
        "target_sizes": sorted_sizes,
        "num_queries": len(answerable_qas),
        "encode_all_cards_sec": {
            "dense_minilm": round(dense_encode_cards_sec, 2),
            f"self_maxsim_l{eff_layer}": round(student_encode_cards_sec, 2),
        },
        "ttft_profile": ttft_profile,
        "scaling_by_m": scaling_by_m,
    }

    (out_dir / "scaling_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "scaling_table.md").write_text(md_table + "\n", encoding="utf-8")
    print("\n" + md_table)
    if ttft_profile:
        print(f"\n[Scaling] TTFT Profile: {json.dumps(ttft_profile, indent=2)}")
    print(f"\n[Scaling] Saved -> {out_dir / 'scaling_summary.json'}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Step 2: Scaling Curve Benchmark (M = 112 -> 500 -> 1,000 -> 5,000)")
    p.add_argument("--target-sizes", type=int, nargs="+", default=[112, 500, 1000, 5000])
    p.add_argument("--student-id", default=DEFAULT_STUDENT_ID)
    p.add_argument("--donor-id", default=DEFAULT_DONOR_ID)
    p.add_argument("--routing-layer", type=int, default=20)
    p.add_argument("--donor-layer", type=int, default=24)
    p.add_argument("--pca-dim", type=int, default=256)
    p.add_argument("--include-plato", action="store_true", help="Also sweep cross-model Plato-MaxSim via donor model.")
    p.add_argument("--stage1-artifacts", default="artifacts/stage1")
    p.add_argument("--plato-pmap", default=None, help="Optional explicit path stem to a saved ProcrustesMap.")
    p.add_argument("--dense-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--fda-json", default=str(DEFAULT_FDA_JSON))
    p.add_argument("--output-dir", default="results/stage2_scaling")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--skip-ttft", action="store_true", help="Skip Arm 1 RAG vs Arm 6 KV-Bank TTFT profiling.")
    p.add_argument("--ttft-queries", type=int, default=20)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    args = p.parse_args()
    run_scaling_bench(
        target_sizes=args.target_sizes,
        student_id=args.student_id,
        donor_id=args.donor_id,
        routing_layer=args.routing_layer,
        donor_layer=args.donor_layer,
        pca_dim=args.pca_dim,
        include_plato=args.include_plato,
        stage1_artifacts=args.stage1_artifacts,
        plato_pmap=args.plato_pmap,
        dense_model=args.dense_model,
        fda_json=args.fda_json,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        profile_ttft=not args.skip_ttft,
        ttft_queries=args.ttft_queries,
        device_pref=args.device,
    )


if __name__ == "__main__":
    main()
