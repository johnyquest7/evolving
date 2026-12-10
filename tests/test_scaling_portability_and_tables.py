"""Unit tests for Step 2 scaling helpers, Step 4 cross-tokenizer portability, and Step 5 paper tables."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import torch

from plato_kblam.dataset_medevolve import DEFAULT_FDA_JSON, build_medevolve_benchmark
from plato_kblam.models import find_word_end_token_indices, pair_cross_tokenizer_word_states
from plato_kblam.platonic_maxsim import TokenMaxSimIndex, score_platonic_maxsim
from plato_kblam.procrustes import compose_procrustes_chain, fit_procrustes, make_control_map
from plato_kblam.stage2_scaling_bench import (
    _eval_bm25_and_hybrid_at_size,
    _eval_dense_at_size,
    _eval_maxsim_at_size,
    _format_scaling_markdown_table,
)
from plato_kblam.stage4_portability_bench import (
    _default_target_maxsim_layers,
    reconstruct_bridge_tokens_from_stage1_bank,
)


class _MockOffsetTokenizer:
    """Minimal fast-tokenizer mock with customizable subword chunk size and optional <bos>."""

    def __init__(self, chunk_size: int, *, add_bos: bool = True) -> None:
        self.chunk_size = chunk_size
        self.add_bos = add_bos
        self.bos_token_id = 1 if add_bos else None
        self.pad_token_id = 0

    def __call__(self, text: str, *, return_offsets_mapping: bool = False, add_special_tokens: bool = True):
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        if add_special_tokens and self.add_bos:
            ids.append(1)
            offsets.append((0, 0))
        next_id = 10
        for m in re.finditer(r"\S+", text):
            cs, ce = m.start(), m.end()
            pos = cs
            while pos < ce:
                nxt = min(ce, pos + self.chunk_size)
                ids.append(next_id)
                offsets.append((pos, nxt))
                next_id += 1
                pos = nxt
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


def test_token_maxsim_index_fp16_memory_and_accuracy():
    rng = np.random.default_rng(101)
    d = 64
    idx32 = TokenMaxSimIndex(center_by_card_mean=True, storage_dtype=np.float32)
    idx16 = TokenMaxSimIndex(center_by_card_mean=True, storage_dtype=np.float16)

    boilerplate = rng.standard_normal((10, d)).astype(np.float32)
    entities = rng.standard_normal((25, d)).astype(np.float32)
    for i in range(25):
        toks = np.vstack([boilerplate + 0.02 * rng.standard_normal((10, d)), entities[i : i + 1]])
        idx32.add_card(f"c_{i}", toks)
        idx16.add_card(f"c_{i}", toks)

    assert idx32.num_tokens == 25 * 11
    assert idx16.num_tokens == 25 * 11
    assert idx16.memory_bytes() < idx32.memory_bytes() * 0.6

    q = np.vstack([boilerplate[:6], entities[17:18]]).astype(np.float32)
    h32 = idx32.retrieve(q, top_k=3, mode="sharp")
    h16 = idx16.retrieve(q, top_k=3, mode="sharp")
    assert h32[0][0] == "c_17"
    assert h16[0][0] == "c_17"


def test_cross_tokenizer_word_end_alignment_different_subwords():
    text = "Clinically, metformin is classified as a biguanide."
    tok_gemma_like = _MockOffsetTokenizer(chunk_size=3, add_bos=True)
    tok_llama_like = _MockOffsetTokenizer(chunk_size=5, add_bos=False)

    ids_a, widx_a = find_word_end_token_indices(tok_gemma_like, text, exclude_bos=True)
    ids_b, widx_b = find_word_end_token_indices(tok_llama_like, text, exclude_bos=True)

    # Same number of words (7), different total token counts!
    assert len(widx_a) == 7 and len(widx_b) == 7
    assert len(ids_a) != len(ids_b)
    assert all(w is not None and w > 0 for w in widx_a)  # index 0 is <bos>, skipped
    assert all(w is not None and w >= 0 for w in widx_b)

    states_a = torch.arange(len(widx_a) * 4, dtype=torch.float32).reshape(len(widx_a), 4)
    states_b = torch.arange(len(widx_b) * 6, dtype=torch.float32).reshape(len(widx_b), 6)
    va = [True, True, False, True, True, True, True]
    vb = [True, True, True, True, False, True, True]

    pa, pb = pair_cross_tokenizer_word_states(states_a, va, states_b, vb)
    assert pa.shape == (5, 4) and pb.shape == (5, 6)
    assert torch.equal(pa[0], states_a[0])
    assert torch.equal(pa[2], states_a[3])
    assert torch.equal(pb[3], states_b[5])


def test_gate4_bridge_reconstruction_and_chained_maxsim_equivalence():
    rng = np.random.default_rng(2026)
    d_shared, d_a, d_b, d_c = 20, 64, 48, 56
    u_a, _ = np.linalg.qr(rng.standard_normal((d_a, d_shared)))
    u_b, _ = np.linalg.qr(rng.standard_normal((d_b, d_shared)))
    u_c, _ = np.linalg.qr(rng.standard_normal((d_c, d_shared)))

    z_cal = rng.standard_normal((500, d_shared))
    h_a_cal = 1.6 * (z_cal @ u_a.T) + 0.5
    h_b_cal = 0.8 * (z_cal @ u_b.T) - 0.3
    h_c_cal = 1.1 * (z_cal @ u_c.T) + 0.7

    for pca_opt in (d_shared, None):
        map_ab = fit_procrustes(h_a_cal, h_b_cal, pca_dim=pca_opt, scale_mode="norm_match")
        map_bc = fit_procrustes(h_b_cal, h_c_cal, pca_dim=pca_opt, scale_mode="norm_match")
        map_ac_chain = compose_procrustes_chain(map_ab, map_bc)
        ctrl_bc = make_control_map(map_bc, mode="random_orthogonal", seed=7)

        # Build 16 cards with heavy shared boilerplate + 1 unique entity token each
        n_cards = 16
        boiler = rng.standard_normal((12, d_shared))
        ents = rng.standard_normal((n_cards, d_shared))

        raw_donor_cards: list[tuple[str, np.ndarray]] = []
        stage1_bank: dict[str, torch.Tensor] = {}
        target_queries: list[np.ndarray] = []

        for i in range(n_cards):
            z_card = np.vstack([boiler + 0.03 * rng.standard_normal((12, d_shared)), ents[i : i + 1]])
            h_a_card = (1.6 * (z_card @ u_a.T) + 0.5).astype(np.float32)
            raw_donor_cards.append((f"card_{i}", h_a_card))

            # Store exactly how stage1_retrieval_gate.py saves platonic_maxsim_bank.pt
            if map_ab.pca_dim is not None:
                proj = map_ab.donor_pca_to_recipient_pca(map_ab.encode_donor_pca(h_a_card))
            else:
                proj = map_ab.transform(h_a_card) - map_ab.mu_recipient
            stage1_bank[f"card_{i}"] = torch.tensor(proj, dtype=torch.float32)

            z_q = np.vstack([boiler[:10] + 0.03 * rng.standard_normal((10, d_shared)), ents[i : i + 1]])
            target_queries.append((1.1 * (z_q @ u_c.T) + 0.7).astype(np.float32))

        # Reconstruct h_hat_B without donor model and compare against direct A->B->C chain!
        bridge_cards = reconstruct_bridge_tokens_from_stage1_bank(stage1_bank, map_ab)
        for (_, h_a_c), (_, h_b_rec) in zip(raw_donor_cards, bridge_cards):
            via_bridge_then_bc = map_bc.transform(h_b_rec)
            via_direct_chain = map_ac_chain.transform(h_a_c)
            assert np.allclose(via_bridge_then_bc, via_direct_chain, atol=1e-3)

        # Token-Level Chained Platonic MaxSim hits 100% Recall@1 on target C!
        res_chained = score_platonic_maxsim(
            target_queries, bridge_cards, map_bc, modes=("sharp",), top_k=5, center_corpus=True
        )
        r1 = sum(1 for i, r in enumerate(res_chained["sharp"]) if r[0] == f"card_{i}") / n_cards
        assert r1 == 1.0, f"Expected 100% chained MaxSim R@1 for pca={pca_opt}, got {r1}"

        res_ctrl = score_platonic_maxsim(
            target_queries, bridge_cards, ctrl_bc, modes=("sharp",), top_k=5, center_corpus=True
        )
        ctrl_r1 = sum(1 for i, r in enumerate(res_ctrl["sharp"]) if r[0] == f"card_{i}") / n_cards
        assert ctrl_r1 < 0.4

    # Verify default target layer sweep helper for 16-layer Llama-3.2-1B
    assert _default_target_maxsim_layers(12, 16) == [8, 10, 12, 14]


def test_scaling_bench_eval_helpers_with_distractors():
    bench = build_medevolve_benchmark(DEFAULT_FDA_JSON, num_distractors=100, seed=42)
    cards = bench["cards"]
    assert len(cards) > 200
    answerable = [q for q in bench["qas"] if not q.is_unanswerable and q.target_card_id][:30]
    gold_ids = [q.target_card_id for q in answerable if q.target_card_id]

    rng = np.random.default_rng(12)
    d = 32
    card_embs = rng.standard_normal((len(cards), d)).astype(np.float32)
    card_embs /= np.linalg.norm(card_embs, axis=1, keepdims=True) + 1e-12
    q_embs = rng.standard_normal((len(answerable), d)).astype(np.float32)
    q_embs /= np.linalg.norm(q_embs, axis=1, keepdims=True) + 1e-12

    dense_res, dense_ranks = _eval_dense_at_size(
        [c.card_id for c in cards], card_embs, q_embs, answerable, gold_ids, query_encode_ms=5.0, top_k=25
    )
    bm25_res, hybrid_res = _eval_bm25_and_hybrid_at_size(
        cards,
        dense_ranks,
        dense_query_ms=dense_res["total_query_ms_mean"],
        dense_ram_mb=dense_res["index_ram_mb"],
        answerable_qas=answerable,
        gold_ids=gold_ids,
        top_k=10,
    )
    assert bm25_res["metrics"]["overall"]["recall@5"] > 0.7
    assert hybrid_res["index_ram_mb"] > 0.0

    card_toks = [(c.card_id, rng.standard_normal((8, d)).astype(np.float16)) for c in cards]
    q_toks = [rng.standard_normal((5, d)).astype(np.float32) for _ in answerable]
    ms_res = _eval_maxsim_at_size(
        card_toks, q_toks, answerable, gold_ids, query_encode_ms=8.0, storage_dtype=np.float16
    )
    assert ms_res["index_tokens"] == len(cards) * 8
    assert ms_res["index_ram_mb"] > 0.0

    md = _format_scaling_markdown_table(
        {str(len(cards)): {"retrievers": {"bm25": bm25_res, "self_maxsim_l20": ms_res}}}
    )
    assert "| M (Cards) |" in md and "self_maxsim_l20" in md


def test_build_paper_tables_script_end_to_end(tmp_path: Path):
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "build_paper_tables.py"
    spec = importlib.util.spec_from_file_location("build_paper_tables", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    res_dir = tmp_path / "results"
    (res_dir / "stage0_baseline").mkdir(parents=True)
    (res_dir / "stage2_kvbank").mkdir(parents=True)
    (res_dir / "stage2_scaling").mkdir(parents=True)
    (res_dir / "stage4_portability").mkdir(parents=True)

    dummy_metrics = {
        "overall_answerable_accuracy": 0.81,
        "exact_numeric_dosage_accuracy": 0.90,
        "refusal_f1": 0.64,
        "by_bucket": {
            "B1_direct": {"fact_accuracy": 0.85},
            "B1_dosing": {"fact_accuracy": 0.92},
            "B1_mechanism": {"fact_accuracy": 0.78},
            "B2_override": {"fact_accuracy": 0.95},
            "B3_vignette": {"fact_accuracy": 0.60},
        },
    }
    (res_dir / "stage0_baseline" / "stage0_summary.json").write_text(
        json.dumps(
            {
                "established_anchor_baseline_acc": 0.619,
                "arm0_zeroshot": {**dummy_metrics, "overall_answerable_accuracy": 0.011, "mean_latency_sec": 0.20},
                "arm1_hybrid_rag": {**dummy_metrics, "overall_answerable_accuracy": 0.675, "top_k": 3, "mean_latency_sec": 0.26},
            }
        ),
        encoding="utf-8",
    )
    (res_dir / "stage2_kvbank" / "gate2_self_maxsim_full_depth_k1_summary.json").write_text(
        json.dumps(
            {
                "router": "self_maxsim",
                "top_k": 1,
                "adaptive_ratio": 0.0,
                "metrics": dummy_metrics,
                "hot_swap_deletion_reversion_rate": 1.0,
                "established_anchor_acc_after": 0.619,
                "mean_query_latency_sec": 0.19,
            }
        ),
        encoding="utf-8",
    )
    (res_dir / "stage2_scaling" / "scaling_summary.json").write_text(
        json.dumps(
            {
                "ttft_profile": {
                    "arm1_rag_k1_ttft_ms_mean": 45.0,
                    "arm1_rag_k3_ttft_ms_mean": 92.0,
                    "arm6_kvbank_k1_ttft_ms_mean": 24.0,
                    "arm6_kvbank_k3_ttft_ms_mean": 28.0,
                    "speedup_kvbank_k1_vs_rag_k3": 3.83,
                    "speedup_kvbank_k3_vs_rag_k3": 3.29,
                    "kv_bank_mb_per_card": 1.5,
                    "kv_index_ms_per_card": 37.5,
                },
                "scaling_by_m": {
                    "112": {
                        "retrievers": {
                            "bm25": {"metrics": {"overall": {"recall@1": 0.94, "recall@5": 0.99}, "B3_vignette": {"recall@1": 0.56, "recall@5": 0.92}}, "index_ram_mb": 0.2, "search_only_ms_mean": 0.5, "total_query_ms_mean": 0.5},
                            "self_maxsim_l20": {"metrics": {"overall": {"recall@1": 0.95, "recall@5": 0.996}, "B3_vignette": {"recall@1": 0.44, "recall@5": 0.96}}, "index_ram_mb": 14.0, "search_only_ms_mean": 1.2, "total_query_ms_mean": 12.0},
                        }
                    },
                    "1000": {
                        "retrievers": {
                            "bm25": {"metrics": {"overall": {"recall@1": 0.88, "recall@5": 0.95}, "B3_vignette": {"recall@1": 0.48, "recall@5": 0.80}}, "index_ram_mb": 1.8, "search_only_ms_mean": 2.1, "total_query_ms_mean": 2.1},
                            "self_maxsim_l20": {"metrics": {"overall": {"recall@1": 0.91, "recall@5": 0.98}, "B3_vignette": {"recall@1": 0.40, "recall@5": 0.92}}, "index_ram_mb": 120.0, "search_only_ms_mean": 5.5, "total_query_ms_mean": 16.5},
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (res_dir / "stage4_portability" / "gate4_portability_summary.json").write_text(
        json.dumps(
            {
                "zero_retraining_port_time_sec": 18.5,
                "token_level_maxsim_portability": {
                    "chain": "MedGemma-4B(L24) -> Gemma-3-1B(L20) -> Llama-3.2-1B(L12)",
                    "calibration_mode": "cross_tokenizer_word_end",
                    "calibration_pairs": 4820,
                    "best_rank": "full",
                    "target_self_maxsim_sharp": {"overall": {"recall@1": 0.91, "recall@5": 0.98, "mrr": 0.94}, "B2_override": {"recall@5": 1.0}, "B3_vignette": {"recall@1": 0.40, "recall@5": 0.92}},
                    "plato_chained_best_maxsim_sharp": {"overall": {"recall@1": 0.30, "recall@5": 0.55, "mrr": 0.41}, "B2_override": {"recall@5": 0.95}, "B3_vignette": {"recall@1": 0.32, "recall@5": 0.84}},
                    "random_control_maxsim_sharp": {"overall": {"recall@1": 0.01, "recall@5": 0.05, "mrr": 0.02}, "B2_override": {"recall@5": 0.0}, "B3_vignette": {"recall@1": 0.0, "recall@5": 0.0}},
                },
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "paper"
    info = mod.build_paper_tables(res_dir, out_dir)
    assert info["n_arms"] == 3
    assert (out_dir / "paper_tables.md").exists()
    assert (out_dir / "table1_main_arms.tex").exists()
    assert (out_dir / "fig_scaling_curve.png").exists()
    md = (out_dir / "paper_tables.md").read_text(encoding="utf-8")
    assert "Arm 6: KV-Bank (self_maxsim, K=1)" in md
    assert "0.0%" in md  # 0% forgetting drop
    assert "cross_tokenizer_word_end" in md
