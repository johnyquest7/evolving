"""Arm 1 Baseline: Hybrid BM25 + Dense Bi-Encoder RAG on MedEvolve-KB.

Provides an apples-to-apples retrieval and end-to-end QA baseline using:
- BM25 lexical search (`rank_bm25`)
- Dense sentence embeddings (`all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`, or `ncbi/MedCPT-Query-Encoder`)
- Reciprocal Rank Fusion (RRF) hybrid scoring
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

import numpy as np

from plato_kblam.dataset_medevolve import MedicalCard


def _tokenize_bm25(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


class BM25Retriever:
    def __init__(self, cards: Sequence[MedicalCard]) -> None:
        from rank_bm25 import BM25Okapi

        self.cards = list(cards)
        self.card_ids = [c.card_id for c in self.cards]
        corpus = [_tokenize_bm25(c.card_text) for c in self.cards]
        self._bm25 = BM25Okapi(corpus)

    def retrieve(self, query: str, top_k: int = 10) -> list[tuple[MedicalCard, float]]:
        scores = self._bm25.get_scores(_tokenize_bm25(query))
        idx = np.argsort(-scores)[:top_k]
        return [(self.cards[int(i)], float(scores[int(i)])) for i in idx]


class DenseRetriever:
    def __init__(
        self,
        cards: Sequence[MedicalCard],
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: Optional[str] = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.cards = list(cards)
        self.model_name = model_name
        self.encoder = SentenceTransformer(model_name, device=device)
        texts = [c.card_text for c in self.cards]
        emb = self.encoder.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        self.card_embs = emb.astype(np.float32)

    def retrieve(self, query: str, top_k: int = 10) -> list[tuple[MedicalCard, float]]:
        q_emb = self.encoder.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        scores = self.card_embs @ q_emb.astype(np.float32)
        idx = np.argsort(-scores)[:top_k]
        return [(self.cards[int(i)], float(scores[int(i)])) for i in idx]


class HybridRAGRetriever:
    """Reciprocal Rank Fusion (RRF) combining BM25 + Dense Bi-Encoder."""

    def __init__(
        self,
        cards: Sequence[MedicalCard],
        dense_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: Optional[str] = None,
        rrf_k: int = 60,
    ) -> None:
        self.cards = list(cards)
        self.card_by_id = {c.card_id: c for c in self.cards}
        self.bm25 = BM25Retriever(self.cards)
        self.dense = DenseRetriever(self.cards, model_name=dense_model_name, device=device)
        self.rrf_k = rrf_k

    def retrieve(self, query: str, top_k: int = 5, pool_k: int = 25) -> list[tuple[MedicalCard, float]]:
        b_res = self.bm25.retrieve(query, top_k=pool_k)
        d_res = self.dense.retrieve(query, top_k=pool_k)
        fused: dict[str, float] = {}
        for rank, (card, _) in enumerate(b_res):
            fused[card.card_id] = fused.get(card.card_id, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        for rank, (card, _) in enumerate(d_res):
            fused[card.card_id] = fused.get(card.card_id, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        ranked = sorted(fused.items(), key=lambda x: -x[1])[:top_k]
        return [(self.card_by_id[cid], score) for cid, score in ranked]


GROUNDED_SYSTEM_INSTRUCTION = (
    "You are a clinical pharmacology assistant. Answer every part of the question completely "
    "and concisely in 1-2 sentences using ONLY the verified medical updates below. "
    "Preserve exact drug names, active ingredients, indications, dosages, and schedules. "
    "Only if the asked medication or answer is completely absent from the updates below, "
    "reply exactly: 'I do not have verified information about this medication in my knowledge base.'"
)


def format_rag_prompt(question: str, retrieved_cards: Sequence[MedicalCard]) -> str:
    """Standard grounded clinical RAG prompt with explicit refusal instruction."""
    ctx = "\n\n".join(c.card_text for c in retrieved_cards)
    return (
        f"{GROUNDED_SYSTEM_INSTRUCTION}\n\n"
        f"Verified Medical Updates:\n{ctx}\n\n"
        f"Question: {question}"
    )
