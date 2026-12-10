"""Token-Level Platonic Late Interaction (ColBERT-style MaxSim in Procrustes Platonic Space).

Why this exists:
  Single-vector mean-pooling of causal LLM residual streams blurs rare clinical entity and
  mechanism tokens (e.g., "Journavx", "NaV1.8", "bronchiectasis") across 10-40 boilerplate
  question/template tokens—limiting even same-model `MedGemma-4B L24` mean-pooling to ~53% R@5.

  Because Orthogonal Procrustes in Gate 1 is calibrated at the *token* level (N ~ 6,600+ paired
  non-BOS tokens, reaching 0.76 held-out cosine at depth-matched L24 -> L16/L20), matching
  query tokens to card tokens directly via MaxSim operates at the exact granularity of the
  Procrustes map—with zero external retriever and zero training.

Scoring modes (all 100% unsupervised, pure Platonic geometry):
  - `mean`:   Classic ColBERT MaxSim: mean_i max_j <q_i, k_{c,j}>
  - `margin`: Background-subtracted MaxSim: mean_i max(0, s_{i,c} - mean_c'(s_{i,c'}))
  - `sharp`:  Salience-weighted squared margin: mean_i max(0, s_{i,c} - mean_c'(s_{i,c'}))^2
              (automatically suppresses boilerplate tokens that match every card equally, while
              amplifying discriminative entity/mechanism/symptom token matches).
"""

from __future__ import annotations

from typing import Literal, Optional, Sequence

import numpy as np

from plato_kblam.procrustes import ProcrustesMap

MaxSimMode = Literal["mean", "margin", "sharp"]


def _l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12)


def split_flat_tokens(flat_tokens: np.ndarray, token_counts: Sequence[int]) -> list[np.ndarray]:
    """Slice a flat `(Total_tokens, d)` array into per-sequence `(T_i, d)` token matrices."""
    out: list[np.ndarray] = []
    pos = 0
    for cnt in token_counts:
        c = int(cnt)
        out.append(flat_tokens[pos : pos + c])
        pos += c
    if pos != flat_tokens.shape[0]:
        raise ValueError(f"Token count sum {pos} != flat_tokens rows {flat_tokens.shape[0]}.")
    return out


def merge_card_view_tokens(
    view_token_list: Sequence[np.ndarray],
    view_slices: Sequence[tuple[str, int, int]],
) -> list[tuple[str, np.ndarray]]:
    """Concatenate token matrices across views belonging to each card_id."""
    merged: list[tuple[str, np.ndarray]] = []
    for cid, start, end in view_slices:
        parts = [view_token_list[i] for i in range(start, end) if view_token_list[i].shape[0] > 0]
        if not parts:
            raise ValueError(f"Card {cid} has zero non-BOS tokens.")
        merged.append((cid, np.concatenate(parts, axis=0)))
    return merged


def score_token_maxsim(
    query_token_list: Sequence[np.ndarray],
    card_token_list: Sequence[tuple[str, np.ndarray]],
    *,
    modes: Sequence[MaxSimMode] = ("mean", "margin", "sharp"),
    top_k: int = 10,
    center_corpus: bool = True,
) -> dict[str, list[list[str]]]:
    """Vectorized ColBERT-style MaxSim ranking across all requested scoring modes in one pass.

    Uses `np.maximum.reduceat` over a packed `(N_total_card_tokens, d)` matrix so all 274 queries
    against 112+ cards run in < 0.5 seconds on CPU.
    """
    card_ids = [cid for cid, _ in card_token_list]
    card_counts = [int(toks.shape[0]) for _, toks in card_token_list]
    if any(c <= 0 for c in card_counts):
        raise ValueError("Every card must have at least 1 token for MaxSim scoring.")

    all_card_toks = np.concatenate([np.asarray(t, dtype=np.float32) for _, t in card_token_list], axis=0)
    all_query_toks = np.concatenate([np.asarray(q, dtype=np.float32) for q in query_token_list], axis=0)

    if center_corpus:
        all_card_toks = all_card_toks - all_card_toks.mean(axis=0, keepdims=True)
        q_mean = all_query_toks.mean(axis=0, keepdims=True)
    else:
        q_mean = None

    card_norm = _l2_normalize_rows(all_card_toks)  # (N_card_toks, d)
    card_starts = np.zeros(len(card_counts), dtype=np.int64)
    if len(card_counts) > 1:
        card_starts[1:] = np.cumsum(card_counts[:-1])

    k_eff = min(top_k, len(card_ids))
    ranked_by_mode: dict[str, list[list[str]]] = {m: [] for m in modes}

    for q_raw in query_token_list:
        q_arr = np.asarray(q_raw, dtype=np.float32)
        if q_mean is not None:
            q_arr = q_arr - q_mean
        q_norm = _l2_normalize_rows(q_arr)  # (T_q, d)

        # (T_q, N_card_toks) -> reduce max per card -> (T_q, M_cards)
        tok_sim = q_norm @ card_norm.T
        s_card = np.maximum.reduceat(tok_sim, card_starts, axis=1)  # (T_q, M_cards)

        margin = None
        for m in modes:
            if m == "mean":
                card_scores = s_card.mean(axis=0)
            else:
                if margin is None:
                    margin = np.maximum(0.0, s_card - s_card.mean(axis=1, keepdims=True))
                if m == "margin":
                    card_scores = margin.mean(axis=0)
                elif m == "sharp":
                    card_scores = (margin ** 2).mean(axis=0)
                else:
                    raise ValueError(f"Unknown MaxSim mode: {m}")

            top_idx = np.argsort(-card_scores)[:k_eff]
            ranked_by_mode[m].append([card_ids[int(idx)] for idx in top_idx])

    return ranked_by_mode


def score_platonic_maxsim(
    query_student_tokens: Sequence[np.ndarray],
    card_donor_tokens: Sequence[tuple[str, np.ndarray]],
    pmap: ProcrustesMap,
    *,
    modes: Sequence[MaxSimMode] = ("mean", "margin", "sharp"),
    top_k: int = 10,
    center_corpus: bool = True,
) -> dict[str, list[list[str]]]:
    """Project donor card tokens and student query tokens into Platonic space and run MaxSim."""
    proj_cards: list[tuple[str, np.ndarray]] = []
    for cid, d_toks in card_donor_tokens:
        if pmap.pca_dim is not None:
            z_d = pmap.encode_donor_pca(d_toks)
            z_r = pmap.donor_pca_to_recipient_pca(z_d)
        else:
            z_r = pmap.transform(d_toks) - pmap.mu_recipient
        proj_cards.append((cid, z_r.astype(np.float32)))

    proj_queries: list[np.ndarray] = []
    for s_toks in query_student_tokens:
        if pmap.pca_dim is not None:
            q_r = pmap.encode_recipient_pca(s_toks)
        else:
            q_r = (np.asarray(s_toks, dtype=np.float64) - pmap.mu_recipient).astype(np.float32)
        proj_queries.append(q_r)

    return score_token_maxsim(
        proj_queries,
        proj_cards,
        modes=modes,
        top_k=top_k,
        center_corpus=center_corpus,
    )


class TokenMaxSimIndex:
    """Fast online single-query Token-Level MaxSim index with O(1) add/delete.

    Centers both card tokens and incoming single-query tokens by the corpus token mean `mu_card`
    (removing decoder-only residual-stream anisotropy without requiring a batch of queries).
    Supports both:
      - `self_maxsim`: Gemma-3-1B L20 card tokens vs L20 query tokens (zero external retriever!)
      - `plato_maxsim`: Procrustes-mapped MedGemma-4B L24 card tokens vs Gemma-3-1B L20 query tokens
    """

    def __init__(
        self,
        *,
        center_by_card_mean: bool = True,
        storage_dtype: np.dtype | type = np.float32,
        torch_device: Optional[str] = None,
    ) -> None:
        self.center_by_card_mean = center_by_card_mean
        self.storage_dtype = np.dtype(storage_dtype)
        self.torch_device = torch_device
        self._card_tokens: dict[str, np.ndarray] = {}
        self._dirty: bool = True
        self._card_ids: list[str] = []
        self._card_starts: Optional[np.ndarray] = None
        self._card_norm: Optional[np.ndarray] = None
        self._card_norm_t = None
        self._mu_card: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self._card_tokens)

    @property
    def num_tokens(self) -> int:
        """Total number of indexed non-BOS tokens across all active cards."""
        if self._dirty:
            self._rebuild()
        return int(self._card_norm.shape[0]) if self._card_norm is not None else 0

    def memory_bytes(self) -> int:
        """Exact RAM footprint (bytes) of the packed normalized index arrays."""
        if self._dirty:
            self._rebuild()
        total = 0
        if self._card_norm is not None:
            total += int(self._card_norm.nbytes)
        if self._card_starts is not None:
            total += int(self._card_starts.nbytes)
        if self._mu_card is not None:
            total += int(self._mu_card.nbytes)
        return total

    def add_card(self, card_id: str, tokens: np.ndarray) -> None:
        arr = np.asarray(tokens, dtype=self.storage_dtype)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D token matrix for {card_id}, got {arr.shape}.")
        self._card_tokens[card_id] = arr
        self._dirty = True

    def delete_card(self, card_id: str) -> bool:
        removed = self._card_tokens.pop(card_id, None) is not None
        if removed:
            self._dirty = True
        return removed

    def _rebuild(self) -> None:
        if not self._card_tokens:
            self._card_ids = []
            self._card_starts = None
            self._card_norm = None
            self._card_norm_t = None
            self._mu_card = None
            self._dirty = False
            return

        self._card_ids = list(self._card_tokens.keys())
        counts = [int(self._card_tokens[cid].shape[0]) for cid in self._card_ids]
        packed = np.concatenate(
            [self._card_tokens[cid].astype(np.float32, copy=False) for cid in self._card_ids],
            axis=0,
        )

        if self.center_by_card_mean:
            self._mu_card = packed.mean(axis=0, keepdims=True).astype(np.float32)
            packed = packed - self._mu_card
        else:
            self._mu_card = None

        normed = _l2_normalize_rows(packed)
        self._card_norm = normed.astype(self.storage_dtype, copy=False)
        self._card_norm_t = None
        if self.torch_device is not None:
            import torch

            self._card_norm_t = torch.from_numpy(self._card_norm).to(device=self.torch_device)
        starts = np.zeros(len(counts), dtype=np.int64)
        if len(counts) > 1:
            starts[1:] = np.cumsum(counts[:-1])
        self._card_starts = starts
        self._dirty = False

    def retrieve(
        self,
        query_tokens: np.ndarray,
        *,
        top_k: int = 3,
        mode: MaxSimMode = "sharp",
    ) -> list[tuple[str, float]]:
        """Retrieve `(card_id, score)` top-K matches for a single query `(T_q, d)` in < 2 ms."""
        if self._dirty:
            self._rebuild()
        if self._card_norm is None or self._card_starts is None or not self._card_ids:
            return []

        q_arr = np.asarray(query_tokens, dtype=np.float32)
        if q_arr.ndim == 1:
            q_arr = q_arr[None, :]
        if self._mu_card is not None:
            q_arr = q_arr - self._mu_card
        q_norm = _l2_normalize_rows(q_arr)

        if self._card_norm_t is not None:
            import torch

            with torch.no_grad():
                q_t = torch.from_numpy(q_norm).to(
                    device=self._card_norm_t.device, dtype=self._card_norm_t.dtype
                )
                tok_sim = torch.matmul(q_t, self._card_norm_t.T).float().cpu().numpy()
        elif self._card_norm.dtype != np.float32:
            # Never run NumPy float16 @ float16 (no BLAS kernel -> ~80x slower scalar loop!);
            # cast chunks to float32 to invoke Accelerate/OpenBLAS sgemm while keeping fp16 RAM.
            n_tok = self._card_norm.shape[0]
            tok_sim = np.empty((q_norm.shape[0], n_tok), dtype=np.float32)
            chunk = 32768
            for s in range(0, n_tok, chunk):
                e = min(n_tok, s + chunk)
                tok_sim[:, s:e] = q_norm @ self._card_norm[s:e].astype(np.float32).T
        else:
            tok_sim = q_norm @ self._card_norm.T
        s_card = np.maximum.reduceat(tok_sim, self._card_starts, axis=1)  # (T_q, M_cards)

        if mode == "mean":
            scores = s_card.mean(axis=0)
        else:
            margin = np.maximum(0.0, s_card - s_card.mean(axis=1, keepdims=True))
            if mode == "margin":
                scores = margin.mean(axis=0)
            elif mode == "sharp":
                scores = (margin ** 2).mean(axis=0)
            else:
                raise ValueError(f"Unknown MaxSim mode: {mode}")

        k_eff = min(top_k, len(self._card_ids))
        top_idx = np.argsort(-scores)[:k_eff]
        return [(self._card_ids[int(i)], float(scores[int(i)])) for i in top_idx]
