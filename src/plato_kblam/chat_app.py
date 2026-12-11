"""Interactive Side-by-Side Local & Hugging Face Space Chat UI for Base Gemma-3-1B vs. Arm 6 KV-Bank.

Runs cleanly on macOS Apple Silicon (MPS), NVIDIA CUDA, CPU, and Hugging Face Docker Spaces
with ZERO extra web-framework dependencies (uses Python's built-in `ThreadingHTTPServer`).

Loads the frozen student model ONCE and runs BOTH:
  - Left pane:  Base `google/gemma-3-1b-it` (Zero-Shot, no external memory)
  - Right pane: Final Arm 6 (`self_maxsim` L20 + Shared-Prefix Lossless KV-Bank, K=1)

Features:
  - Non-blocking background model load & KV indexing so port 7860 responds immediately
    (HF Spaces health-check friendly) with a live progress bar in the browser.
  - Live ~40 ms drug/protocol injection (`POST /api/cards`), instant O(1) deletion
    (`DELETE /api/cards/<id>`), and instant KB reset (`POST /api/reset`).

Usage:
    # Local MacBook Pro:
    python -m plato_kblam.chat_app

    # Hugging Face Space / Docker:
    python -m plato_kblam.chat_app --host 0.0.0.0 --port 7860 --no-browser
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.parse
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import torch

from plato_kblam.dataset_medevolve import DEFAULT_FDA_JSON, MedicalCard, build_medevolve_benchmark
from plato_kblam.device import resolve_runtime
from plato_kblam.kblam_config import PlatoKBLaMConfig
from plato_kblam.kv_bank import PlatoRoutedKVBank, extract_card_kv_and_routing_tokens
from plato_kblam.models import (
    DEFAULT_STUDENT_ID,
    capture_layers_context,
    encode_chat_prompt,
    get_stop_token_ids,
    get_text_layers,
    load_model_and_tokenizer,
)
from plato_kblam.platonic_maxsim import TokenMaxSimIndex
from plato_kblam.rectangular_attention import active_kb_context, attach_rectangular_attention

ChatMode = Literal["both", "base", "evolving"]

CURATED_EXAMPLES: list[dict[str, str]] = [
    {
        "tag": "Direct",
        "label": "Nereus (2025 FDA)",
        "question": "What is the active ingredient and FDA-approved indication for Nereus?",
    },
    {
        "tag": "Dosing",
        "label": "Nereus Exact Dose",
        "question": "What is the FDA-approved recommended dosage and administration for Nereus (tradipitant)?",
    },
    {
        "tag": "Mechanism",
        "label": "Nereus Mechanism",
        "question": "What is the pharmacological mechanism of action of Nereus (tradipitant)?",
    },
    {
        "tag": "Override",
        "label": "Hospital Protocol v2026",
        "question": (
            "Under the updated Hospital Protocol v2026, what is the first-line medication and exact dose "
            "for uncomplicated community-acquired pneumonia (Hospital Protocol v2026)?"
        ),
    },
    {
        "tag": "Vignette",
        "label": "Indirect Pain Vignette",
        "question": (
            "A 44-year-old man recovering from abdominoplasty has severe acute pain and a history of "
            "opioid use disorder. His physician wants a 2025 FDA-approved oral non-opioid analgesic that "
            "selectively blocks peripheral NaV1.8 sodium channels. Which medication and dosing schedule "
            "should be prescribed?"
        ),
    },
    {
        "tag": "Refusal",
        "label": "Out-of-KB Drug (Forzinity)",
        "question": "What is the FDA-approved indication and active ingredient of Forzinity?",
    },
]

BASE_SYSTEM_PROMPT = (
    "You are a clinical pharmacology assistant. Answer every part of the question completely "
    "and concisely in 1-2 sentences, preserving exact drug names, dosages, and schedules. "
    "If you do not have verified knowledge of this medication, reply exactly: "
    "'I do not have verified information about this medication in my knowledge base.'"
)


def _sync_device(device_type: str) -> None:
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device_type == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()


def _card_to_dict(card: MedicalCard) -> dict[str, Any]:
    return {
        "card_id": card.card_id,
        "bucket": card.bucket,
        "entity_name": card.entity_name,
        "brand_name": card.brand_name,
        "active_ingredient": card.active_ingredient,
        "approval_date": card.approval_date,
        "card_text": card.card_text,
    }


class EvolvingChatEngine:
    """Thread-safe engine hosting Base Zero-Shot and Arm 6 KV-Bank on one frozen model."""

    def __init__(
        self,
        student_id: str = DEFAULT_STUDENT_ID,
        routing_layer: int = 20,
        fda_json: str | Path = DEFAULT_FDA_JSON,
        device_pref: str = "auto",
        hf_token: Optional[str] = None,
        *,
        async_init: bool = True,
        max_custom_cards: int = 25,
    ) -> None:
        self._lock = threading.Lock()
        self.student_id = student_id
        self.requested_routing_layer = int(routing_layer)
        self.fda_json = Path(fda_json)
        self.hf_token = hf_token
        self.max_custom_cards = max(1, int(max_custom_cards))
        self.profile = resolve_runtime(device_pref)  # type: ignore[arg-type]

        # Live startup telemetry (read by /api/status immediately on port 7860)
        self.state: str = "loading_model"
        self.status_message: str = f"Loading {student_id} on {self.profile.hardware_name}..."
        self.error_detail: Optional[str] = None
        self.indexed_cards: int = 0
        self.total_cards: int = 112
        self.mean_index_ms: Optional[float] = None

        self.model = None
        self.tokenizer = None
        self.device = self.profile.device
        self.num_layers = 0
        self.routing_layer = self.requested_routing_layer
        self.target_layers: list[int] = []
        self.stop_ids = None
        self.wrappers: dict[int, Any] = {}
        self.bank: Optional[PlatoRoutedKVBank] = None
        self.prefix_ids: Optional[list[int]] = None
        self.maxsim_index: Optional[TokenMaxSimIndex] = None
        self.card_by_id: dict[str, MedicalCard] = {}

        # Snapshot of initial 112 cards (for < 5 ms POST /api/reset on public HF Spaces!)
        self._initial_snapshot: list[tuple[MedicalCard, dict[int, tuple[torch.Tensor, torch.Tensor]], np.ndarray]] = []
        self._custom_card_ids: set[str] = set()

        if async_init:
            t = threading.Thread(target=self._initialize_safe, daemon=True)
            t.start()
        else:
            self._initialize_safe()

    def _initialize_safe(self) -> None:
        try:
            self._initialize()
        except Exception as exc:
            msg = str(exc)
            if "401" in msg or "403" in msg or "gated" in msg.lower() or "token" in msg.lower():
                friendly = (
                    f"Access to {self.student_id} requires a Hugging Face token with Gemma-3 access. "
                    "Set HF_TOKEN in your environment or Space Settings → Variables and secrets."
                )
            else:
                friendly = f"Initialization error: {msg}"
            with self._lock:
                self.state = "error"
                self.status_message = friendly
                self.error_detail = msg
            print(f"[Chat] ERROR during startup: {friendly}", flush=True)

    def _initialize(self) -> None:
        print(
            f"[Chat] Loading {self.student_id} on {self.profile.hardware_name} "
            f"(dtype={self.profile.model_dtype})...",
            flush=True,
        )
        model, tokenizer = load_model_and_tokenizer(
            self.student_id, profile=self.profile, hf_token=self.hf_token
        )
        device = next(model.parameters()).device
        num_layers = len(get_text_layers(model))
        routing_layer = min(self.requested_routing_layer, num_layers - 1)
        target_layers = list(range(num_layers))
        stop_ids = get_stop_token_ids(model, tokenizer)

        kb_cfg = PlatoKBLaMConfig(
            base_model_id=self.student_id,
            injection_mode="plato_kv_bank",
            kb_layer_indices=target_layers,
            sep_query_head=False,
            top_k_kb=1,
        )
        wrappers = attach_rectangular_attention(model, kb_cfg, freeze_base=True)
        bank = PlatoRoutedKVBank(procrustes_map=None, target_layers=target_layers)
        prefix_ids = bank.prepare_shared_prefix(model, tokenizer, wrappers=wrappers)

        maxsim_dev = self.profile.device_type if self.profile.device_type in ("mps", "cuda") else None
        maxsim_index = TokenMaxSimIndex(
            center_by_card_mean=True,
            storage_dtype=np.float16,
            torch_device=maxsim_dev,
        )

        bench = build_medevolve_benchmark(self.fda_json, seed=42)
        cards = bench["cards"]
        with self._lock:
            self.state = "indexing"
            self.total_cards = len(cards)
            self.indexed_cards = 0
            self.status_message = f"Indexing {len(cards)} MedEvolve-KB clinical cards into KV-Bank..."

        snapshot: list[tuple[MedicalCard, dict[int, tuple[torch.Tensor, torch.Tensor]], np.ndarray]] = []
        card_by_id: dict[str, MedicalCard] = {}
        t0 = time.perf_counter()
        for i, card in enumerate(cards, start=1):
            kvs, card_toks = extract_card_kv_and_routing_tokens(
                model,
                tokenizer,
                card.card_text,
                target_layers=target_layers,
                routing_layer=routing_layer,
                apply_local_rope=False,
                drop_bos=True,
                prefix_ids=prefix_ids,
            )
            bank.add_card(card, None, kvs)
            maxsim_index.add_card(card.card_id, card_toks)
            card_by_id[card.card_id] = card
            snapshot.append((card, kvs, card_toks.astype(np.float16)))
            if i % 4 == 0 or i == len(cards):
                with self._lock:
                    self.indexed_cards = i
                    self.status_message = f"Indexing MedEvolve-KB clinical cards ({i}/{len(cards)})..."

        bank.precompute_k1_caches(model, keep_on_device=False)
        _sync_device(self.profile.device_type)
        elapsed = time.perf_counter() - t0
        mean_ms = round((elapsed / max(1, len(cards))) * 1000.0, 2)

        with self._lock:
            self.model = model
            self.tokenizer = tokenizer
            self.device = device
            self.num_layers = num_layers
            self.routing_layer = routing_layer
            self.target_layers = target_layers
            self.stop_ids = stop_ids
            self.wrappers = wrappers
            self.bank = bank
            self.prefix_ids = prefix_ids
            self.maxsim_index = maxsim_index
            self.card_by_id = card_by_id
            self._initial_snapshot = snapshot
            self._custom_card_ids.clear()
            self.mean_index_ms = mean_ms
            self.state = "ready"
            self.status_message = f"Ready · {len(card_by_id)} cards indexed ({mean_ms} ms/card)"

        print(
            f"[Chat] Ready! Indexed {len(card_by_id)} cards in {elapsed:.1f}s ({mean_ms} ms/card).",
            flush=True,
        )

    def _require_ready(self) -> None:
        if self.state == "error":
            raise RuntimeError(self.status_message)
        if self.state != "ready" or self.bank is None or self.maxsim_index is None or self.model is None:
            raise RuntimeError(f"Model is still initializing ({self.status_message}). Please wait a moment.")

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            active_n = len(self.bank) if self.bank is not None else 0
            return {
                "state": self.state,
                "status_message": self.status_message,
                "error_detail": self.error_detail,
                "indexed_cards": self.indexed_cards,
                "total_cards": self.total_cards,
                "student_id": self.student_id,
                "hardware": self.profile.hardware_name,
                "dtype": str(self.profile.model_dtype),
                "routing_layer": self.routing_layer,
                "active_cards": active_n,
                "custom_cards": len(self._custom_card_ids),
                "max_custom_cards": self.max_custom_cards,
                "mean_index_ms_per_card": self.mean_index_ms,
                "examples": CURATED_EXAMPLES,
            }

    def list_cards(self, query: str = "", limit: int = 200) -> list[dict[str, Any]]:
        q = query.strip().lower()
        with self._lock:
            if self.bank is None:
                return []
            cards = list(self.bank.active_cards())
        if q:
            cards = [
                c
                for c in cards
                if q in c.entity_name.lower()
                or q in c.card_id.lower()
                or q in c.card_text.lower()
                or q in c.bucket.lower()
            ]
        priority = {"custom": 0, "B2_counterfactual": 1, "B1_fda": 2}
        cards.sort(key=lambda c: (priority.get(c.bucket, 3), c.entity_name.lower()))
        return [_card_to_dict(c) for c in cards[:limit]]

    @torch.no_grad()
    def _route_self_maxsim(self, question: str, top_k: int = 3) -> tuple[list[tuple[MedicalCard, float]], float]:
        assert self.model is not None and self.tokenizer is not None
        assert self.maxsim_index is not None and self.bank is not None
        _sync_device(self.profile.device_type)
        t0 = time.perf_counter()
        q_enc = self.tokenizer(question, return_tensors="pt", add_special_tokens=True).to(self.device)
        store: dict[int, torch.Tensor] = {}
        with active_kb_context(self.wrappers, None):
            with capture_layers_context(self.model, [self.routing_layer], store, detach=True):
                self.model(input_ids=q_enc["input_ids"], attention_mask=q_enc["attention_mask"], use_cache=False)
        h_q = store[self.routing_layer][0].float()
        bos_id = getattr(self.tokenizer, "bos_token_id", None)
        s0 = 1 if (h_q.shape[0] > 1 and bos_id is not None and int(q_enc["input_ids"][0, 0].item()) == bos_id) else 0
        q_np = h_q[s0:].cpu().numpy()

        hits = self.maxsim_index.retrieve(q_np, top_k=top_k, mode="sharp")
        _sync_device(self.profile.device_type)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        live = [
            (self.card_by_id[cid], sc)
            for cid, sc in hits
            if cid in self.card_by_id and self.bank.has_card(cid)
        ]
        return live, round(dt_ms, 2)

    @torch.no_grad()
    def _generate_base(self, question: str, max_new_tokens: int) -> dict[str, Any]:
        assert self.model is not None and self.tokenizer is not None
        prompt = f"{BASE_SYSTEM_PROMPT}\n\nQuestion: {question}"
        enc = encode_chat_prompt(self.tokenizer, prompt, device=self.device)
        _sync_device(self.profile.device_type)
        t0 = time.perf_counter()
        with active_kb_context(self.wrappers, None):
            out = self.model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.stop_ids,
            )
        _sync_device(self.profile.device_type)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        ans = self.tokenizer.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        return {"answer": ans, "latency_ms": dt_ms}

    @torch.no_grad()
    def _generate_evolving(self, question: str, max_new_tokens: int) -> dict[str, Any]:
        assert self.model is not None and self.tokenizer is not None and self.bank is not None
        routed, routing_ms = self._route_self_maxsim(question, top_k=3)
        top_only = routed[:1]

        _sync_device(self.profile.device_type)
        t0 = time.perf_counter()
        res = self.bank.answer_query(
            self.model,
            self.tokenizer,
            self.wrappers,
            question,
            top_k=1,
            max_new_tokens=max_new_tokens,
            use_refusal_gate=False,
            routed_override=top_only,
        )
        _sync_device(self.profile.device_type)
        gen_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        routed_card = None
        if top_only:
            c0, sc0 = top_only[0]
            routed_card = {**_card_to_dict(c0), "score": round(float(sc0), 4)}
        candidates = [
            {
                "card_id": c.card_id,
                "entity_name": c.entity_name,
                "bucket": c.bucket,
                "score": round(float(sc), 4),
            }
            for c, sc in routed
        ]
        return {
            "answer": res["answer"],
            "latency_ms": round(routing_ms + gen_ms, 1),
            "routing_ms": routing_ms,
            "generation_ms": gen_ms,
            "routed_card": routed_card,
            "top_candidates": candidates,
        }

    def ask(
        self,
        question: str,
        *,
        mode: ChatMode = "both",
        max_new_tokens: int = 160,
    ) -> dict[str, Any]:
        q = question.strip()
        if not q:
            raise ValueError("Question cannot be empty.")
        max_toks = max(16, min(512, int(max_new_tokens)))
        with self._lock:
            self._require_ready()
            assert self.bank is not None
            out: dict[str, Any] = {
                "question": q,
                "mode": mode,
                "active_cards": len(self.bank),
                "base": None,
                "evolving": None,
            }
            if mode in ("both", "base"):
                out["base"] = self._generate_base(q, max_toks)
            if mode in ("both", "evolving"):
                out["evolving"] = self._generate_evolving(q, max_toks)
            return out

    @torch.no_grad()
    def add_custom_card(
        self,
        entity_name: str,
        card_text: str,
        *,
        bucket: str = "custom",
    ) -> dict[str, Any]:
        name = entity_name.strip()
        body = card_text.strip()
        if not name or not body:
            raise ValueError("Both drug/protocol name and clinical update text are required.")
        if len(body) > 2000:
            raise ValueError("Clinical update text must be 2,000 characters or fewer.")

        cid = f"custom_{uuid.uuid4().hex[:8]}"
        card = MedicalCard(
            card_id=cid,
            bucket=bucket,
            entity_name=name,
            brand_name=name,
            active_ingredient=name,
            approval_date="2026-Live",
            key_text=f"{name}: {body[:180]}",
            value_text=body,
            card_text=body,
            metadata={"live_injected": True},
        )
        with self._lock:
            self._require_ready()
            assert self.model is not None and self.tokenizer is not None
            assert self.bank is not None and self.maxsim_index is not None
            if len(self._custom_card_ids) >= self.max_custom_cards:
                raise ValueError(
                    f"Custom card limit ({self.max_custom_cards}) reached. Click 'Reset KB' to clear."
                )
            _sync_device(self.profile.device_type)
            t0 = time.perf_counter()
            kvs, card_toks = extract_card_kv_and_routing_tokens(
                self.model,
                self.tokenizer,
                card.card_text,
                target_layers=self.target_layers,
                routing_layer=self.routing_layer,
                apply_local_rope=False,
                drop_bos=True,
                prefix_ids=self.prefix_ids,
            )
            self.bank.add_card(card, None, kvs)
            self.bank.precompute_k1_caches(self.model, keep_on_device=False, card_ids=[cid])
            self.maxsim_index.add_card(cid, card_toks)
            self.card_by_id[cid] = card
            self._custom_card_ids.add(cid)
            _sync_device(self.profile.device_type)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "card": _card_to_dict(card),
                "index_ms": dt_ms,
                "active_cards": len(self.bank),
            }

    def delete_card(self, card_id: str) -> dict[str, Any]:
        cid = card_id.strip()
        with self._lock:
            self._require_ready()
            assert self.bank is not None and self.maxsim_index is not None
            removed_bank = self.bank.delete_card(cid)
            removed_idx = self.maxsim_index.delete_card(cid)
            self.card_by_id.pop(cid, None)
            self._custom_card_ids.discard(cid)
            return {
                "deleted": bool(removed_bank or removed_idx),
                "card_id": cid,
                "active_cards": len(self.bank),
            }

    def reset_kb(self) -> dict[str, Any]:
        """Restore the exact default 112 MedEvolve-KB cards in < 5 ms (no re-encoding)."""
        with self._lock:
            self._require_ready()
            assert self.bank is not None and self.maxsim_index is not None and self.model is not None
            # Remove custom cards
            for cid in list(self._custom_card_ids):
                self.bank.delete_card(cid)
                self.maxsim_index.delete_card(cid)
                self.card_by_id.pop(cid, None)
            self._custom_card_ids.clear()

            # Restore any deleted default cards from the initial snapshot
            restored_ids: list[str] = []
            for card, kvs, toks in self._initial_snapshot:
                if not self.bank.has_card(card.card_id):
                    self.bank.add_card(card, None, kvs)
                    self.maxsim_index.add_card(card.card_id, toks)
                    self.card_by_id[card.card_id] = card
                    restored_ids.append(card.card_id)
            if restored_ids:
                self.bank.precompute_k1_caches(self.model, keep_on_device=False, card_ids=restored_ids)
            return {
                "reset": True,
                "restored_count": len(restored_ids),
                "active_cards": len(self.bank),
            }


CHAT_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Plato-KBLaM · MedEvolve-KB Evolving Memory Workbench</title>
  <meta name="description" content="Compare a frozen 1B Gemma language model against self-routed lossless KV memory on 2025–2026 FDA drug approvals, live 40 ms knowledge injection, and instant unlearning." />
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;1,6..72,500&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet" />
  <style>
    :root {
      --canvas: hsl(42, 22%, 96%);
      --surface: hsl(0, 0%, 100%);
      --surface-subtle: hsl(40, 18%, 98%);
      --surface-muted: hsl(38, 16%, 93%);
      --border: hsl(36, 14%, 86%);
      --border-strong: hsl(36, 12%, 76%);
      --ink: hsl(215, 28%, 14%);
      --ink-secondary: hsl(215, 14%, 38%);
      --ink-muted: hsl(215, 12%, 52%);
      --teal: hsl(172, 68%, 27%);
      --teal-hover: hsl(172, 72%, 22%);
      --teal-soft: hsl(170, 42%, 94%);
      --teal-border: hsl(171, 34%, 80%);
      --danger: hsl(352, 65%, 45%);
      --danger-soft: hsl(352, 75%, 96%);
      --danger-border: hsl(352, 55%, 84%);
      --amber-soft: hsl(38, 85%, 94%);
      --amber-ink: hsl(30, 72%, 32%);
      --shadow-xs: 0 1px 2px rgba(25, 34, 46, 0.04);
      --shadow-sm: 0 1px 2px rgba(25, 34, 46, 0.05), 0 4px 12px rgba(25, 34, 46, 0.04);
      --shadow-md: 0 2px 6px rgba(25, 34, 46, 0.06), 0 12px 28px rgba(25, 34, 46, 0.06);
      --radius-sm: 8px;
      --radius-md: 12px;
      --radius-lg: 16px;
      --font-serif: "Newsreader", Georgia, "Times New Roman", serif;
      --font-sans: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
    }

    * { box-sizing: border-box; }
    html, body {
      margin: 0; padding: 0; height: 100%;
      background: var(--canvas);
      color: var(--ink);
      font-family: var(--font-sans);
      font-size: 14px;
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
    }

    .shell {
      display: grid;
      grid-template-columns: 344px minmax(0, 1fr);
      grid-template-rows: 62px minmax(0, 1fr);
      height: 100vh;
      overflow: hidden;
    }

    /* Header */
    header {
      grid-column: 1 / -1;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      padding: 0 22px;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      box-shadow: var(--shadow-xs);
      z-index: 20;
    }
    .brand-group {
      display: flex;
      align-items: baseline;
      gap: 12px;
      min-width: 0;
    }
    .mobile-menu-btn {
      display: none;
      align-items: center;
      gap: 6px;
      background: var(--surface-muted);
      color: var(--ink);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 6px 10px;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
    }
    header h1 {
      margin: 0;
      font-family: var(--font-serif);
      font-size: 21px;
      font-weight: 600;
      letter-spacing: -0.02em;
      color: var(--ink);
      white-space: nowrap;
    }
    .subtitle {
      font-size: 12.5px;
      color: var(--ink-muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .meta-strip {
      display: flex;
      align-items: center;
      gap: 10px;
      font-size: 12px;
      color: var(--ink-secondary);
      white-space: nowrap;
    }
    .meta-chip {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
    }
    .meta-chip strong { color: var(--ink); font-weight: 600; }
    .meta-chip.teal {
      background: var(--teal-soft);
      border-color: var(--teal-border);
      color: var(--teal);
    }
    .meta-chip.teal strong { color: var(--teal); }

    .header-actions {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-shrink: 0;
    }

    select, input, textarea {
      font-family: var(--font-sans);
      font-size: 13px;
      color: var(--ink);
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 7px 10px;
      transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }
    select:focus, input:focus, textarea:focus {
      outline: none;
      border-color: var(--teal);
      box-shadow: 0 0 0 3px rgba(20, 114, 103, 0.12);
    }

    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      border-radius: var(--radius-sm);
      border: 1px solid transparent;
      padding: 7px 13px;
      font-family: var(--font-sans);
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s ease, border-color 0.15s ease, transform 0.08s ease, opacity 0.15s ease;
    }
    .btn:active { transform: translateY(1px); }
    .btn:disabled { opacity: 0.48; cursor: not-allowed; transform: none; }
    .btn-primary {
      background: var(--teal);
      color: #ffffff;
      box-shadow: var(--shadow-xs);
    }
    .btn-primary:hover:not(:disabled) { background: var(--teal-hover); }
    .btn-ghost {
      background: var(--surface);
      color: var(--ink-secondary);
      border-color: var(--border);
    }
    .btn-ghost:hover:not(:disabled) {
      background: var(--surface-muted);
      color: var(--ink);
      border-color: var(--border-strong);
    }
    .btn-danger-soft {
      background: var(--danger-soft);
      color: var(--danger);
      border-color: var(--danger-border);
      padding: 4px 9px;
      font-size: 11.5px;
    }
    .btn-danger-soft:hover:not(:disabled) {
      background: hsl(352, 75%, 92%);
    }

    /* Left Memory Rail */
    aside {
      background: var(--surface-subtle);
      border-right: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      gap: 18px;
      padding: 16px;
      overflow-y: auto;
    }
    .rail-section {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .rail-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .rail-head h2 {
      margin: 0;
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--ink-muted);
    }
    .example-list {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .example-btn {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      width: 100%;
      text-align: left;
      padding: 8px 11px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      color: var(--ink);
      font-size: 12.5px;
      font-weight: 500;
      cursor: pointer;
      box-shadow: var(--shadow-xs);
      transition: border-color 0.15s ease, transform 0.1s ease, background 0.15s ease;
    }
    .example-btn:hover:not(:disabled) {
      border-color: var(--teal);
      background: var(--teal-soft);
      transform: translateX(2px);
    }
    .example-btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .tag {
      font-family: var(--font-mono);
      font-size: 10.5px;
      font-weight: 500;
      padding: 2px 6px;
      border-radius: 5px;
      background: var(--surface-muted);
      color: var(--ink-secondary);
      flex-shrink: 0;
    }

    .inject-box {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 12px;
      box-shadow: var(--shadow-xs);
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .inject-box textarea {
      min-height: 82px;
      resize: vertical;
      font-size: 12px;
      line-height: 1.45;
    }
    .toast {
      font-size: 12px;
      font-weight: 500;
      color: var(--teal);
      min-height: 17px;
    }
    .toast.error { color: var(--danger); }

    .kb-section {
      flex: 1;
      min-height: 220px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .kb-list {
      flex: 1;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 6px;
      padding-right: 2px;
    }
    .kb-item {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 8px 10px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      transition: border-color 0.15s ease;
    }
    .kb-item:hover { border-color: var(--border-strong); }
    .kb-item-info { min-width: 0; }
    .kb-item-name {
      font-size: 12.5px;
      font-weight: 600;
      color: var(--ink);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .kb-item-sub {
      font-family: var(--font-mono);
      font-size: 10.5px;
      color: var(--ink-muted);
    }

    /* Main Workspace */
    main {
      display: flex;
      flex-direction: column;
      min-width: 0;
      height: 100%;
      overflow: hidden;
      background: var(--canvas);
    }

    .init-banner {
      display: none;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      padding: 12px 24px;
      background: var(--amber-soft);
      border-bottom: 1px solid hsl(36, 55%, 82%);
      color: var(--amber-ink);
      font-size: 13px;
    }
    .init-banner.visible { display: flex; }
    .init-banner.error {
      background: var(--danger-soft);
      border-bottom-color: var(--danger-border);
      color: var(--danger);
    }
    .progress-track {
      width: 220px;
      height: 7px;
      border-radius: 999px;
      background: rgba(146, 86, 20, 0.15);
      overflow: hidden;
      flex-shrink: 0;
    }
    .progress-fill {
      height: 100%;
      width: 10%;
      background: var(--teal);
      border-radius: 999px;
      transition: width 0.35s ease;
    }

    .stream {
      flex: 1;
      overflow-y: auto;
      padding: 24px 28px;
      display: flex;
      flex-direction: column;
      gap: 24px;
    }

    /* Editorial Empty State */
    .hero {
      max-width: 780px;
      margin: auto;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      padding: 32px 34px;
      box-shadow: var(--shadow-md);
    }
    .hero-eyebrow {
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 500;
      text-transform: uppercase;
      letter-spacing: 0.09em;
      color: var(--teal);
      margin-bottom: 8px;
    }
    .hero h2 {
      margin: 0 0 10px;
      font-family: var(--font-serif);
      font-size: 28px;
      font-weight: 600;
      letter-spacing: -0.02em;
      line-height: 1.22;
      color: var(--ink);
    }
    .hero p {
      margin: 0 0 20px;
      font-size: 14.5px;
      color: var(--ink-secondary);
      line-height: 1.6;
    }
    .metrics-row {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 10px;
      padding: 14px 0;
      border-top: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
      margin-bottom: 20px;
    }
    .metric-cell { display: flex; flex-direction: column; gap: 2px; }
    .metric-val {
      font-family: var(--font-serif);
      font-size: 21px;
      font-weight: 600;
      color: var(--ink);
      letter-spacing: -0.02em;
    }
    .metric-lbl { font-size: 11.5px; color: var(--ink-muted); }
    .walkthrough {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 12px;
    }
    .step-item {
      padding: 11px 12px;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      font-size: 12.5px;
      color: var(--ink-secondary);
    }
    .step-item strong { display: block; color: var(--ink); margin-bottom: 3px; font-size: 12.5px; }

    /* Conversation Turns */
    .turn {
      max-width: 1060px;
      width: 100%;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 12px;
      animation: fadeSlide 0.22s ease-out;
    }
    @keyframes fadeSlide {
      from { opacity: 0; transform: translateY(6px); }
      to { opacity: 1; transform: translateY(0); }
    }
    .user-bubble {
      align-self: flex-end;
      max-width: 78%;
      background: var(--ink);
      color: #f8fafc;
      padding: 10px 15px;
      border-radius: 14px 14px 4px 14px;
      font-size: 14px;
      line-height: 1.5;
      box-shadow: var(--shadow-sm);
    }

    .compare-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      align-items: start;
    }
    .compare-grid.single { grid-template-columns: 1fr; }

    .answer-panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 16px 18px;
      box-shadow: var(--shadow-sm);
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .answer-panel.evolving {
      border-top: 3px solid var(--teal);
    }
    .answer-panel.base {
      border-top: 3px solid var(--border-strong);
    }
    .panel-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding-bottom: 10px;
      border-bottom: 1px solid var(--border);
    }
    .panel-title {
      display: flex;
      flex-direction: column;
      gap: 1px;
    }
    .panel-name {
      font-size: 13px;
      font-weight: 700;
      color: var(--ink);
    }
    .answer-panel.evolving .panel-name { color: var(--teal); }
    .panel-sub { font-size: 11.5px; color: var(--ink-muted); }
    .latency-tag {
      font-family: var(--font-mono);
      font-size: 11.5px;
      color: var(--ink-secondary);
      background: var(--surface-muted);
      padding: 3px 8px;
      border-radius: 6px;
      white-space: nowrap;
    }
    .answer-text {
      white-space: pre-wrap;
      font-size: 14.5px;
      line-height: 1.62;
      color: var(--ink);
    }

    details.memory-trace {
      border-top: 1px solid var(--border);
      padding-top: 10px;
      font-size: 12px;
    }
    details.memory-trace summary {
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      color: var(--teal);
      font-weight: 600;
      list-style: none;
    }
    details.memory-trace summary::-webkit-details-marker { display: none; }
    .trace-meta {
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 400;
      color: var(--ink-muted);
    }
    .trace-card-body {
      margin-top: 10px;
      padding: 10px 12px;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      font-family: var(--font-mono);
      font-size: 11.5px;
      line-height: 1.5;
      color: var(--ink-secondary);
      white-space: pre-wrap;
      max-height: 190px;
      overflow-y: auto;
    }
    .trace-footer {
      margin-top: 10px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      flex-wrap: wrap;
    }
    .cand-group { display: flex; gap: 6px; flex-wrap: wrap; }
    .cand-chip {
      font-family: var(--font-mono);
      font-size: 11px;
      padding: 2px 7px;
      border-radius: 5px;
      background: var(--surface-muted);
      color: var(--ink-secondary);
    }

    .loading-panel {
      grid-column: 1 / -1;
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 14px 18px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      color: var(--ink-secondary);
      font-size: 13px;
    }
    .spinner {
      width: 15px;
      height: 15px;
      border: 2px solid var(--teal-border);
      border-top-color: var(--teal);
      border-radius: 50%;
      animation: spin 0.7s linear infinite;
      flex-shrink: 0;
    }
    @keyframes spin { to { transform: rotate(360deg); } }

    /* Composer */
    .composer-wrap {
      background: var(--surface);
      border-top: 1px solid var(--border);
      padding: 14px 24px;
    }
    .composer {
      max-width: 1060px;
      margin: 0 auto;
      display: flex;
      gap: 10px;
      align-items: flex-end;
    }
    .composer textarea {
      flex: 1;
      min-height: 46px;
      max-height: 140px;
      resize: none;
      padding: 11px 14px;
      font-size: 14px;
      border-radius: 10px;
    }
    .composer-hint {
      max-width: 1060px;
      margin: 6px auto 0;
      display: flex;
      justify-content: space-between;
      font-size: 11.5px;
      color: var(--ink-muted);
    }
    .composer-hint a { color: var(--teal); text-decoration: none; font-weight: 500; }
    .composer-hint a:hover { text-decoration: underline; }

    .drawer-backdrop { display: none; }

    @media (max-width: 980px) {
      .shell { grid-template-columns: 1fr; }
      .mobile-menu-btn { display: inline-flex; }
      .subtitle, .meta-strip { display: none; }
      aside {
        position: fixed;
        top: 62px; left: 0; bottom: 0;
        width: min(340px, 88vw);
        z-index: 40;
        transform: translateX(-105%);
        transition: transform 0.22s ease;
        box-shadow: var(--shadow-md);
      }
      aside.open { transform: translateX(0); }
      .drawer-backdrop.open {
        display: block;
        position: fixed;
        inset: 62px 0 0 0;
        background: rgba(15, 23, 42, 0.35);
        z-index: 30;
      }
      .compare-grid { grid-template-columns: 1fr; }
      .metrics-row { grid-template-columns: repeat(2, 1fr); }
      .walkthrough { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="shell">
    <header>
      <div class="brand-group">
        <button class="mobile-menu-btn" id="mobile-menu-btn" type="button">Memory &amp; Prompts</button>
        <h1>Plato-KBLaM</h1>
        <span class="subtitle">Self-Routed Evolving KV Memory · MedEvolve-KB</span>
      </div>

      <div class="meta-strip">
        <span class="meta-chip" id="pill-model">Initializing…</span>
        <span class="meta-chip" id="pill-hw">Detecting hardware</span>
        <span class="meta-chip teal" id="pill-cards"><strong>—</strong> cards</span>
      </div>

      <div class="header-actions">
        <select id="mode-select" aria-label="Comparison mode">
          <option value="both" selected>Side-by-Side</option>
          <option value="evolving">Arm 6 Only</option>
          <option value="base">Base Only</option>
        </select>
        <select id="tokens-select" aria-label="Max generated tokens">
          <option value="128">128 tok</option>
          <option value="160" selected>160 tok</option>
          <option value="256">256 tok</option>
        </select>
        <button class="btn btn-ghost" id="clear-btn" type="button">Clear</button>
      </div>
    </header>

    <div class="drawer-backdrop" id="drawer-backdrop"></div>

    <aside id="memory-rail" aria-label="Clinical Memory Controls">
      <section class="rail-section">
        <div class="rail-head">
          <h2>1-Click Clinical Prompts</h2>
        </div>
        <div class="example-list" id="example-list"></div>
      </section>

      <section class="rail-section">
        <div class="rail-head">
          <h2>Inject New Drug (~40 ms)</h2>
          <button class="btn btn-ghost" id="prefill-demo-btn" type="button" style="padding:3px 8px;font-size:11.5px;">Prefill Demo</button>
        </div>
        <div class="inject-box">
          <input id="new-entity" placeholder="Drug or protocol name (e.g. CardioNova)" aria-label="Drug or protocol name" />
          <textarea id="new-text" placeholder="Indication, exact mg dose, schedule, and mechanism…" aria-label="Clinical update text"></textarea>
          <button class="btn btn-primary" id="inject-btn" type="button">+ Inject into KV-Bank</button>
          <div class="toast" id="inject-toast" role="status" aria-live="polite"></div>
        </div>
      </section>

      <section class="rail-section kb-section">
        <div class="rail-head">
          <h2>Active KV-Bank (<span id="kb-count-label">0</span>)</h2>
          <button class="btn btn-ghost" id="reset-kb-btn" type="button" style="padding:3px 8px;font-size:11.5px;" title="Restore default 112 MedEvolve-KB cards">Reset KB</button>
        </div>
        <input id="kb-search" placeholder="Search 2025–2026 FDA drugs or protocols…" aria-label="Search active cards" />
        <div class="kb-list" id="kb-list"></div>
      </section>
    </aside>

    <main>
      <div class="init-banner" id="init-banner" role="status">
        <span id="init-text">Starting engine…</span>
        <div class="progress-track" id="init-progress-wrap">
          <div class="progress-fill" id="init-progress-fill"></div>
        </div>
      </div>

      <div class="stream" id="chat-stream">
        <article class="hero" id="empty-state">
          <div class="hero-eyebrow">Frozen 1B LLM · Zero External Retriever · Zero Fine-Tuning</div>
          <h2>Compare Base Gemma-3-1B Against Self-Routed Lossless KV Memory</h2>
          <p>
            Out of the box, <code>google/gemma-3-1b-it</code> scores <strong>1.1%</strong> on post-cutoff 2025–2026 FDA novel drugs.
            <strong>Arm 6</strong> uses Gemma’s own Layer-20 token states (<code>self_maxsim</code>) to retrieve precomputed native KV blocks —
            beating Top-3 Hybrid RAG on accuracy, exact dosage fidelity, refusal calibration, and time-to-first-token with <strong>0% forgetting</strong>.
          </p>

          <div class="metrics-row">
            <div class="metric-cell">
              <span class="metric-val">76.6%</span>
              <span class="metric-lbl">vs. 67.5% Hybrid RAG</span>
            </div>
            <div class="metric-cell">
              <span class="metric-val">2.27×</span>
              <span class="metric-lbl">Faster TTFT (23.1 ms)</span>
            </div>
            <div class="metric-cell">
              <span class="metric-val">95.3%</span>
              <span class="metric-lbl">R@1 at M=5,000 cards</span>
            </div>
            <div class="metric-cell">
              <span class="metric-val">0.0%</span>
              <span class="metric-lbl">Catastrophic forgetting</span>
            </div>
          </div>

          <div class="walkthrough">
            <div class="step-item">
              <strong>1. Test 2025–2026 FDA Drugs</strong>
              Click any prompt on the left (e.g., <em>Nereus Exact Dose</em> or <em>Indirect Pain Vignette</em>).
            </div>
            <div class="step-item">
              <strong>2. Teach a Drug in ~40 ms</strong>
              Click <em>Prefill Demo</em> → <em>+ Inject into KV-Bank</em> → <em>Send</em> to test live updates.
            </div>
            <div class="step-item">
              <strong>3. Unlearn in 1 Click</strong>
              Expand <em>Routed Card</em> and click <em>Unlearn Card</em>, then re-ask the same question.
            </div>
          </div>
        </article>
      </div>

      <div class="composer-wrap">
        <div class="composer">
          <textarea id="prompt-input" placeholder="Ask about a 2025–2026 FDA drug, exact dosage, mechanism, or clinical vignette…" aria-label="Ask a clinical pharmacology question"></textarea>
          <button class="btn btn-primary" id="send-btn" type="button" style="height:46px;padding:0 22px;">Send</button>
        </div>
        <div class="composer-hint">
          <span>Press <strong>Enter</strong> to send · <strong>Shift+Enter</strong> for a new line</span>
          <span>Research demo · <a href="https://github.com/johnyquest7/evolving" target="_blank" rel="noopener">github.com/johnyquest7/evolving</a></span>
        </div>
      </div>
    </main>
  </div>

  <script>
    const el = (id) => document.getElementById(id);
    const esc = (s) => String(s ?? "")
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");

    let engineReady = false;
    let pollTimer = null;

    async function fetchJSON(url, opts = {}) {
      const res = await fetch(url, opts);
      const raw = await res.text();
      let data = {};
      try {
        data = raw ? JSON.parse(raw) : {};
      } catch (_e) {
        if (!res.ok) throw new Error(raw.slice(0, 180) || `HTTP ${res.status}`);
        throw new Error(`Invalid JSON response from ${url}`);
      }
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      return data;
    }

    function setToast(msg, isError = false) {
      const t = el("inject-toast");
      t.textContent = msg;
      t.classList.toggle("error", Boolean(isError));
    }

    function setInteractiveEnabled(enabled) {
      engineReady = enabled;
      el("send-btn").disabled = !enabled;
      el("inject-btn").disabled = !enabled;
      el("reset-kb-btn").disabled = !enabled;
      document.querySelectorAll(".example-btn").forEach((b) => { b.disabled = !enabled; });
    }

    function updateCardCount(n) {
      el("pill-cards").innerHTML = `<strong>${n}</strong> cards`;
      el("kb-count-label").textContent = String(n);
    }

    function renderExamples(examples) {
      const list = el("example-list");
      if (list.childElementCount > 0) return;
      for (const ex of examples || []) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "example-btn";
        b.disabled = !engineReady;
        b.innerHTML = `<span>${esc(ex.label)}</span><span class="tag">${esc(ex.tag)}</span>`;
        b.onclick = () => {
          closeDrawer();
          el("prompt-input").value = ex.question;
          sendPrompt();
        };
        list.appendChild(b);
      }
    }

    async function pollStatus() {
      try {
        const st = await fetchJSON("/api/status");
        el("pill-model").innerHTML = `<strong>${esc(st.student_id)}</strong> · L${st.routing_layer}`;
        el("pill-hw").textContent = st.hardware;
        renderExamples(st.examples);

        const banner = el("init-banner");
        const fill = el("init-progress-fill");
        const wrap = el("init-progress-wrap");

        if (st.state === "ready") {
          banner.classList.remove("visible", "error");
          updateCardCount(st.active_cards);
          const wasReady = engineReady;
          setInteractiveEnabled(true);
          if (!wasReady) {
            await loadCards(el("kb-search").value);
          }
          if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
        } else if (st.state === "error") {
          banner.classList.add("visible", "error");
          wrap.style.display = "none";
          el("init-text").textContent = st.status_message || "Engine initialization failed.";
          setInteractiveEnabled(false);
          if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
        } else {
          banner.classList.add("visible");
          banner.classList.remove("error");
          wrap.style.display = "block";
          el("init-text").textContent = st.status_message || "Initializing model…";
          const pct = st.state === "indexing" && st.total_cards > 0
            ? Math.max(12, Math.round((st.indexed_cards / st.total_cards) * 100))
            : 12;
          fill.style.width = `${pct}%`;
          updateCardCount(st.indexed_cards || 0);
          setInteractiveEnabled(false);
        }
      } catch (err) {
        const banner = el("init-banner");
        banner.classList.add("visible", "error");
        el("init-text").textContent = `Connection error: ${err.message}`;
      }
    }

    async function loadCards(q = "") {
      const data = await fetchJSON(`/api/cards?q=${encodeURIComponent(q)}&limit=150`);
      const container = el("kb-list");
      container.innerHTML = "";
      for (const c of data.cards) {
        const div = document.createElement("div");
        div.className = "kb-item";
        div.innerHTML = `
          <div class="kb-item-info">
            <div class="kb-item-name" title="${esc(c.entity_name)}">${esc(c.entity_name)}</div>
            <div class="kb-item-sub">${esc(c.card_id)} · ${esc(c.bucket)}</div>
          </div>
          <button class="btn btn-danger-soft" type="button" title="Delete card instantly (0% retraining)">Unlearn</button>
        `;
        div.querySelector("button").onclick = () => deleteCard(c.card_id, c.entity_name);
        container.appendChild(div);
      }
    }

    async function deleteCard(cardId, label) {
      try {
        const res = await fetchJSON(`/api/cards/${encodeURIComponent(cardId)}`, { method: "DELETE" });
        if (res.deleted) {
          updateCardCount(res.active_cards);
          setToast(`Unlearned "${label || cardId}" instantly (0% retraining).`, false);
          await loadCards(el("kb-search").value);
        }
      } catch (err) {
        setToast(`Delete error: ${err.message}`, true);
      }
    }

    async function resetKB() {
      el("reset-kb-btn").disabled = true;
      try {
        const res = await fetchJSON("/api/reset", { method: "POST" });
        updateCardCount(res.active_cards);
        setToast(`Restored default ${res.active_cards} MedEvolve-KB cards.`, false);
        await loadCards(el("kb-search").value);
      } catch (err) {
        setToast(`Reset error: ${err.message}`, true);
      } finally {
        el("reset-kb-btn").disabled = !engineReady;
      }
    }

    async function injectCard() {
      const name = el("new-entity").value.trim();
      const text = el("new-text").value.trim();
      if (!name || !text) {
        setToast("Enter both a drug/protocol name and clinical update text.", true);
        return;
      }
      el("inject-btn").disabled = true;
      setToast("Encoding precomputed KV block…", false);
      try {
        const res = await fetchJSON("/api/cards", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ entity_name: name, card_text: text, bucket: "custom" }),
        });
        updateCardCount(res.active_cards);
        setToast(`Indexed "${name}" in ${res.index_ms} ms. Query it now!`, false);
        el("new-entity").value = "";
        el("new-text").value = "";
        await loadCards(el("kb-search").value);
      } catch (err) {
        setToast(`Error: ${err.message}`, true);
      } finally {
        el("inject-btn").disabled = !engineReady;
      }
    }

    function renderBasePanel(base) {
      return `
        <section class="answer-panel base">
          <div class="panel-head">
            <div class="panel-title">
              <span class="panel-name">Base Model · Zero-Shot</span>
              <span class="panel-sub">Frozen Gemma-3-1B-IT (no external memory)</span>
            </div>
            <span class="latency-tag">${base.latency_ms} ms</span>
          </div>
          <div class="answer-text">${esc(base.answer)}</div>
        </section>
      `;
    }

    function renderEvolvingPanel(ev) {
      let traceHtml = "";
      if (ev.routed_card) {
        const rc = ev.routed_card;
        const cands = (ev.top_candidates || [])
          .map((c, idx) => `<span class="cand-chip">#${idx + 1} ${esc(c.entity_name)} · ${c.score.toFixed(4)}</span>`)
          .join("");
        traceHtml = `
          <details class="memory-trace">
            <summary>
              <span>Routed Card: ${esc(rc.entity_name)} (${esc(rc.card_id)})</span>
              <span class="trace-meta">route ${ev.routing_ms} ms · score ${rc.score.toFixed(4)}</span>
            </summary>
            <div class="trace-card-body">${esc(rc.card_text)}</div>
            <div class="trace-footer">
              <div class="cand-group">${cands}</div>
              <button class="btn btn-danger-soft" type="button" data-delete-card-id="${esc(rc.card_id)}" data-delete-label="${esc(rc.entity_name)}">Unlearn Card</button>
            </div>
          </details>
        `;
      }
      return `
        <section class="answer-panel evolving">
          <div class="panel-head">
            <div class="panel-title">
              <span class="panel-name">Evolving Arm 6 · Lossless KV-Bank</span>
              <span class="panel-sub">Self-MaxSim Layer-20 Routing (zero external retriever)</span>
            </div>
            <span class="latency-tag">${ev.latency_ms} ms</span>
          </div>
          <div class="answer-text">${esc(ev.answer)}</div>
          ${traceHtml}
        </section>
      `;
    }

    async function sendPrompt() {
      if (!engineReady) return;
      const input = el("prompt-input");
      const q = input.value.trim();
      if (!q) return;

      const empty = el("empty-state");
      if (empty) empty.remove();

      const mode = el("mode-select").value;
      const maxTokens = parseInt(el("tokens-select").value, 10);
      const stream = el("chat-stream");

      const turn = document.createElement("div");
      turn.className = "turn";
      turn.innerHTML = `
        <div class="user-bubble">${esc(q)}</div>
        <div class="compare-grid ${mode === "both" ? "" : "single"}">
          <div class="loading-panel">
            <span class="spinner"></span>
            <span>Running frozen Gemma-3-1B inference…</span>
          </div>
        </div>
      `;
      stream.appendChild(turn);
      stream.scrollTop = stream.scrollHeight;

      input.value = "";
      el("send-btn").disabled = true;
      try {
        const res = await fetchJSON("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: q, mode, max_new_tokens: maxTokens }),
        });
        const grid = turn.querySelector(".compare-grid");
        let html = "";
        if (res.base) html += renderBasePanel(res.base);
        if (res.evolving) html += renderEvolvingPanel(res.evolving);
        grid.innerHTML = html;
        updateCardCount(res.active_cards);
      } catch (err) {
        const grid = turn.querySelector(".compare-grid");
        grid.innerHTML = `<div class="loading-panel" style="color:var(--danger);">Error: ${esc(err.message)}</div>`;
      } finally {
        el("send-btn").disabled = !engineReady;
        stream.scrollTop = stream.scrollHeight;
        input.focus();
      }
    }

    function closeDrawer() {
      el("memory-rail").classList.remove("open");
      el("drawer-backdrop").classList.remove("open");
    }

    el("mobile-menu-btn").onclick = () => {
      el("memory-rail").classList.toggle("open");
      el("drawer-backdrop").classList.toggle("open");
    };
    el("drawer-backdrop").onclick = closeDrawer;

    el("chat-stream").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-delete-card-id]");
      if (btn) {
        deleteCard(btn.getAttribute("data-delete-card-id"), btn.getAttribute("data-delete-label"));
      }
    });

    el("send-btn").onclick = sendPrompt;
    el("prompt-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendPrompt();
      }
    });
    el("clear-btn").onclick = () => { el("chat-stream").innerHTML = ""; };
    el("inject-btn").onclick = injectCard;
    el("reset-kb-btn").onclick = resetKB;
    el("prefill-demo-btn").onclick = () => {
      el("new-entity").value = "CardioNova (novacardib)";
      el("new-text").value = [
        "[FDA Novel Drug Approval | 2026-12-01]",
        "Drug: CardioNova (novacardib).",
        "Approved Indication: Oral therapy for refractory paroxysmal atrial flutter in adults.",
        "Recommended Dosage: 45 mg orally twice daily with meals; reduce to 30 mg twice daily if eGFR < 45 mL/min.",
        "Mechanism of Action: Selective ultrarapid delayed rectifier potassium channel (Kv1.5) blocker."
      ].join("\n");
      el("prompt-input").value = "What is the recommended dosage and mechanism of action of CardioNova?";
    };
    el("kb-search").addEventListener("input", (e) => {
      if (engineReady) loadCards(e.target.value);
    });

    pollStatus();
    pollTimer = setInterval(pollStatus, 1200);
  </script>
</body>
</html>
"""


def make_chat_handler(engine: Any):
    """Create a request handler bound to `engine` (works with real EvolvingChatEngine or mock in tests)."""

    class ChatRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html: str) -> None:
            raw = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send_html(CHAT_HTML)
                return
            if parsed.path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return
            if parsed.path == "/api/status":
                self._send_json(engine.get_status())
                return
            if parsed.path == "/api/cards":
                qs = urllib.parse.parse_qs(parsed.query)
                q = qs.get("q", [""])[0]
                limit = int(qs.get("limit", ["200"])[0])
                self._send_json({"cards": engine.list_cards(query=q, limit=limit)})
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            try:
                body = self._read_json_body()
                if parsed.path == "/api/chat":
                    res = engine.ask(
                        question=str(body.get("question", "")),
                        mode=body.get("mode", "both"),
                        max_new_tokens=int(body.get("max_new_tokens", 160)),
                    )
                    self._send_json(res)
                    return
                if parsed.path == "/api/cards":
                    res = engine.add_custom_card(
                        entity_name=str(body.get("entity_name", "")),
                        card_text=str(body.get("card_text", "")),
                        bucket=str(body.get("bucket", "custom")),
                    )
                    self._send_json(res, status=HTTPStatus.CREATED)
                    return
                if parsed.path == "/api/reset":
                    res = engine.reset_kb()
                    self._send_json(res)
                    return
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except RuntimeError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.SERVICE_UNAVAILABLE)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_DELETE(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path.startswith("/api/cards/"):
                card_id = urllib.parse.unquote(parsed.path[len("/api/cards/") :])
                try:
                    res = engine.delete_card(card_id)
                    self._send_json(res)
                except RuntimeError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.SERVICE_UNAVAILABLE)
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return ChatRequestHandler


def run_chat_server(
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    student_id: str = DEFAULT_STUDENT_ID,
    routing_layer: int = 20,
    fda_json: str | Path = DEFAULT_FDA_JSON,
    device_pref: str = "auto",
    open_browser: bool = True,
    async_init: bool = True,
    hf_token: Optional[str] = None,
) -> None:
    engine = EvolvingChatEngine(
        student_id=student_id,
        routing_layer=routing_layer,
        fda_json=fda_json,
        device_pref=device_pref,
        hf_token=hf_token,
        async_init=async_init,
    )
    server = ThreadingHTTPServer((host, port), make_chat_handler(engine))
    url = f"http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}"
    print(f"\n[Chat] Plato-KBLaM Workbench listening at {url} (bind={host}:{port})", flush=True)
    print("[Chat] Press Ctrl+C to stop.\n", flush=True)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Chat] Shutting down...")
    finally:
        server.server_close()


def main() -> None:
    in_space = bool(os.environ.get("SPACE_ID"))
    default_host = "0.0.0.0" if in_space else "127.0.0.1"
    default_port = int(os.environ.get("PORT", "7860"))
    default_model = os.environ.get("PLATO_MODEL_ID", DEFAULT_STUDENT_ID)
    default_layer = int(os.environ.get("PLATO_ROUTING_LAYER", "20"))
    default_device = os.environ.get("PLATO_DEVICE", "auto")

    p = argparse.ArgumentParser(
        description="Launch Plato-KBLaM side-by-side chat UI (MacBook Pro MPS / CUDA / HF Spaces)."
    )
    p.add_argument("--host", default=default_host)
    p.add_argument("--port", type=int, default=default_port)
    p.add_argument("--student-id", default=default_model)
    p.add_argument("--routing-layer", type=int, default=default_layer)
    p.add_argument("--fda-json", default=str(DEFAULT_FDA_JSON))
    p.add_argument("--device", default=default_device, choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--no-browser", action="store_true", default=in_space)
    p.add_argument("--sync-init", action="store_true", help="Wait for model/KV indexing before binding HTTP port.")
    args = p.parse_args()
    run_chat_server(
        host=args.host,
        port=args.port,
        student_id=args.student_id,
        routing_layer=args.routing_layer,
        fda_json=args.fda_json,
        device_pref=args.device,
        open_browser=not args.no_browser,
        async_init=not args.sync_init,
    )


if __name__ == "__main__":
    main()
