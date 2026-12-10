"""Interactive Side-by-Side Local Chat UI for Base Gemma-3-1B vs. Evolving Arm 6 KV-Bank.

Runs locally on macOS Apple Silicon (MPS) or CUDA/CPU with ZERO extra web dependencies
(uses Python's built-in `http.server.ThreadingHTTPServer`). Loads the frozen student model
ONCE into unified memory and runs BOTH:
  - Left pane:  Base `google/gemma-3-1b-it` (Zero-Shot, no external memory)
  - Right pane: Final Arm 6 (`self_maxsim` L20 + Shared-Prefix Lossless KV-Bank, K=1)

Supports live ~40 ms drug/protocol injection (`POST /api/cards`) and instant O(1) hot-swap
deletion (`DELETE /api/cards/<id>`) so you can watch evolving memory update and unlearn in real time.

Usage:
    python -m plato_kblam.chat_app
    python -m plato_kblam.chat_app --port 7860 --routing-layer 20
"""

from __future__ import annotations

import argparse
import json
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
from tqdm import tqdm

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
        "tag": "B1 Direct",
        "label": "Nereus (2025 FDA)",
        "question": "What is the active ingredient and FDA-approved indication for Nereus?",
    },
    {
        "tag": "B1 Dosing",
        "label": "Nereus Exact Dose",
        "question": "What is the FDA-approved recommended dosage and administration for Nereus (tradipitant)?",
    },
    {
        "tag": "B1 Mechanism",
        "label": "Nereus Mechanism",
        "question": "What is the pharmacological mechanism of action of Nereus (tradipitant)?",
    },
    {
        "tag": "B2 Override",
        "label": "Hospital Protocol v2026",
        "question": (
            "Under the updated Hospital Protocol v2026, what is the first-line medication and exact dose "
            "for uncomplicated community-acquired pneumonia (Hospital Protocol v2026)?"
        ),
    },
    {
        "tag": "B3 Vignette",
        "label": "Indirect Pain Vignette",
        "question": (
            "A 44-year-old man recovering from abdominoplasty has severe acute pain and a history of "
            "opioid use disorder. His physician wants a 2025 FDA-approved oral non-opioid analgesic that "
            "selectively blocks peripheral NaV1.8 sodium channels. Which medication and dosing schedule "
            "should be prescribed?"
        ),
    },
    {
        "tag": "B4 Refusal",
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
    """Thread-safe local engine hosting both Base Zero-Shot and Arm 6 KV-Bank on one frozen model."""

    def __init__(
        self,
        student_id: str = DEFAULT_STUDENT_ID,
        routing_layer: int = 20,
        fda_json: str | Path = DEFAULT_FDA_JSON,
        device_pref: str = "auto",
        hf_token: Optional[str] = None,
    ) -> None:
        self._lock = threading.Lock()
        self.student_id = student_id
        self.profile = resolve_runtime(device_pref)  # type: ignore[arg-type]

        print(
            f"[Chat] Loading {student_id} on {self.profile.hardware_name} "
            f"(dtype={self.profile.model_dtype})..."
        )
        self.model, self.tokenizer = load_model_and_tokenizer(
            student_id, profile=self.profile, hf_token=hf_token
        )
        self.device = next(self.model.parameters()).device
        self.num_layers = len(get_text_layers(self.model))
        self.routing_layer = min(int(routing_layer), self.num_layers - 1)
        self.target_layers = list(range(self.num_layers))
        self.stop_ids = get_stop_token_ids(self.model, self.tokenizer)

        kb_cfg = PlatoKBLaMConfig(
            base_model_id=student_id,
            injection_mode="plato_kv_bank",
            kb_layer_indices=self.target_layers,
            sep_query_head=False,
            top_k_kb=1,
        )
        self.wrappers = attach_rectangular_attention(self.model, kb_cfg, freeze_base=True)
        self.bank = PlatoRoutedKVBank(procrustes_map=None, target_layers=self.target_layers)
        self.prefix_ids = self.bank.prepare_shared_prefix(
            self.model, self.tokenizer, wrappers=self.wrappers
        )

        maxsim_dev = self.profile.device_type if self.profile.device_type in ("mps", "cuda") else None
        self.maxsim_index = TokenMaxSimIndex(
            center_by_card_mean=True,
            storage_dtype=np.float16,
            torch_device=maxsim_dev,
        )
        self.card_by_id: dict[str, MedicalCard] = {}

        bench = build_medevolve_benchmark(fda_json, seed=42)
        cards = bench["cards"]
        t0 = time.perf_counter()
        for card in tqdm(cards, desc="Indexing MedEvolve-KB into Arm 6 KV-Bank"):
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
            self.maxsim_index.add_card(card.card_id, card_toks)
            self.card_by_id[card.card_id] = card
        self.bank.precompute_k1_caches(self.model, keep_on_device=False)
        _sync_device(self.profile.device_type)
        elapsed = time.perf_counter() - t0
        self.mean_index_ms = round((elapsed / max(1, len(cards))) * 1000.0, 2)
        print(
            f"[Chat] Ready! Indexed {len(self.card_by_id)} cards in {elapsed:.1f}s "
            f"({self.mean_index_ms} ms/card)."
        )

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "student_id": self.student_id,
                "hardware": self.profile.hardware_name,
                "dtype": str(self.profile.model_dtype),
                "routing_layer": self.routing_layer,
                "active_cards": len(self.bank),
                "mean_index_ms_per_card": self.mean_index_ms,
                "examples": CURATED_EXAMPLES,
            }

    def list_cards(self, query: str = "", limit: int = 200) -> list[dict[str, Any]]:
        q = query.strip().lower()
        with self._lock:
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
        # Show custom cards first, then protocol overrides, then FDA drugs
        priority = {"custom": 0, "B2_counterfactual": 1, "B1_fda": 2}
        cards.sort(key=lambda c: (priority.get(c.bucket, 3), c.entity_name.lower()))
        return [_card_to_dict(c) for c in cards[:limit]]

    @torch.no_grad()
    def _route_self_maxsim(self, question: str, top_k: int = 3) -> tuple[list[tuple[MedicalCard, float]], float]:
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
            raise ValueError("Both entity_name and card_text are required.")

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
            removed_bank = self.bank.delete_card(cid)
            removed_idx = self.maxsim_index.delete_card(cid)
            self.card_by_id.pop(cid, None)
            return {
                "deleted": bool(removed_bank or removed_idx),
                "card_id": cid,
                "active_cards": len(self.bank),
            }


CHAT_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Plato-KBLaM · Side-by-Side Evolving Memory Chat</title>
  <style>
    :root {
      --bg: #0b1117;
      --panel: #111923;
      --panel-2: #16212e;
      --border: #243243;
      --text: #e6edf3;
      --muted: #8b9bb0;
      --accent: #10b981;
      --accent-soft: rgba(16, 185, 129, 0.14);
      --base-accent: #64748b;
      --base-soft: rgba(100, 116, 139, 0.14);
      --blue: #38bdf8;
      --danger: #f43f5e;
      --danger-soft: rgba(244, 63, 94, 0.14);
      --radius: 12px;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "Segoe UI", sans-serif;
    }
    * { box-sizing: border-box; }
    html, body {
      margin: 0; padding: 0; height: 100%;
      background: var(--bg); color: var(--text);
      font-family: var(--sans); font-size: 14px; line-height: 1.5;
    }
    .app {
      display: grid;
      grid-template-columns: 330px 1fr;
      grid-template-rows: 58px 1fr;
      height: 100vh;
      overflow: hidden;
    }
    header {
      grid-column: 1 / -1;
      display: flex; align-items: center; justify-content: space-between;
      padding: 0 20px;
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      gap: 12px;
    }
    .brand { display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 15px; }
    .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 10px var(--accent); }
    .pills { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .pill {
      font-size: 12px; padding: 4px 10px; border-radius: 999px;
      background: var(--panel-2); border: 1px solid var(--border); color: var(--muted);
    }
    .pill strong { color: var(--text); font-weight: 600; }
    .pill.live { border-color: rgba(16,185,129,0.45); color: #6ee7b7; background: var(--accent-soft); }

    .controls { display: flex; align-items: center; gap: 8px; }
    select, input, textarea {
      background: var(--panel-2); color: var(--text);
      border: 1px solid var(--border); border-radius: 8px;
      padding: 6px 10px; font-family: inherit; font-size: 13px;
    }
    select:focus, input:focus, textarea:focus { outline: none; border-color: var(--accent); }

    aside {
      background: var(--panel);
      border-right: 1px solid var(--border);
      display: flex; flex-direction: column;
      overflow-y: auto;
      padding: 14px;
      gap: 16px;
    }
    .section-title {
      font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em;
      color: var(--muted); font-weight: 600; margin-bottom: 8px;
      display: flex; align-items: center; justify-content: space-between;
    }
    .example-list { display: flex; flex-direction: column; gap: 6px; }
    .example-btn {
      text-align: left; width: 100%; cursor: pointer;
      background: var(--panel-2); color: var(--text);
      border: 1px solid var(--border); border-radius: 8px;
      padding: 8px 10px; font-size: 12.5px; transition: border-color .15s, background .15s;
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
    }
    .example-btn:hover { border-color: var(--accent); background: #1a2736; }
    .tag {
      font-size: 10.5px; font-weight: 600; padding: 2px 6px; border-radius: 5px;
      background: rgba(56, 189, 248, 0.14); color: var(--blue); white-space: nowrap;
    }

    .card-form {
      background: var(--panel-2); border: 1px solid var(--border);
      border-radius: 10px; padding: 10px; display: flex; flex-direction: column; gap: 8px;
    }
    .card-form textarea { min-height: 76px; resize: vertical; font-size: 12px; }
    .row { display: flex; gap: 6px; }
    .btn {
      cursor: pointer; border: none; border-radius: 8px; padding: 7px 12px;
      font-size: 12.5px; font-weight: 600; transition: opacity .15s, transform .05s;
    }
    .btn:active { transform: translateY(1px); }
    .btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-primary { background: var(--accent); color: #052e1e; }
    .btn-secondary { background: #223041; color: var(--text); border: 1px solid var(--border); }
    .btn-danger { background: var(--danger-soft); color: #fda4af; border: 1px solid rgba(244,63,94,0.35); padding: 4px 8px; font-size: 11px; }
    .btn-danger:hover { background: rgba(244,63,94,0.25); }
    .toast { font-size: 12px; color: #6ee7b7; min-height: 16px; }
    .toast.error { color: #fda4af; }

    .kb-list {
      display: flex; flex-direction: column; gap: 6px;
      max-height: 290px; overflow-y: auto; padding-right: 2px;
    }
    .kb-item {
      background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px;
      padding: 7px 9px; display: flex; align-items: center; justify-content: space-between; gap: 8px;
    }
    .kb-item-meta { min-width: 0; }
    .kb-item-name { font-weight: 600; font-size: 12.5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .kb-item-id { font-family: var(--mono); font-size: 10.5px; color: var(--muted); }

    main {
      display: flex; flex-direction: column; height: 100%; overflow: hidden;
    }
    .chat-stream {
      flex: 1; overflow-y: auto; padding: 20px 24px;
      display: flex; flex-direction: column; gap: 20px;
    }
    .empty-state {
      margin: auto; max-width: 680px; text-align: center; color: var(--muted);
      background: var(--panel); border: 1px dashed var(--border); border-radius: 16px;
      padding: 32px 28px;
    }
    .empty-state h2 { color: var(--text); margin: 0 0 8px; font-size: 19px; }
    .empty-state p { margin: 6px 0; font-size: 13.5px; }

    .turn { display: flex; flex-direction: column; gap: 10px; }
    .user-msg {
      align-self: flex-end; max-width: 78%;
      background: #1d3557; border: 1px solid #2b4c7e; color: #f0f6fc;
      padding: 10px 14px; border-radius: 14px 14px 4px 14px; font-size: 14px;
    }
    .compare-grid {
      display: grid; grid-template-columns: 1fr 1fr; gap: 14px;
    }
    .compare-grid.single { grid-template-columns: 1fr; }
    .model-card {
      background: var(--panel); border: 1px solid var(--border);
      border-radius: var(--radius); padding: 14px 16px;
      display: flex; flex-direction: column; gap: 10px;
    }
    .model-card.evolving {
      border-color: rgba(16, 185, 129, 0.45);
      box-shadow: 0 0 0 1px rgba(16, 185, 129, 0.12) inset;
    }
    .model-head {
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      padding-bottom: 8px; border-bottom: 1px solid var(--border);
    }
    .model-title { font-weight: 650; font-size: 13px; display: flex; align-items: center; gap: 8px; }
    .badge-base { background: var(--base-soft); color: #cbd5e1; padding: 2px 7px; border-radius: 6px; font-size: 11px; }
    .badge-arm6 { background: var(--accent-soft); color: #6ee7b7; padding: 2px 7px; border-radius: 6px; font-size: 11px; }
    .latency { font-family: var(--mono); font-size: 11.5px; color: var(--muted); }
    .answer-body { white-space: pre-wrap; font-size: 14px; color: var(--text); }

    details.route-box {
      background: var(--panel-2); border: 1px solid var(--border);
      border-radius: 8px; padding: 8px 10px; font-size: 12px;
    }
    details.route-box summary {
      cursor: pointer; color: #6ee7b7; font-weight: 500;
      display: flex; align-items: center; justify-content: space-between; list-style: none;
    }
    .route-card-text {
      margin-top: 8px; padding: 8px; background: var(--bg);
      border-radius: 6px; font-family: var(--mono); font-size: 11.5px;
      color: #cbd5e1; white-space: pre-wrap; max-height: 180px; overflow-y: auto;
    }
    .cand-row {
      margin-top: 8px; display: flex; gap: 6px; flex-wrap: wrap; align-items: center;
      justify-content: space-between;
    }
    .cand-pill {
      font-family: var(--mono); font-size: 11px; padding: 2px 7px;
      border-radius: 5px; background: var(--bg); border: 1px solid var(--border); color: var(--muted);
    }

    .composer {
      border-top: 1px solid var(--border);
      background: var(--panel);
      padding: 12px 20px;
      display: flex; gap: 10px; align-items: flex-end;
    }
    .composer textarea {
      flex: 1; min-height: 44px; max-height: 140px; resize: none;
      padding: 10px 12px; font-size: 14px; border-radius: 10px;
    }
    .spinner {
      display: inline-block; width: 13px; height: 13px;
      border: 2px solid rgba(16,185,129,0.25); border-top-color: var(--accent);
      border-radius: 50%; animation: spin .7s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    @media (max-width: 960px) {
      .app { grid-template-columns: 1fr; }
      aside { display: none; }
      .compare-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="app">
    <header>
      <div class="brand">
        <span class="dot"></span>
        <span>Plato-KBLaM · Side-by-Side Chat</span>
      </div>
      <div class="pills">
        <span class="pill" id="pill-model">Loading model…</span>
        <span class="pill" id="pill-hw">…</span>
        <span class="pill live" id="pill-cards"><strong>—</strong> cards in KV-Bank</span>
      </div>
      <div class="controls">
        <select id="mode-select" title="Comparison mode">
          <option value="both" selected>Compare Side-by-Side</option>
          <option value="evolving">Arm 6 Evolving Only</option>
          <option value="base">Base Zero-Shot Only</option>
        </select>
        <select id="tokens-select" title="Max generated tokens">
          <option value="128">128 tok</option>
          <option value="160" selected>160 tok</option>
          <option value="256">256 tok</option>
        </select>
        <button class="btn btn-secondary" id="clear-btn">Clear</button>
      </div>
    </header>

    <aside>
      <div>
        <div class="section-title">1-Click Clinical Test Prompts</div>
        <div class="example-list" id="example-list"></div>
      </div>

      <div>
        <div class="section-title">
          <span>Live Memory Injection (~40 ms)</span>
          <button class="btn btn-secondary" id="prefill-demo-btn" style="padding:2px 7px;font-size:11px;">Demo Drug</button>
        </div>
        <div class="card-form">
          <input id="new-entity" placeholder="Drug or protocol name (e.g. CardioNova)" />
          <textarea id="new-text" placeholder="Clinical update text (indication, exact mg dose, schedule, mechanism)…"></textarea>
          <div class="row">
            <button class="btn btn-primary" id="inject-btn" style="flex:1;">+ Inject into KV-Bank</button>
          </div>
          <div class="toast" id="inject-toast"></div>
        </div>
      </div>

      <div style="flex:1; display:flex; flex-direction:column; min-height:0;">
        <div class="section-title">
          <span>Active KV-Bank Cards</span>
          <span id="kb-count-label">—</span>
        </div>
        <input id="kb-search" placeholder="Search 2025-2026 FDA drugs or protocols…" style="margin-bottom:8px; width:100%;" />
        <div class="kb-list" id="kb-list"></div>
      </div>
    </aside>

    <main>
      <div class="chat-stream" id="chat-stream">
        <div class="empty-state" id="empty-state">
          <h2>Compare Base Gemma-3-1B vs. Evolving Arm 6 KV-Bank</h2>
          <p>Ask about any <strong>2025–2026 FDA novel drug approval</strong>, <strong>Hospital Protocol v2026 override</strong>, or <strong>indirect patient vignette</strong> — or inject your own brand-new drug in ~40 ms on the left and query it immediately.</p>
          <p style="font-size:12.5px; color:#6ee7b7;">Zero external search model · Zero fine-tuning · Instant O(1) deletion · 0% forgetting</p>
        </div>
      </div>

      <div class="composer">
        <textarea id="prompt-input" placeholder="Ask about a 2025–2026 FDA drug, exact dosage, mechanism, or clinical vignette… (Enter to send)"></textarea>
        <button class="btn btn-primary" id="send-btn" style="height:44px; padding:0 20px;">Send</button>
      </div>
    </main>
  </div>

  <script>
    const el = (id) => document.getElementById(id);
    const esc = (s) => String(s ?? "")
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");

    async function fetchJSON(url, opts = {}) {
      const res = await fetch(url, opts);
      const raw = await res.text();
      let data = {};
      try {
        data = raw ? JSON.parse(raw) : {};
      } catch (_e) {
        if (!res.ok) throw new Error(raw.slice(0, 160) || `HTTP ${res.status}`);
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

    async function loadStatus() {
      const st = await fetchJSON("/api/status");
      el("pill-model").innerHTML = `<strong>${esc(st.student_id)}</strong> · L${st.routing_layer}`;
      el("pill-hw").textContent = st.hardware;
      updateCardCount(st.active_cards);

      const list = el("example-list");
      list.innerHTML = "";
      for (const ex of st.examples || []) {
        const b = document.createElement("button");
        b.className = "example-btn";
        b.innerHTML = `<span>${esc(ex.label)}</span><span class="tag">${esc(ex.tag)}</span>`;
        b.onclick = () => {
          el("prompt-input").value = ex.question;
          sendPrompt();
        };
        list.appendChild(b);
      }
    }

    function updateCardCount(n) {
      el("pill-cards").innerHTML = `<strong>${n}</strong> cards in KV-Bank`;
      el("kb-count-label").textContent = `${n} active`;
    }

    async function loadCards(q = "") {
      const data = await fetchJSON(`/api/cards?q=${encodeURIComponent(q)}&limit=150`);
      const container = el("kb-list");
      container.innerHTML = "";
      for (const c of data.cards) {
        const div = document.createElement("div");
        div.className = "kb-item";
        div.innerHTML = `
          <div class="kb-item-meta">
            <div class="kb-item-name" title="${esc(c.entity_name)}">${esc(c.entity_name)}</div>
            <div class="kb-item-id">${esc(c.card_id)} · ${esc(c.bucket)}</div>
          </div>
          <button class="btn btn-danger" title="Delete card instantly (0% retraining)">Del</button>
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
          setToast(`Deleted "${label || cardId}" instantly (hot-swap unlearning).`, false);
          loadCards(el("kb-search").value);
        }
      } catch (err) {
        setToast(`Delete error: ${err.message}`, true);
      }
    }

    async function injectCard() {
      const name = el("new-entity").value.trim();
      const text = el("new-text").value.trim();
      if (!name || !text) {
        setToast("Enter both a name and clinical update text.", true);
        return;
      }
      el("inject-btn").disabled = true;
      setToast("Encoding KV block…", false);
      try {
        const res = await fetchJSON("/api/cards", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ entity_name: name, card_text: text, bucket: "custom" }),
        });
        updateCardCount(res.active_cards);
        setToast(`Indexed "${name}" in ${res.index_ms} ms! Ask about it now.`, false);
        el("new-entity").value = "";
        el("new-text").value = "";
        loadCards(el("kb-search").value);
      } catch (err) {
        setToast(`Error: ${err.message}`, true);
      } finally {
        el("inject-btn").disabled = false;
      }
    }

    function renderEvolvingPanel(ev) {
      let routeHtml = "";
      if (ev.routed_card) {
        const rc = ev.routed_card;
        const cands = (ev.top_candidates || [])
          .map((c, idx) => `<span class="cand-pill">#${idx+1} ${esc(c.entity_name)} (${c.score.toFixed(4)})</span>`)
          .join("");
        routeHtml = `
          <details class="route-box">
            <summary>
              <span>Routed Card: <strong>${esc(rc.entity_name)}</strong> (${esc(rc.card_id)})</span>
              <span class="latency">route ${ev.routing_ms} ms · score ${rc.score.toFixed(4)}</span>
            </summary>
            <div class="route-card-text">${esc(rc.card_text)}</div>
            <div class="cand-row">
              <div style="display:flex;gap:5px;flex-wrap:wrap;">${cands}</div>
              <button class="btn btn-danger" data-delete-card-id="${esc(rc.card_id)}" data-delete-label="${esc(rc.entity_name)}">Delete card &amp; test unlearning</button>
            </div>
          </details>
        `;
      }
      return `
        <div class="model-card evolving">
          <div class="model-head">
            <div class="model-title"><span class="badge-arm6">Evolving Arm 6</span> Lossless KV-Bank (self_maxsim L20)</div>
            <div class="latency">${ev.latency_ms} ms</div>
          </div>
          <div class="answer-body">${esc(ev.answer)}</div>
          ${routeHtml}
        </div>
      `;
    }

    function renderBasePanel(base) {
      return `
        <div class="model-card">
          <div class="model-head">
            <div class="model-title"><span class="badge-base">Base Model</span> Frozen Gemma-3-1B-IT (Zero-Shot)</div>
            <div class="latency">${base.latency_ms} ms</div>
          </div>
          <div class="answer-body">${esc(base.answer)}</div>
        </div>
      `;
    }

    async function sendPrompt() {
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
        <div class="user-msg">${esc(q)}</div>
        <div class="compare-grid ${mode === "both" ? "" : "single"}">
          <div class="model-card" style="grid-column:1/-1; color:var(--muted); display:flex; flex-direction:row; align-items:center; gap:10px;">
            <span class="spinner"></span> Running inference on Apple Silicon…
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
        grid.innerHTML = `<div class="model-card" style="color:#fda4af;">Error: ${esc(err.message)}</div>`;
      } finally {
        el("send-btn").disabled = false;
        stream.scrollTop = stream.scrollHeight;
        input.focus();
      }
    }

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
    el("kb-search").addEventListener("input", (e) => loadCards(e.target.value));

    loadStatus()
      .then(() => loadCards())
      .catch((err) => {
        el("pill-model").textContent = `Connection error: ${err.message}`;
      });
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
            # Keep terminal output concise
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
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_DELETE(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path.startswith("/api/cards/"):
                card_id = urllib.parse.unquote(parsed.path[len("/api/cards/") :])
                res = engine.delete_card(card_id)
                self._send_json(res)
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
    hf_token: Optional[str] = None,
) -> None:
    engine = EvolvingChatEngine(
        student_id=student_id,
        routing_layer=routing_layer,
        fda_json=fda_json,
        device_pref=device_pref,
        hf_token=hf_token,
    )
    server = ThreadingHTTPServer((host, port), make_chat_handler(engine))
    url = f"http://{host}:{port}"
    print(f"\n[Chat] Side-by-Side Playground running at {url}")
    print("[Chat] Press Ctrl+C to stop.\n")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Chat] Shutting down...")
    finally:
        server.server_close()


def main() -> None:
    p = argparse.ArgumentParser(
        description="Launch local side-by-side chat UI comparing Base Gemma-3-1B vs. Evolving Arm 6 KV-Bank."
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--student-id", default=DEFAULT_STUDENT_ID)
    p.add_argument("--routing-layer", type=int, default=20)
    p.add_argument("--fda-json", default=str(DEFAULT_FDA_JSON))
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab on startup.")
    args = p.parse_args()
    run_chat_server(
        host=args.host,
        port=args.port,
        student_id=args.student_id,
        routing_layer=args.routing_layer,
        fda_json=args.fda_json,
        device_pref=args.device,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
