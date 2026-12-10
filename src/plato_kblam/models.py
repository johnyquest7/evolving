"""Unified model loader and residual-stream hooks for MedGemma-4B, Gemma-3-1B, and Llama-3.2-1B.

Supports both NVIDIA CUDA (RTX 3090 bf16) and Apple Silicon MPS (MacBook Pro M5 Pro 128 GB).
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from typing import Iterator, Literal, Optional, Sequence

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from plato_kblam.device import RuntimeProfile, get_hf_token, resolve_runtime

try:
    from transformers import AutoModelForImageTextToText
except ImportError:  # pragma: no cover
    AutoModelForImageTextToText = None  # type: ignore

DEFAULT_DONOR_ID = "google/medgemma-1.5-4b-it"
DEFAULT_STUDENT_ID = "google/gemma-3-1b-it"
DEFAULT_LLAMA_STUDENT_ID = "meta-llama/Llama-3.2-1B-Instruct"

PoolingMode = Literal["last", "mean", "subject_last"]


def get_text_layers(model: nn.Module) -> nn.ModuleList:
    """Resolve transformer decoder layers across Gemma-3 multimodal, Gemma-3 text, Llama-3, and PEFT."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    candidate_paths = [
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("transformer", "h"),
    ]
    for path in candidate_paths:
        obj = base
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return obj
    raise AttributeError(f"Could not locate decoder layers on {type(base).__name__}")


def get_text_config(model: nn.Module):
    cfg = model.config
    return getattr(cfg, "text_config", cfg)


def load_model_and_tokenizer(
    model_id: str,
    *,
    profile: Optional[RuntimeProfile] = None,
    hf_token: Optional[str] = None,
    attn_implementation: Optional[str] = None,
):
    """Load donor or student model safely onto CUDA (RTX 3090) or MPS (MacBook M5 Pro)."""
    prof = profile or resolve_runtime("auto")
    token = get_hf_token(hf_token)

    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    import transformers as _tf

    tf_major = int(str(getattr(_tf, "__version__", "4")).split(".")[0])
    dtype_key = "dtype" if tf_major >= 5 else "torch_dtype"
    kwargs: dict = {
        dtype_key: prof.model_dtype,
        "token": token,
    }
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation

    is_multimodal_medgemma = "medgemma" in model_id.lower() and "text" not in model_id.lower()
    if is_multimodal_medgemma and AutoModelForImageTextToText is not None:
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        except ValueError:
            if AutoModelForImageTextToText is None:
                raise
            model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)

    model = model.to(prof.device)
    model.eval()
    return model, tokenizer


CHAT_TURN_END_TOKENS: tuple[str, ...] = ("<end_of_turn>", "<|eot_id|>", "<|im_end|>")


def format_chat_prompt(
    tokenizer,
    user_text: str,
    system_text: Optional[str] = None,
) -> tuple[str, bool]:
    """Render an instruction prompt with `tokenizer.apply_chat_template` when available.

    Uses a single user turn containing `system_text + user_text` so it works identically across
    Gemma-3-IT, MedGemma, Llama-3-Instruct, and Qwen without template system-role errors.
    Returns `(rendered_prompt, used_chat_template)`.
    """
    content = f"{system_text.strip()}\n\n{user_text.strip()}" if system_text else user_text.strip()
    if getattr(tokenizer, "chat_template", None) and hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
            )
            return rendered, True
        except Exception:
            pass
    return f"{content}\nAnswer:", False


def encode_chat_prompt(
    tokenizer,
    user_text: str,
    system_text: Optional[str] = None,
    *,
    device: Optional[torch.device] = None,
):
    """Tokenize a chat-formatted prompt without duplicating `<bos>` when already added by template."""
    rendered, used_template = format_chat_prompt(tokenizer, user_text, system_text=system_text)
    bos = getattr(tokenizer, "bos_token", None)
    add_special = not (used_template and isinstance(bos, str) and len(bos) > 0 and rendered.startswith(bos))
    enc = tokenizer(rendered, return_tensors="pt", add_special_tokens=add_special)
    if device is not None:
        enc = enc.to(device)
    return enc


def get_stop_token_ids(model: Optional[nn.Module], tokenizer) -> list[int] | int | None:
    """Return all valid stop/EOS token IDs including Gemma-3 `<end_of_turn>` and Llama-3 `<|eot_id|>`."""
    ids: list[int] = []

    def _add(val) -> None:
        if isinstance(val, int) and val >= 0 and val not in ids:
            ids.append(val)
        elif isinstance(val, (list, tuple, set)):
            for x in val:
                if isinstance(x, int) and x >= 0 and x not in ids:
                    ids.append(x)

    gen_cfg = getattr(model, "generation_config", None) if model is not None else None
    if gen_cfg is not None:
        _add(getattr(gen_cfg, "eos_token_id", None))
    _add(getattr(tokenizer, "eos_token_id", None))

    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    added = getattr(tokenizer, "added_tokens_encoder", {}) or {}
    unk_id = getattr(tokenizer, "unk_token_id", None)
    for tok_str in CHAT_TURN_END_TOKENS:
        tid = None
        if tok_str in vocab:
            tid = vocab[tok_str]
        elif tok_str in added:
            tid = added[tok_str]
        elif not vocab and hasattr(tokenizer, "convert_tokens_to_ids"):
            cand = tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(cand, int) and cand >= 0 and cand != unk_id:
                tid = cand
        _add(tid)

    if not ids:
        return None
    return ids if len(ids) > 1 else ids[0]


def get_primary_turn_end_token_id(model: Optional[nn.Module], tokenizer) -> int:
    """Return the chat turn-end token ID (`<end_of_turn>` / `<|eot_id|>`) for SFT/KBLaM labels, else EOS."""
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    added = getattr(tokenizer, "added_tokens_encoder", {}) or {}
    for tok_str in CHAT_TURN_END_TOKENS:
        if tok_str in vocab and isinstance(vocab[tok_str], int):
            return int(vocab[tok_str])
        if tok_str in added and isinstance(added[tok_str], int):
            return int(added[tok_str])
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        return eos
    stop = get_stop_token_ids(model, tokenizer)
    if isinstance(stop, list) and stop:
        return int(stop[0])
    if isinstance(stop, int):
        return stop
    return 0


def _unpack_layer_output(output):
    if isinstance(output, tuple):
        return output[0], True
    return output, False


@contextmanager
def capture_layers_context(
    model: nn.Module,
    layer_indices: Sequence[int],
    store: dict[int, torch.Tensor],
    *,
    detach: bool = True,
    to_cpu: bool = False,
) -> Iterator[None]:
    """Capture post-layer residual hidden states via forward hooks."""
    layers = get_text_layers(model)
    handles = []

    def _make_hook(idx: int):
        def _hook(_module, _inputs, output):
            hidden, _ = _unpack_layer_output(output)
            h = hidden.detach() if detach else hidden
            if to_cpu:
                h = h.float().cpu()
            store[idx] = h
        return _hook

    for idx in layer_indices:
        handles.append(layers[idx].register_forward_hook(_make_hook(idx)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def find_subject_last_token_index(tokenizer, prompt: str, subject: str) -> tuple[list[int], int]:
    """Find the token index of the final token overlapping `subject` in `prompt`."""
    char_start = prompt.rfind(subject)
    if char_start == -1:
        ids = tokenizer.encode(prompt, add_special_tokens=True)
        return ids, max(0, len(ids) - 1)
    char_end = char_start + len(subject)
    try:
        enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=True)
        ids = enc["input_ids"]
        offsets = enc.get("offset_mapping")
        if offsets is not None:
            matched = None
            for idx, (s, e) in enumerate(offsets):
                if e > char_start and s < char_end:
                    matched = idx
            if matched is not None:
                return ids, matched
    except Exception:
        pass
    ids = tokenizer.encode(prompt, add_special_tokens=True)
    prefix = tokenizer.encode(prompt[:char_end], add_special_tokens=True)
    return ids, max(0, min(len(ids) - 1, len(prefix) - 1))


@torch.no_grad()
def extract_hidden_states(
    model: nn.Module,
    tokenizer,
    prompts: Sequence[str],
    layer_idx: int,
    *,
    pooling: PoolingMode = "last",
    subjects: Optional[Sequence[str]] = None,
    batch_size: int = 8,
    return_next_logits: bool = False,
    exclude_bos: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Extract (N, d_model) float32 CPU hidden states at `layer_idx` using chosen pooling mode.

    When `pooling == "mean"` and `exclude_bos=True` (default), masks out leading `<bos>` tokens
    so Gemma-3 / MedGemma massive-activation attention sinks do not dominate the mean vector.
    """
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id
    bos_id = getattr(tokenizer, "bos_token_id", None)
    n = len(prompts)

    all_ids: list[list[int]] = []
    subj_pos: list[int] = []
    for i, p in enumerate(prompts):
        if pooling == "subject_last" and subjects is not None:
            ids, pos = find_subject_last_token_index(tokenizer, p, subjects[i])
        else:
            ids = tokenizer.encode(p, add_special_tokens=True)
            pos = max(0, len(ids) - 1)
        all_ids.append(ids)
        subj_pos.append(pos)

    states_out: list[torch.Tensor] = []
    logits_out: list[torch.Tensor] = []

    for start in range(0, n, batch_size):
        b_ids = all_ids[start : start + batch_size]
        b_pos = subj_pos[start : start + batch_size]
        max_len = max(len(x) for x in b_ids)

        padded, mask, pool_mask, shifted_pos = [], [], [], []
        for ids, pos in zip(b_ids, b_pos):
            pad_len = max_len - len(ids)
            padded.append([pad_id] * pad_len + ids)
            m_row = [0] * pad_len + [1] * len(ids)
            mask.append(m_row)
            pm_row = list(m_row)
            if exclude_bos and len(ids) > 1 and bos_id is not None and ids[0] == bos_id:
                pm_row[pad_len] = 0
            pool_mask.append(pm_row)
            shifted_pos.append(pad_len + pos)

        input_t = torch.tensor(padded, dtype=torch.long, device=device)
        mask_t = torch.tensor(mask, dtype=torch.long, device=device)
        pool_mask_t = torch.tensor(pool_mask, dtype=torch.long, device=device)

        store: dict[int, torch.Tensor] = {}
        with capture_layers_context(model, [layer_idx], store, detach=True, to_cpu=False):
            out = model(input_ids=input_t, attention_mask=mask_t, use_cache=False)

        h = store[layer_idx].float()  # (B, T, d)
        if pooling == "mean":
            m_f = pool_mask_t.unsqueeze(-1).float()
            pooled = (h * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
        elif pooling == "subject_last":
            idx_b = torch.arange(len(b_ids), device=device)
            idx_t = torch.tensor(shifted_pos, dtype=torch.long, device=device)
            pooled = h[idx_b, idx_t, :]
        else:  # "last" (left-padded so -1 is always final real token)
            pooled = h[:, -1, :]

        states_out.append(pooled.cpu())
        if return_next_logits:
            logits_out.append(out.logits[:, -1, :].float().cpu())

    states_cat = torch.cat(states_out, dim=0)
    logits_cat = torch.cat(logits_out, dim=0) if return_next_logits else None
    return states_cat, logits_cat


@torch.no_grad()
def extract_multi_layer_states(
    model: nn.Module,
    tokenizer,
    prompts: Sequence[str],
    layer_indices: Sequence[int],
    *,
    batch_size: int = 8,
    exclude_bos: bool = True,
    return_token_states: bool = False,
) -> dict:
    """Single-pass extraction of `<bos>`-free mean states, last-token states, and optional token states.

    Capturing multiple layers + both pooling modes in one forward pass costs zero extra compute and
    provides token-norm telemetry to diagnose attention-sink outliers (e.g., Gemma-3 Layer 24).
    """
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id
    bos_id = getattr(tokenizer, "bos_token_id", None)
    layers_list = sorted(set(int(i) for i in layer_indices))

    all_ids = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]
    mean_acc: dict[int, list[torch.Tensor]] = {l: [] for l in layers_list}
    last_acc: dict[int, list[torch.Tensor]] = {l: [] for l in layers_list}
    tok_acc: dict[int, list[torch.Tensor]] = {l: [] for l in layers_list}
    bos_norms: dict[int, list[float]] = {l: [] for l in layers_list}
    non_bos_norms: dict[int, list[torch.Tensor]] = {l: [] for l in layers_list}
    token_counts: list[int] = []

    for start in range(0, len(all_ids), batch_size):
        b_ids = all_ids[start : start + batch_size]
        max_len = max(len(x) for x in b_ids)

        padded, mask, pool_mask, bos_positions = [], [], [], []
        for ids in b_ids:
            pad_len = max_len - len(ids)
            padded.append([pad_id] * pad_len + ids)
            m_row = [0] * pad_len + [1] * len(ids)
            mask.append(m_row)
            pm_row = list(m_row)
            has_bos = exclude_bos and len(ids) > 1 and bos_id is not None and ids[0] == bos_id
            if has_bos:
                pm_row[pad_len] = 0
                bos_positions.append(pad_len)
            else:
                bos_positions.append(-1)
            pool_mask.append(pm_row)
            token_counts.append(sum(pm_row))

        input_t = torch.tensor(padded, dtype=torch.long, device=device)
        mask_t = torch.tensor(mask, dtype=torch.long, device=device)
        pool_mask_t = torch.tensor(pool_mask, dtype=torch.long, device=device)

        store: dict[int, torch.Tensor] = {}
        with capture_layers_context(model, layers_list, store, detach=True, to_cpu=False):
            model(input_ids=input_t, attention_mask=mask_t, use_cache=False)

        pm_bool = pool_mask_t.bool()
        m_f = pool_mask_t.unsqueeze(-1).float()
        denom = m_f.sum(dim=1).clamp_min(1.0)

        for l in layers_list:
            h = store[l].float()  # (B, T, d)
            mean_acc[l].append(((h * m_f).sum(dim=1) / denom).cpu())
            last_acc[l].append(h[:, -1, :].cpu())

            norms = h.norm(dim=-1)  # (B, T)
            for row_i, bp in enumerate(bos_positions):
                if bp >= 0:
                    bos_norms[l].append(float(norms[row_i, bp].item()))
            non_bos_norms[l].append(norms[pm_bool].cpu())
            if return_token_states:
                tok_acc[l].append(h[pm_bool].cpu())

    norm_stats: dict[int, dict[str, float | None]] = {}
    for l in layers_list:
        nb = torch.cat(non_bos_norms[l], dim=0) if non_bos_norms[l] else torch.zeros(1)
        bos_med = float(torch.tensor(bos_norms[l]).median().item()) if bos_norms[l] else None
        norm_stats[l] = {
            "bos_norm_median": round(bos_med, 2) if bos_med is not None else None,
            "non_bos_norm_median": round(float(nb.median().item()), 2),
            "non_bos_norm_p99": round(float(torch.quantile(nb, 0.99).item()), 2),
        }

    return {
        "mean": {l: torch.cat(mean_acc[l], dim=0) for l in layers_list},
        "last": {l: torch.cat(last_acc[l], dim=0) for l in layers_list},
        "tokens": {l: torch.cat(tok_acc[l], dim=0) for l in layers_list} if return_token_states else None,
        "token_counts": token_counts,
        "norm_stats": norm_stats,
    }


def find_word_end_token_indices(
    tokenizer,
    text: str,
    *,
    exclude_bos: bool = True,
) -> tuple[list[int], list[Optional[int]]]:
    """Map every whitespace-delimited word in `text` to its final overlapping non-BOS token index.

    Enables N >> k token/word-level Procrustes calibration between models with *different*
    tokenizers (e.g., Gemma-3 SentencePiece <-> Llama-3 tiktoken BPE) because both causal
    transformers assemble the complete contextualized word representation at its final subword.
    """
    word_spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    bos_id = getattr(tokenizer, "bos_token_id", None)

    try:
        enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=True)
        ids = list(enc["input_ids"])
        offsets = enc.get("offset_mapping")
    except Exception:
        ids = list(tokenizer.encode(text, add_special_tokens=True))
        offsets = None

    if offsets is None or len(offsets) != len(ids):
        return ids, [None] * len(word_spans)

    has_bos = exclude_bos and len(ids) > 1 and bos_id is not None and ids[0] == bos_id
    word_tok_indices: list[Optional[int]] = []
    for cs, ce in word_spans:
        matched: Optional[int] = None
        for idx, span in enumerate(offsets):
            if has_bos and idx == 0:
                continue
            s, e = int(span[0]), int(span[1])
            if e <= s:
                continue
            if e > cs and s < ce:
                matched = idx
        word_tok_indices.append(matched)
    return ids, word_tok_indices


@torch.no_grad()
def extract_word_end_states(
    model: nn.Module,
    tokenizer,
    prompts: Sequence[str],
    layer_indices: Sequence[int],
    *,
    batch_size: int = 16,
    exclude_bos: bool = True,
) -> dict:
    """Extract per-word final-subword hidden states across `layer_indices` for cross-tokenizer alignment.

    Returns a dict with:
      - `word_states`: `{layer_idx: Tensor(N_total_words, d)}` (zero vector where valid_mask is False)
      - `valid_mask`: `list[bool]` of length `N_total_words`
      - `word_counts`: `list[int]` number of words per prompt
      - `mean`: `{layer_idx: Tensor(N_prompts, d)}` `<bos>`-free mean states (fallback / audit)
    """
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id
    bos_id = getattr(tokenizer, "bos_token_id", None)
    layers_list = sorted(set(int(i) for i in layer_indices))

    all_ids: list[list[int]] = []
    all_word_idx: list[list[Optional[int]]] = []
    word_counts: list[int] = []
    valid_mask: list[bool] = []

    for p in prompts:
        ids, w_idx = find_word_end_token_indices(tokenizer, p, exclude_bos=exclude_bos)
        all_ids.append(ids)
        all_word_idx.append(w_idx)
        word_counts.append(len(w_idx))
        valid_mask.extend(w is not None for w in w_idx)

    word_acc: dict[int, list[torch.Tensor]] = {l: [] for l in layers_list}
    mean_acc: dict[int, list[torch.Tensor]] = {l: [] for l in layers_list}

    for start in range(0, len(all_ids), batch_size):
        b_ids = all_ids[start : start + batch_size]
        b_widx = all_word_idx[start : start + batch_size]
        max_len = max(len(x) for x in b_ids)

        padded, mask, pool_mask, pad_lens = [], [], [], []
        for ids in b_ids:
            pad_len = max_len - len(ids)
            pad_lens.append(pad_len)
            padded.append([pad_id] * pad_len + ids)
            m_row = [0] * pad_len + [1] * len(ids)
            mask.append(m_row)
            pm_row = list(m_row)
            if exclude_bos and len(ids) > 1 and bos_id is not None and ids[0] == bos_id:
                pm_row[pad_len] = 0
            pool_mask.append(pm_row)

        input_t = torch.tensor(padded, dtype=torch.long, device=device)
        mask_t = torch.tensor(mask, dtype=torch.long, device=device)
        pool_mask_t = torch.tensor(pool_mask, dtype=torch.long, device=device)

        store: dict[int, torch.Tensor] = {}
        with capture_layers_context(model, layers_list, store, detach=True, to_cpu=False):
            model(input_ids=input_t, attention_mask=mask_t, use_cache=False)

        m_f = pool_mask_t.unsqueeze(-1).float()
        denom = m_f.sum(dim=1).clamp_min(1.0)

        for l in layers_list:
            h = store[l].float()  # (B, T, d)
            mean_acc[l].append(((h * m_f).sum(dim=1) / denom).cpu())

            d_model = h.shape[-1]
            rows_b = []
            for row_i, (pad_len, w_list) in enumerate(zip(pad_lens, b_widx)):
                if not w_list:
                    continue
                gather_idx = [pad_len + w if w is not None else 0 for w in w_list]
                gathered = h[row_i, gather_idx, :].cpu()
                for wi, w in enumerate(w_list):
                    if w is None:
                        gathered[wi].zero_()
                rows_b.append(gathered)
            if rows_b:
                word_acc[l].append(torch.cat(rows_b, dim=0))
            else:
                word_acc[l].append(torch.zeros((0, d_model), dtype=torch.float32))

    return {
        "word_states": {l: torch.cat(word_acc[l], dim=0) for l in layers_list},
        "valid_mask": valid_mask,
        "word_counts": word_counts,
        "mean": {l: torch.cat(mean_acc[l], dim=0) for l in layers_list},
    }


def pair_cross_tokenizer_word_states(
    states_a: torch.Tensor,
    valid_a: Sequence[bool],
    states_b: torch.Tensor,
    valid_b: Sequence[bool],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select jointly valid word-end state pairs between two different tokenizers."""
    if len(valid_a) != len(valid_b):
        raise ValueError(f"Word count mismatch between tokenizers: {len(valid_a)} vs {len(valid_b)}.")
    keep = [i for i, (va, vb) in enumerate(zip(valid_a, valid_b)) if va and vb]
    if not keep:
        return states_a[:0], states_b[:0]
    idx = torch.tensor(keep, dtype=torch.long)
    return states_a[idx], states_b[idx]
