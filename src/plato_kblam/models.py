"""Unified model loader and residual-stream hooks for MedGemma-4B, Gemma-3-1B, and Llama-3.2-1B.

Supports both NVIDIA CUDA (RTX 3090 bf16) and Apple Silicon MPS (MacBook Pro M5 Pro 128 GB).
"""

from __future__ import annotations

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

    kwargs: dict = {
        "torch_dtype": prof.model_dtype,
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
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Extract (N, d_model) float32 CPU hidden states at `layer_idx` using chosen pooling mode."""
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id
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

        padded, mask, shifted_pos = [], [], []
        for ids, pos in zip(b_ids, b_pos):
            pad_len = max_len - len(ids)
            padded.append([pad_id] * pad_len + ids)
            mask.append([0] * pad_len + [1] * len(ids))
            shifted_pos.append(pad_len + pos)

        input_t = torch.tensor(padded, dtype=torch.long, device=device)
        mask_t = torch.tensor(mask, dtype=torch.long, device=device)

        store: dict[int, torch.Tensor] = {}
        with capture_layers_context(model, [layer_idx], store, detach=True, to_cpu=False):
            out = model(input_ids=input_t, attention_mask=mask_t, use_cache=False)

        h = store[layer_idx].float()  # (B, T, d)
        if pooling == "mean":
            m_f = mask_t.unsqueeze(-1).float()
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
