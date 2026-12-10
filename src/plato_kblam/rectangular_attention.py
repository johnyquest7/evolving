"""Version-resilient Rectangular Attention wrapper for Gemma-3-1B-IT and Llama-3.2-1B-Instruct.

Instead of fork-copying 1,200 lines of HuggingFace `modeling_llama.py` or `modeling_gemma3.py`
(which breaks across `transformers` releases), this module wraps each target decoder layer's
existing `self_attn` module cleanly:

1. **Bit-exact base equivalence:** When no active KB context is set (`active_kb is None`),
   forwards directly to `self.orig_attn(...)` untouched.
2. **Gemma-3 native compatibility:** Preserves `q_norm`, `k_norm`, 1-KV-head GQA (`head_dim=256`),
   `bfloat16` safety, and explicitly EXEMPTS the rectangular KB prefix from Gemma-3's
   512-token local sliding-window mask!
3. **Llama-3 native compatibility:** Preserves GQA (`num_kv_heads=8`, `head_dim=64`) and
   modern `position_embeddings=(cos, sin)` RoPE without brittle custom RoPE subclasses.
4. **Clean `model.generate()` support:** Prepends KB K/V ONLY inside attention computation
   after `past_key_value.update(...)`, so KB tokens are never duplicated into the KV cache.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from plato_kblam.kblam_config import PlatoKBLaMConfig
from plato_kblam.models import get_text_layers


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cos.ndim == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    elif cos.ndim == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    bsz, n_kv, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(bsz, n_kv, n_rep, slen, head_dim)
    return hidden_states.reshape(bsz, n_kv * n_rep, slen, head_dim)


@dataclass
class ActiveKBContext:
    """Runtime container holding per-layer KB keys & values during a forward/generate call.

    `layer_kvs[layer_idx]` maps to `(kb_k, kb_v)` where each tensor has shape:
      - `(bsz, num_heads_or_kv_heads, kb_len, head_dim)` OR
      - `(num_heads_or_kv_heads, kb_len, head_dim)` (auto-broadcast across batch!)

    Modes:
      - Continuous KBLaM (Arms 3-5): `use_native_rope=False`, `kb_scale_factor=10.0` (uses pre-RoPE
        `q_proj_new` so learned KB keys are position-invariant).
      - Lossless Native KV-Bank (Arm 6): `use_native_rope=True`, `mask_bos_from_kb=True`,
        `kb_scale_factor=None` (uses post-RoPE `q` against prefix-RoPE-rotated native `kb_k`
        at causal positions `[-kb_len, ..., -1]`, keeping prompt `<bos>` pristine).
    """

    layer_kvs: dict[int, tuple[torch.Tensor, torch.Tensor]]
    kb_scale_factor: Optional[float] = 10.0
    dynamic_sparsify: bool = False
    top_k_kb: int = 5
    use_native_rope: bool = False
    mask_bos_from_kb: bool = False
    capture_kb_attn: bool = False
    captured_kb_attn: dict[int, torch.Tensor] | None = None


def compute_prefix_rope(
    model: nn.Module,
    layer_idx: int,
    kb_len: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    start_pos: Optional[int] = None,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Compute native RoPE `(cos, sin)` for positions `[start_pos, ..., start_pos + kb_len - 1]`.

    If `start_pos` is None, defaults to negative causal prefix positions `[-kb_len, ..., -1]`.
    Works across Gemma-3 (`transformers` v5 `rotary_emb(x, pos, layer_type)` & v4 `rotary_emb_local`)
    and Llama-3 (`rotary_emb(x, pos)`).
    """
    if kb_len <= 0:
        return None
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = getattr(base, "model", base)
    if hasattr(inner, "language_model"):
        inner = inner.language_model
    cfg = getattr(getattr(base, "config", None), "text_config", getattr(base, "config", None))

    pos0 = -kb_len if start_pos is None else int(start_pos)
    pos_ids = torch.arange(pos0, pos0 + kb_len, device=device, dtype=torch.long).unsqueeze(0)  # (1, kb_len)
    dummy = torch.zeros((1, 1, kb_len, 1), device=device, dtype=dtype)

    layer_types = getattr(cfg, "layer_types", None)
    layer_type = layer_types[layer_idx] if (layer_types is not None and layer_idx < len(layer_types)) else None

    rotary_emb = getattr(inner, "rotary_emb", None)
    rotary_local = getattr(inner, "rotary_emb_local", None)

    if rotary_emb is not None:
        if layer_type is not None:
            try:
                return rotary_emb(dummy, pos_ids, layer_type)
            except TypeError:
                pass
        if layer_type == "sliding_attention" and rotary_local is not None:
            return rotary_local(dummy, pos_ids)
        try:
            return rotary_emb(dummy, pos_ids)
        except TypeError:
            pass
    return None


class RectangularAttentionWrapper(nn.Module):
    """Wraps an existing HF self-attention layer (`Gemma3Attention` / `LlamaAttention`) with KBLaM."""

    def __init__(
        self,
        orig_attn: nn.Module,
        layer_idx: int,
        kb_config: PlatoKBLaMConfig,
    ) -> None:
        super().__init__()
        self.orig_attn = orig_attn
        self.layer_idx = layer_idx
        self.kb_config = kb_config
        self.active_kb: Optional[ActiveKBContext] = None

        # Resolve projection geometry from the wrapped attention module
        self.head_dim = int(getattr(orig_attn, "head_dim"))
        q_out = orig_attn.q_proj.out_features
        k_out = orig_attn.k_proj.out_features
        self.num_heads = q_out // self.head_dim
        self.num_kv_heads = k_out // self.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = float(getattr(orig_attn, "scaling", 1.0 / math.sqrt(self.head_dim)))

        # Optional separate query head for KB keys (initialized to exact copy of frozen q_proj!)
        self.q_proj_new: Optional[nn.Linear] = None
        if kb_config.sep_query_head:
            has_bias = orig_attn.q_proj.bias is not None
            self.q_proj_new = nn.Linear(
                orig_attn.q_proj.in_features,
                orig_attn.q_proj.out_features,
                bias=has_bias,
                dtype=orig_attn.q_proj.weight.dtype,
                device=orig_attn.q_proj.weight.device,
            )
            with torch.no_grad():
                self.q_proj_new.weight.copy_(orig_attn.q_proj.weight)
                if has_bias:
                    self.q_proj_new.bias.copy_(orig_attn.q_proj.bias)

    def _prepare_kb_kv(
        self,
        kb_k: torch.Tensor,
        kb_v: torch.Tensor,
        bsz: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if kb_k.ndim == 3:
            kb_k = kb_k.unsqueeze(0).expand(bsz, -1, -1, -1)
            kb_v = kb_v.unsqueeze(0).expand(bsz, -1, -1, -1)
        kb_k = kb_k.to(device=device, dtype=dtype)
        kb_v = kb_v.to(device=device, dtype=dtype)
        # If supplied at KV-head granularity (e.g., 1 KV head in Gemma-3), expand to all query heads
        if kb_k.shape[1] == self.num_kv_heads and self.num_kv_groups > 1:
            kb_k = _repeat_kv(kb_k, self.num_kv_groups)
            kb_v = _repeat_kv(kb_v, self.num_kv_groups)
        return kb_k, kb_v

    def _dynamic_prune(
        self,
        q_kb: torch.Tensor,
        kb_k: torch.Tensor,
        kb_v: torch.Tensor,
        top_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kb_len = kb_k.shape[2]
        kb_scores = torch.matmul(q_kb, kb_k.transpose(2, 3)) * self.scaling
        if top_k >= kb_len or q_kb.requires_grad:
            return kb_k, kb_v, kb_scores
        with torch.no_grad():
            top_idx = kb_scores.sum(dim=(1, 2)).topk(top_k, dim=-1).indices  # (B, top_k)
            gather_idx = top_idx[:, None, :, None].expand(
                kb_k.shape[0], kb_k.shape[1], top_k, kb_k.shape[3]
            )
            kb_k_sel = kb_k.gather(dim=2, index=gather_idx)
            kb_v_sel = kb_v.gather(dim=2, index=gather_idx)
            score_idx = top_idx[:, None, None, :].expand(
                kb_scores.shape[0], kb_scores.shape[1], kb_scores.shape[2], top_k
            )
            kb_scores_sel = kb_scores.gather(dim=-1, index=score_idx)
        return kb_k_sel, kb_v_sel, kb_scores_sel

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value=None,
        past_key_values=None,
        cache=None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        # Fast path: bit-exact base model equivalence when KB is inactive or layer not targeted
        if self.active_kb is None or self.layer_idx not in self.active_kb.layer_kvs:
            call_kwargs = dict(kwargs)
            if position_embeddings is not None:
                call_kwargs["position_embeddings"] = position_embeddings
            if attention_mask is not None:
                call_kwargs["attention_mask"] = attention_mask
            if cache is not None:
                call_kwargs["cache"] = cache
            if past_key_value is not None:
                call_kwargs["past_key_value"] = past_key_value
            if past_key_values is not None:
                call_kwargs["past_key_values"] = past_key_values
            if cache_position is not None:
                call_kwargs["cache_position"] = cache_position
            return self.orig_attn(hidden_states, **call_kwargs)

        orig = self.orig_attn
        bsz, q_len, _ = hidden_states.shape
        device = hidden_states.device
        dtype = hidden_states.dtype

        # 1. Native prompt Q, K, V projections
        q = orig.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = orig.k_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = orig.v_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Preserve Gemma-3 QK-norm if present on the wrapped layer
        if hasattr(orig, "q_norm") and orig.q_norm is not None:
            q = orig.q_norm(q)
        if hasattr(orig, "k_norm") and orig.k_norm is not None:
            k = orig.k_norm(k)

        # Pre-RoPE query head for continuous KBLaM (position-invariant keys)
        if self.q_proj_new is not None:
            q_kb_pre = self.q_proj_new(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            if hasattr(orig, "q_norm") and orig.q_norm is not None:
                q_kb_pre = orig.q_norm(q_kb_pre)
        else:
            q_kb_pre = q

        # Apply native RoPE to prompt Q and K
        if position_embeddings is not None:
            cos, sin = position_embeddings
            q, k = _apply_rotary_pos_emb(q, k, cos.to(dtype), sin.to(dtype))
        elif hasattr(orig, "rotary_emb") and orig.rotary_emb is not None:
            pos_ids = kwargs.get("position_ids")
            if pos_ids is None:
                pos_ids = torch.arange(q_len, device=device).unsqueeze(0).expand(bsz, -1)
            cos, sin = orig.rotary_emb(v, pos_ids)
            q, k = _apply_rotary_pos_emb(q, k, cos.to(dtype), sin.to(dtype))

        # Native KV-Bank uses post-RoPE Q against prefix-RoPE KB keys; continuous KBLaM uses pre-RoPE Q
        q_kb = q if self.active_kb.use_native_rope else q_kb_pre

        # Update HF KV cache ONLY with prompt tokens (supports transformers v5 `cache` & v4 `past_key_value(s)`)
        cache_obj = (
            cache
            if cache is not None
            else (past_key_values if past_key_values is not None else past_key_value)
        )
        if cache_obj is not None:
            cache_kwargs = {"cache_position": cache_position}
            if position_embeddings is not None:
                cache_kwargs["cos"] = position_embeddings[0]
                cache_kwargs["sin"] = position_embeddings[1]
            try:
                k, v = cache_obj.update(k, v, self.layer_idx, cache_kwargs)
            except TypeError:
                k, v = cache_obj.update(k, v, self.layer_idx, kwargs=cache_kwargs)

        k_full = _repeat_kv(k, self.num_kv_groups)
        v_full = _repeat_kv(v, self.num_kv_groups)
        kv_len = k_full.shape[-2]

        # 2. Prompt-to-prompt attention logits (always enforce causal mask during prefill even if mask is None!)
        prompt_logits = torch.matmul(q, k_full.transpose(2, 3)) * self.scaling
        causal_mask = None
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, :kv_len].to(dtype=prompt_logits.dtype)
            prompt_logits = prompt_logits + causal_mask
        elif q_len > 1:
            # Under SDPA with bsz=1 and no padding, HF passes attention_mask=None relying on is_causal=True
            neg_val = torch.finfo(prompt_logits.dtype).min
            tri = torch.triu(
                torch.full((q_len, kv_len), neg_val, device=device, dtype=prompt_logits.dtype),
                diagonal=kv_len - q_len + 1,
            )
            prompt_logits = prompt_logits + tri.unsqueeze(0).unsqueeze(0)

        # 3. Rectangular Attention KB branch: prompt queries attend to KB keys; NO KB<->KB self-attn!
        raw_kb_k, raw_kb_v = self.active_kb.layer_kvs[self.layer_idx]
        kb_k, kb_v = self._prepare_kb_kv(raw_kb_k, raw_kb_v, bsz, dtype=dtype, device=device)

        if self.active_kb.dynamic_sparsify:
            kb_k, kb_v, kb_logits = self._dynamic_prune(q_kb, kb_k, kb_v, self.active_kb.top_k_kb)
        else:
            kb_logits = torch.matmul(q_kb, kb_k.transpose(2, 3)) * self.scaling

        kb_len = kb_k.shape[2]
        # Length-invariance shift (Microsoft KBLaM Eq. 4) — only for continuous KBLaM, None for native KV-Bank
        if self.active_kb.kb_scale_factor is not None and kb_len > 0:
            shift = -math.log(float(kb_len)) + math.log(float(self.active_kb.kb_scale_factor))
            kb_logits = kb_logits + shift

        # Keep prompt token 0 (<bos>) as a pristine attention sink when injecting native KV blocks
        if self.active_kb.mask_bos_from_kb and kb_len > 0:
            is_prefill_with_bos = (
                (cache_position is not None and cache_position.numel() > 0 and int(cache_position[0].item()) == 0)
                or (cache_position is None and q_len > 1 and kv_len == q_len)
            )
            if is_prefill_with_bos:
                kb_logits = kb_logits.clone()
                kb_logits[:, :, 0, :] = torch.finfo(kb_logits.dtype).min

        # Explicit sliding-window EXEMPTION: KB prefix mask is all-zero (unmasked) for valid queries!
        # Only mask completely padded query rows if an all-negative row exists in attention_mask.
        if causal_mask is not None:
            min_thresh = torch.finfo(prompt_logits.dtype).min / 2.0
            pad_rows = torch.all(causal_mask <= min_thresh, dim=-1, keepdim=True)
            if pad_rows.any():
                kb_logits = kb_logits.masked_fill(pad_rows.expand_as(kb_logits), torch.finfo(kb_logits.dtype).min)

        # 4. Joint softmax in float32 (critical for Gemma-3 bf16 numerical stability!)
        joint_logits = torch.cat([kb_logits, prompt_logits], dim=-1)
        attn_weights = F.softmax(joint_logits, dim=-1, dtype=torch.float32).to(dtype)

        if self.active_kb.capture_kb_attn:
            if self.active_kb.captured_kb_attn is None:
                self.active_kb.captured_kb_attn = {}
            self.active_kb.captured_kb_attn[self.layer_idx] = attn_weights[..., :kb_len].detach().float().cpu()

        joint_v = torch.cat([kb_v, v_full], dim=2)
        attn_out = torch.matmul(attn_weights, joint_v)
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
        attn_out = orig.o_proj(attn_out)

        return attn_out, None


def attach_rectangular_attention(
    model: nn.Module,
    kb_config: PlatoKBLaMConfig,
    *,
    freeze_base: bool = True,
) -> dict[int, RectangularAttentionWrapper]:
    """Attach RectangularAttentionWrapper to `kb_config.kb_layer_indices` on Gemma-3 or Llama-3."""
    if freeze_base:
        for p in model.parameters():
            p.requires_grad = False

    layers = get_text_layers(model)
    wrappers: dict[int, RectangularAttentionWrapper] = {}
    for idx in kb_config.kb_layer_indices:
        if idx < 0 or idx >= len(layers):
            raise IndexError(f"KB layer index {idx} out of range for model with {len(layers)} layers.")
        orig_attn = layers[idx].self_attn
        if isinstance(orig_attn, RectangularAttentionWrapper):
            wrappers[idx] = orig_attn
            continue
        wrapper = RectangularAttentionWrapper(orig_attn, layer_idx=idx, kb_config=kb_config)
        if kb_config.sep_query_head and wrapper.q_proj_new is not None:
            for p in wrapper.q_proj_new.parameters():
                p.requires_grad = True
        layers[idx].self_attn = wrapper
        wrappers[idx] = wrapper
    return wrappers


@contextmanager
def active_kb_context(
    wrappers: dict[int, RectangularAttentionWrapper],
    kb_ctx: Optional[ActiveKBContext],
) -> Iterator[None]:
    """Scoped activation of a KB context across wrapped layers (guarantees clean reset)."""
    for w in wrappers.values():
        w.active_kb = kb_ctx
    try:
        yield
    finally:
        for w in wrappers.values():
            w.active_kb = None
