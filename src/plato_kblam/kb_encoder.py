"""KB Encoders for Arm 3 (Classic KBLaM), Arm 4 (Plato-KBLaM 1-slot), and Arm 5 (Plato-KBLaM m-slot).

Key innovations over `johnyquest7/KBLaM_mixed_precision/src/kblam/kb_encoder.py`:
1. Projects cleanly into target `kb_layer_indices` (empirical factual band L5-L14 vs. blind L%3).
2. Supports KV-head granularity (`num_kv_heads * head_dim` -> 256 dims/layer in Gemma-3-1B-IT, 4x smaller!).
3. `PlatonicKBEncoder` accepts 256-dim Procrustes-aligned donor keys (`MedGemma-4B L24 -> Gemma-3-1B L8`)
   and optionally initializes the key projector with the student's native layer `W_K` for geometric warm-start!
4. `slots_per_fact` (`m = 1` vs. `m = 4`) tests whether expanding value capacity solves KBLaM's
   exact dosage/numeric lossy bottleneck.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn

from plato_kblam.kblam_config import PlatoKBLaMConfig
from plato_kblam.models import get_text_layers


class MLPProjector(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, depth: int = 1) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.GELU()]
        for _ in range(max(0, depth - 1)):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UnifiedKBEncoder(nn.Module):
    """Maps precomputed (key_emb, val_emb) vectors -> per-layer `(kb_k, kb_v)` for Rectangular Attention.

    Supports:
      - Arm 3 (Classic KBLaM): `key_in_dim=384` (MiniLM), `val_in_dim=384`, `slots_per_fact=1`
      - Arm 4 (Plato-KBLaM-1): `key_in_dim=256` (Procrustes PCA key), `val_in_dim=384/1152`, `slots_per_fact=1`
      - Arm 5 (Plato-KBLaM-4): `key_in_dim=256`, `val_in_dim=384/1152`, `slots_per_fact=4`
    """

    def __init__(
        self,
        kb_config: PlatoKBLaMConfig,
        *,
        key_in_dim: int,
        val_in_dim: int,
        num_kv_heads: int,
        head_dim: int,
        hidden_dim: int = 512,
        mlp_depth: int = 1,
    ) -> None:
        super().__init__()
        self.kb_config = kb_config
        self.layer_indices = list(kb_config.kb_layer_indices)
        self.num_layers = len(self.layer_indices)
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.slots_per_fact = kb_config.slots_per_fact
        self.per_layer_dim = num_kv_heads * head_dim

        total_out = self.num_layers * self.slots_per_fact * self.per_layer_dim
        self.projector_k = MLPProjector(key_in_dim, hidden_dim, total_out, depth=mlp_depth)
        self.projector_v = MLPProjector(val_in_dim, hidden_dim, total_out, depth=mlp_depth)
        self.key_norm = nn.LayerNorm(self.per_layer_dim, elementwise_affine=False)

    def forward(
        self,
        key_embs: torch.Tensor,
        val_embs: torch.Tensor,
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """Project `(..., M, d_k)` and `(..., M, d_v)` -> dict[layer_idx] = (K, V).

        Output tensors per layer have shape:
          - If input is 2D `(M, d)`: `(num_kv_heads, M * slots, head_dim)`
          - If input is 3D `(B, M, d)`: `(B, num_kv_heads, M * slots, head_dim)`
        """
        has_batch = key_embs.ndim == 3
        if not has_batch:
            key_embs = key_embs.unsqueeze(0)
            val_embs = val_embs.unsqueeze(0)

        bsz, m_facts, _ = key_embs.shape
        # Run projections in fp32/bf16 matching module weights
        w_dtype = self.projector_k.net[0].weight.dtype
        k_proj = self.projector_k(key_embs.to(w_dtype))
        v_proj = self.projector_v(val_embs.to(w_dtype))

        # Shape: (B, M, L, slots, per_layer_dim)
        k_proj = k_proj.view(bsz, m_facts, self.num_layers, self.slots_per_fact, self.per_layer_dim)
        v_proj = v_proj.view(bsz, m_facts, self.num_layers, self.slots_per_fact, self.per_layer_dim)
        k_proj = self.key_norm(k_proj)

        out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for l_pos, layer_idx in enumerate(self.layer_indices):
            # Merge M * slots along sequence dim -> (B, M * slots, num_kv_heads, head_dim) -> (B, H_kv, M*S, D)
            kl = (
                k_proj[:, :, l_pos, :, :]
                .reshape(bsz, m_facts * self.slots_per_fact, self.num_kv_heads, self.head_dim)
                .transpose(1, 2)
                .contiguous()
            )
            vl = (
                v_proj[:, :, l_pos, :, :]
                .reshape(bsz, m_facts * self.slots_per_fact, self.num_kv_heads, self.head_dim)
                .transpose(1, 2)
                .contiguous()
            )
            if not has_batch:
                kl = kl.squeeze(0)
                vl = vl.squeeze(0)
            out[layer_idx] = (kl, vl)
        return out


def infer_kv_geometry(model: nn.Module, layer_indices: Sequence[int]) -> tuple[int, int]:
    """Inspect wrapped or raw attention layer to obtain `(num_kv_heads, head_dim)`."""
    layers = get_text_layers(model)
    attn = layers[layer_indices[0]].self_attn
    raw = getattr(attn, "orig_attn", attn)
    head_dim = int(getattr(raw, "head_dim"))
    num_kv_heads = raw.k_proj.out_features // head_dim
    return num_kv_heads, head_dim
