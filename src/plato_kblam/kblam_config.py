"""Configuration dataclasses for Classic KBLaM, Plato-KBLaM, and Plato-Routed KV-Bank."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Optional


InjectionMode = Literal["continuous_kblam", "plato_kblam", "plato_kv_bank"]


@dataclass
class PlatoKBLaMConfig:
    """Unified configuration controlling Rectangular Attention injection across Gemma-3 & Llama-3."""

    base_model_id: str = "google/gemma-3-1b-it"
    donor_model_id: str = "google/medgemma-1.5-4b-it"
    injection_mode: InjectionMode = "plato_kblam"

    # Empirically localized factual retrieval layers from `plato_new` Stage 1 heatmap:
    # Gemma-3-1B-IT peaks at Layer 8 (active band 5..14, sharp cliff after Layer 14).
    # Classic KBLaM uses blind `layer % 3 == 0` -> [0, 3, 6, 9, 12, 15, 18, 21, 24].
    kb_layer_indices: list[int] = field(default_factory=lambda: [5, 7, 8, 9, 11, 13, 14])
    donor_key_layer: int = 24
    student_key_layer: int = 8
    pca_dim: int = 256

    # Rectangular attention controls (from Microsoft KBLaM + AtlasKV)
    sep_query_head: bool = True
    kb_scale_factor: Optional[float] = 10.0   # Length-invariance shift: -log(kb_len) + log(scale)
    dynamic_sparsify: bool = True
    top_k_kb: int = 5
    slots_per_fact: int = 1                   # 1 for Arm 3/4, 4 for Arm 5
    min_routing_cosine: float = 0.22          # Refusal calibration threshold for Arm 6 KV-Bank

    # KV-space projection granularity:
    # Gemma-3-1B-IT has 1 KV head (head_dim=256) -> kv_head mode uses 4x less memory!
    inject_at_kv_heads: bool = True

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PlatoKBLaMConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


def make_classic_kblam_layers(num_hidden_layers: int, frequency: int = 3) -> list[int]:
    """Standard Microsoft KBLaM blind layer schedule (`layer_idx % frequency == 0`)."""
    return [i for i in range(num_hidden_layers) if i % frequency == 0]


def make_plato_localized_layers(num_hidden_layers: int, student_peak_layer: int = 8) -> list[int]:
    """Empirically localized factual retrieval window centered on Plato's Key peak layer.

    For Gemma-3-1B-IT (26 layers, peak=8, cliff after 14): [5, 6, 7, 8, 9, 10, 11, 12, 13, 14].
    For Llama-3.2-1B (16 layers, peak~5): [3, 4, 5, 6, 7, 8, 9].
    """
    low = max(1, int(round(num_hidden_layers * 0.19)))
    high = min(num_hidden_layers - 2, max(student_peak_layer + 6, int(round(num_hidden_layers * 0.54))))
    return list(range(low, high + 1))
