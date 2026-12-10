"""Closed-form Orthogonal Procrustes alignment, PCA compression, chaining, and contrastive refinement.

Extends `johnyquest7/plato_new/src/platos_key/procrustes.py` with:
1. Exact Stanford Hazy Research "Plato's Key" closed-form rotation + norm-matched global scale:
       h_hat_R = mu_R + s * (h_D - mu_D) @ R
2. Rank-k PCA shared subspace compression (k=256 retained 96.7% clinical transfer in `plato_new`).
3. Closed-form chaining (`compose_procrustes_chain`: A -> B -> C) for zero-retraining
   cross-model portability (e.g., MedGemma-4B -> Gemma-3-1B -> Llama-3.2-1B).
4. `ContrastiveProcrustesRefiner`: optional lightweight 256x256 InfoNCE alignment layer
   for indirect clinical vignettes when zero-shot linear transfer needs extra sharpness.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore

ScaleMode = Literal["norm_match", "least_squares"]


@dataclass
class ProcrustesMap:
    """Closed-form orthogonal Procrustes + global scale map from donor to recipient space."""

    mu_donor: np.ndarray                             # (d_donor,)
    mu_recipient: np.ndarray                         # (d_recipient,)
    rotation: np.ndarray                             # (d_donor, d_recipient) effective R_eff
    scale: float                                     # single global scalar s
    scale_mode: ScaleMode = "norm_match"
    pca_dim: Optional[int] = None
    donor_pca: Optional[np.ndarray] = None           # (d_donor, k)
    recipient_pca: Optional[np.ndarray] = None       # (d_recipient, k)
    subspace_rotation: Optional[np.ndarray] = None   # (k, k)
    fit_stats: Optional[dict] = None

    @property
    def donor_dim(self) -> int:
        return int(self.mu_donor.shape[0])

    @property
    def recipient_dim(self) -> int:
        return int(self.mu_recipient.shape[0])

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Map donor hidden states (..., d_donor) -> recipient space (..., d_recipient)."""
        x_arr = np.asarray(x)
        x_f64 = x_arr.astype(np.float64)
        mapped = self.scale * ((x_f64 - self.mu_donor) @ self.rotation) + self.mu_recipient
        out_dtype = x_arr.dtype if np.issubdtype(x_arr.dtype, np.floating) else np.float32
        return mapped.astype(out_dtype)

    def encode_donor_pca(self, x: np.ndarray) -> np.ndarray:
        """Project donor states into compact k-dim PCA coordinates for Platonic Key storage."""
        if self.donor_pca is None:
            raise ValueError("ProcrustesMap was fitted without pca_dim; donor_pca is None.")
        centered = np.asarray(x, dtype=np.float64) - self.mu_donor
        return (centered @ self.donor_pca).astype(np.float32)

    def encode_recipient_pca(self, y: np.ndarray) -> np.ndarray:
        """Project recipient states into compact k-dim recipient PCA coordinates."""
        if self.recipient_pca is None:
            raise ValueError("ProcrustesMap was fitted without pca_dim; recipient_pca is None.")
        centered = np.asarray(y, dtype=np.float64) - self.mu_recipient
        return (centered @ self.recipient_pca).astype(np.float32)

    def donor_pca_to_recipient_pca(self, z_donor: np.ndarray) -> np.ndarray:
        """Rotate k-dim donor PCA keys directly into k-dim recipient PCA space (fast O(k^2) search!)."""
        if self.subspace_rotation is None:
            raise ValueError("ProcrustesMap was fitted without pca_dim.")
        z_f64 = np.asarray(z_donor, dtype=np.float64)
        return (self.scale * (z_f64 @ self.subspace_rotation)).astype(np.float32)

    def decode_donor_pca_to_recipient(self, z_donor: np.ndarray) -> np.ndarray:
        """Map compact k-dim donor PCA keys into full recipient hidden space (d_recipient)."""
        if self.subspace_rotation is None or self.recipient_pca is None:
            raise ValueError("ProcrustesMap was fitted without pca_dim.")
        z_f64 = np.asarray(z_donor, dtype=np.float64)
        proj = self.subspace_rotation @ self.recipient_pca.T  # (k, d_recipient)
        mapped = self.scale * (z_f64 @ proj) + self.mu_recipient
        return mapped.astype(np.float32)

    def save(self, path: str | Path) -> None:
        base = Path(path)
        base.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            "mu_donor": self.mu_donor.astype(np.float32),
            "mu_recipient": self.mu_recipient.astype(np.float32),
            "rotation": self.rotation.astype(np.float32),
        }
        if self.donor_pca is not None:
            arrays["donor_pca"] = self.donor_pca.astype(np.float32)
        if self.recipient_pca is not None:
            arrays["recipient_pca"] = self.recipient_pca.astype(np.float32)
        if self.subspace_rotation is not None:
            arrays["subspace_rotation"] = self.subspace_rotation.astype(np.float32)

        np.savez_compressed(base.with_suffix(".npz"), **arrays)
        meta = {
            "donor_dim": self.donor_dim,
            "recipient_dim": self.recipient_dim,
            "scale": float(self.scale),
            "scale_mode": self.scale_mode,
            "pca_dim": self.pca_dim,
            "fit_stats": self.fit_stats or {},
        }
        base.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ProcrustesMap":
        base = Path(path)
        npz = np.load(base.with_suffix(".npz"))
        meta = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
        return cls(
            mu_donor=npz["mu_donor"].astype(np.float64),
            mu_recipient=npz["mu_recipient"].astype(np.float64),
            rotation=npz["rotation"].astype(np.float64),
            scale=float(meta["scale"]),
            scale_mode=meta.get("scale_mode", "norm_match"),
            pca_dim=meta.get("pca_dim"),
            donor_pca=npz["donor_pca"].astype(np.float64) if "donor_pca" in npz else None,
            recipient_pca=npz["recipient_pca"].astype(np.float64) if "recipient_pca" in npz else None,
            subspace_rotation=(
                npz["subspace_rotation"].astype(np.float64) if "subspace_rotation" in npz else None
            ),
            fit_stats=meta.get("fit_stats"),
        )


def _compute_scale(
    x_rotated: np.ndarray,
    y_centered: np.ndarray,
    singular_values: np.ndarray,
    scale_mode: ScaleMode,
) -> tuple[float, float, float]:
    denom_norm = float(np.linalg.norm(x_rotated, ord="fro"))
    y_norm = float(np.linalg.norm(y_centered, ord="fro"))
    if denom_norm < 1e-12:
        return 1.0, 1.0, 1.0
    s_norm = y_norm / denom_norm
    s_ls = float(np.sum(singular_values)) / (denom_norm ** 2)
    chosen = s_norm if scale_mode == "norm_match" else s_ls
    return chosen, s_norm, s_ls


def fit_procrustes(
    x_donor: np.ndarray,
    y_recipient: np.ndarray,
    *,
    pca_dim: Optional[int] = None,
    scale_mode: ScaleMode = "norm_match",
) -> ProcrustesMap:
    """Fit closed-form Orthogonal Procrustes rotation + global scale from paired hidden states."""
    x = np.asarray(x_donor, dtype=np.float64)
    y = np.asarray(y_recipient, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got {x.shape} and {y.shape}")
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"Sample count mismatch: {x.shape[0]} vs {y.shape[0]}")
    n_samples, d_donor = x.shape
    _, d_recipient = y.shape
    if n_samples < 2:
        raise ValueError("Need at least 2 calibration samples.")

    mu_d = x.mean(axis=0)
    mu_r = y.mean(axis=0)
    x_c = x - mu_d
    y_c = y - mu_r

    donor_pca = recipient_pca = subspace_rot = None
    donor_var = recipient_var = 1.0
    effective_pca: Optional[int] = None

    if pca_dim is not None:
        k = min(int(pca_dim), n_samples, d_donor, d_recipient)
        _, s_x, vt_x = np.linalg.svd(x_c, full_matrices=False)
        _, s_y, vt_y = np.linalg.svd(y_c, full_matrices=False)
        donor_pca = vt_x[:k].T          # (d_donor, k)
        recipient_pca = vt_y[:k].T      # (d_recipient, k)
        donor_var = float(np.sum(s_x[:k] ** 2) / (np.sum(s_x ** 2) + 1e-12))
        recipient_var = float(np.sum(s_y[:k] ** 2) / (np.sum(s_y ** 2) + 1e-12))

        z_x = x_c @ donor_pca           # (N, k)
        z_y = y_c @ recipient_pca       # (N, k)
        u_k, sig_k, vt_k = np.linalg.svd(z_x.T @ z_y, full_matrices=False)
        subspace_rot = u_k @ vt_k       # (k, k)
        rotation = donor_pca @ subspace_rot @ recipient_pca.T
        x_rot = x_c @ rotation
        scale, s_norm, s_ls = _compute_scale(x_rot, y_c, sig_k, scale_mode)
        effective_pca = k
    else:
        u, sig, vt = np.linalg.svd(x_c.T @ y_c, full_matrices=False)
        rotation = u @ vt
        x_rot = x_c @ rotation
        scale, s_norm, s_ls = _compute_scale(x_rot, y_c, sig, scale_mode)

    y_hat = scale * x_rot + mu_r
    mse = float(np.mean((y_hat - y) ** 2))
    rel_err = float(np.linalg.norm(y_hat - y, ord="fro") / (np.linalg.norm(y_c, ord="fro") + 1e-12))
    pred_c = y_hat - mu_r
    cos = np.sum(pred_c * y_c, axis=1) / (
        (np.linalg.norm(pred_c, axis=1) * np.linalg.norm(y_c, axis=1)) + 1e-12
    )

    return ProcrustesMap(
        mu_donor=mu_d,
        mu_recipient=mu_r,
        rotation=rotation,
        scale=float(scale),
        scale_mode=scale_mode,
        pca_dim=effective_pca,
        donor_pca=donor_pca,
        recipient_pca=recipient_pca,
        subspace_rotation=subspace_rot,
        fit_stats={
            "n_samples": int(n_samples),
            "donor_dim": int(d_donor),
            "recipient_dim": int(d_recipient),
            "pca_dim": effective_pca,
            "donor_var_explained": donor_var,
            "recipient_var_explained": recipient_var,
            "scale_chosen": float(scale),
            "scale_norm_match": float(s_norm),
            "scale_least_squares": float(s_ls),
            "calibration_mse": mse,
            "calibration_rel_fro_error": rel_err,
            "calibration_mean_cosine": float(np.mean(cos)),
        },
    )


def compose_procrustes_chain(map_ab: ProcrustesMap, map_bc: ProcrustesMap) -> ProcrustesMap:
    """Compose two Procrustes maps A -> B and B -> C directly into A -> C without running B.

    Given:
        h_B = mu_B1 + s_AB * (h_A - mu_A) @ R_AB
        h_C = mu_C  + s_BC * (h_B - mu_B2) @ R_BC
    Substituting h_B into h_C yields an exact affine map:
        h_C = (mu_C + s_BC * (mu_B1 - mu_B2) @ R_BC) + (s_AB * s_BC) * (h_A - mu_A) @ (R_AB @ R_BC)
    """
    if map_ab.recipient_dim != map_bc.donor_dim:
        raise ValueError(
            f"Chain dimension mismatch: A->B outputs {map_ab.recipient_dim}, "
            f"but B->C expects {map_bc.donor_dim}."
        )
    r_ac = map_ab.rotation @ map_bc.rotation
    s_ac = float(map_ab.scale * map_bc.scale)
    mean_shift = map_bc.scale * ((map_ab.mu_recipient - map_bc.mu_donor) @ map_bc.rotation)
    mu_c_eff = map_bc.mu_recipient + mean_shift

    subspace_rot = None
    donor_pca = None
    recipient_pca = None
    pca_dim = None
    if (
        map_ab.donor_pca is not None
        and map_ab.subspace_rotation is not None
        and map_ab.recipient_pca is not None
        and map_bc.donor_pca is not None
        and map_bc.subspace_rotation is not None
        and map_bc.recipient_pca is not None
    ):
        donor_pca = map_ab.donor_pca
        recipient_pca = map_bc.recipient_pca
        bridge = map_ab.recipient_pca.T @ map_bc.donor_pca  # (k1, k2)
        subspace_rot = map_ab.subspace_rotation @ bridge @ map_bc.subspace_rotation
        pca_dim = int(donor_pca.shape[1])

    return ProcrustesMap(
        mu_donor=map_ab.mu_donor.copy(),
        mu_recipient=mu_c_eff,
        rotation=r_ac,
        scale=s_ac,
        scale_mode=map_ab.scale_mode,
        pca_dim=pca_dim,
        donor_pca=donor_pca,
        recipient_pca=recipient_pca,
        subspace_rotation=subspace_rot,
        fit_stats={"chained": True, "scale_ab": map_ab.scale, "scale_bc": map_bc.scale},
    )


def make_control_map(
    procrustes_map: ProcrustesMap,
    mode: Literal["random_orthogonal", "unrotated_truncate"] = "random_orthogonal",
    seed: int = 42,
) -> ProcrustesMap:
    """Create a norm-matched random orthogonal or unrotated control map."""
    d_d, d_r = procrustes_map.donor_dim, procrustes_map.recipient_dim
    if mode == "random_orthogonal":
        rng = np.random.default_rng(seed)
        u, _, vt = np.linalg.svd(rng.standard_normal((d_d, d_r)), full_matrices=False)
        r_ctrl = u @ vt
    elif mode == "unrotated_truncate":
        r_ctrl = np.zeros((d_d, d_r), dtype=np.float64)
        m = min(d_d, d_r)
        r_ctrl[np.arange(m), np.arange(m)] = 1.0
    else:
        raise ValueError(f"Unknown control mode: {mode}")

    return ProcrustesMap(
        mu_donor=procrustes_map.mu_donor.copy(),
        mu_recipient=procrustes_map.mu_recipient.copy(),
        rotation=r_ctrl,
        scale=procrustes_map.scale,
        scale_mode=procrustes_map.scale_mode,
        pca_dim=None,
        fit_stats={"control_mode": mode, "seed": seed},
    )


if nn is not None:

    class ContrastiveProcrustesRefiner(nn.Module):
        """Optional lightweight residual refinement over a frozen closed-form Procrustes map.

        Initialized to exact identity (residual = 0), so at step 0 it reproduces closed-form
        Plato's Key identically. Supports low-rank bottleneck (`rank=16`) to prevent overfitting
        when calibrated on small drug sets (<200 drugs).
        """

        def __init__(
            self,
            dim: int,
            init_temperature: float = 0.07,
            rank: Optional[int] = None,
        ) -> None:
            super().__init__()
            self.dim = dim
            self.rank = rank
            if rank is not None and 0 < rank < dim:
                self.down = nn.Linear(dim, rank, bias=False)
                self.up = nn.Linear(rank, dim, bias=False)
                nn.init.normal_(self.down.weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.up.weight)
                self.delta = None
            else:
                self.delta = nn.Linear(dim, dim, bias=False)
                nn.init.zeros_(self.delta.weight)
                self.down = None
                self.up = None
            self.log_temp = nn.Parameter(torch.tensor(float(np.log(1.0 / init_temperature))))

        @classmethod
        def from_state_dict(cls, state_dict: dict[str, torch.Tensor]) -> "ContrastiveProcrustesRefiner":
            if "down.weight" in state_dict and "up.weight" in state_dict:
                rank, dim = state_dict["down.weight"].shape
                mod = cls(dim=int(dim), rank=int(rank))
            else:
                dim = int(state_dict["delta.weight"].shape[0])
                mod = cls(dim=dim, rank=None)
            mod.load_state_dict(state_dict)
            return mod

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.down is not None and self.up is not None:
                out = x + self.up(self.down(x))
            else:
                assert self.delta is not None
                out = x + self.delta(x)
            return F.normalize(out, dim=-1)

        def info_nce_loss(
            self,
            query_vecs: torch.Tensor,
            key_vecs: torch.Tensor,
            target_labels: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            q = self.forward(query_vecs.float())
            k = F.normalize(key_vecs.float(), dim=-1)
            scale = self.log_temp.exp().clamp(max=100.0)
            logits = scale * (q @ k.T)
            if target_labels is not None:
                return F.cross_entropy(logits, target_labels.to(logits.device))
            labels = torch.arange(logits.size(0), device=logits.device)
            return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
