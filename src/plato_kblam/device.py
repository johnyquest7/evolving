"""Cross-platform device & dtype selection for Apple Silicon (M5 Pro MPS) and NVIDIA (RTX 3090 CUDA).

Key hardware invariants enforced here:
1. Gemma-3 Layer-24 residual activations exceed float16 max (65,504) -> NEVER use float16
   with Gemma-3/MedGemma; always prefer bfloat16 (native on RTX 3090 Ampere & Apple M3-M5 MPS)
   or float32 fallback.
2. Orthogonal Procrustes thin-SVD always runs in float64 on CPU for numerical precision.
3. On Apple Silicon MPS, provides safe cache-clearing and autocast helpers.
"""

from __future__ import annotations

import gc
import os
import platform
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Literal, Optional

import torch

DevicePreference = Literal["auto", "cuda", "mps", "cpu"]


@dataclass(frozen=True)
class RuntimeProfile:
    device: torch.device
    device_type: str            # "cuda" | "mps" | "cpu"
    model_dtype: torch.dtype    # torch.bfloat16 or torch.float32 (never float16 for Gemma-3!)
    hardware_name: str
    supports_bf16: bool
    recommended_batch_size: int
    recommended_grad_accum: int
    use_gradient_checkpointing: bool


def _mps_supports_bf16() -> bool:
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return False
    try:
        a = torch.randn((4, 4), device="mps", dtype=torch.bfloat16)
        b = a @ a.T
        torch.mps.synchronize()
        return bool(torch.isfinite(b).all().item())
    except Exception:
        return False


def resolve_runtime(
    preference: DevicePreference = "auto",
    force_fp32: bool = False,
) -> RuntimeProfile:
    """Detect best hardware backend and safe dtype for RTX 3090 (WSL2/Linux) or MacBook Pro (MPS)."""
    pref = preference.lower()
    if pref == "auto":
        if torch.cuda.is_available():
            pref = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            pref = "mps"
        else:
            pref = "cpu"

    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        gpu_name = torch.cuda.get_device_name(0)
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        dtype = torch.float32 if force_fp32 else (torch.bfloat16 if bf16_ok else torch.float32)
        # RTX 3090 has 24 GB VRAM -> micro-batch 4 + grad_accum 4 + grad checkpointing is rock-solid
        bs = 4 if vram_gb <= 26 else 8
        ga = 4 if vram_gb <= 26 else 2
        return RuntimeProfile(
            device=torch.device("cuda"),
            device_type="cuda",
            model_dtype=dtype,
            hardware_name=f"{gpu_name} ({vram_gb:.1f} GB VRAM)",
            supports_bf16=bf16_ok,
            recommended_batch_size=bs,
            recommended_grad_accum=ga,
            use_gradient_checkpointing=vram_gb <= 32,
        )

    if pref == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False.")
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        bf16_ok = _mps_supports_bf16()
        dtype = torch.float32 if force_fp32 else (torch.bfloat16 if bf16_ok else torch.float32)
        chip = platform.processor() or "Apple Silicon"
        return RuntimeProfile(
            device=torch.device("mps"),
            device_type="mps",
            model_dtype=dtype,
            hardware_name=f"Apple Silicon MPS ({chip})",
            supports_bf16=bf16_ok,
            recommended_batch_size=4,
            recommended_grad_accum=4,
            use_gradient_checkpointing=False,  # 128 GB shared memory on M5 Pro does not need recompute
        )

    return RuntimeProfile(
        device=torch.device("cpu"),
        device_type="cpu",
        model_dtype=torch.float32,
        hardware_name=f"CPU ({platform.machine()})",
        supports_bf16=False,
        recommended_batch_size=2,
        recommended_grad_accum=8,
        use_gradient_checkpointing=False,
    )


def get_autocast_context(profile: RuntimeProfile):
    """Return appropriate mixed-precision autocast context for CUDA or MPS."""
    if profile.model_dtype == torch.float32 or profile.device_type == "cpu":
        return nullcontext()
    if profile.device_type == "cuda":
        return torch.amp.autocast("cuda", dtype=profile.model_dtype)
    if profile.device_type == "mps":
        # PyTorch >= 2.4 supports torch.amp.autocast("mps", dtype=torch.bfloat16)
        try:
            return torch.amp.autocast("mps", dtype=profile.model_dtype)
        except Exception:
            return nullcontext()
    return nullcontext()


def empty_device_cache(device_type: Optional[str] = None) -> None:
    """Release unused CUDA or MPS memory cleanly between donor/student passes."""
    gc.collect()
    if device_type in (None, "cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    if device_type in (None, "mps") and hasattr(torch, "mps") and torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def get_hf_token(explicit_token: Optional[str] = None) -> Optional[str]:
    """Read HF token safely from explicit arg or HF_TOKEN / HUGGINGFACE_HUB_TOKEN env vars."""
    return (
        explicit_token
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    )
