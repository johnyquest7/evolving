#!/usr/bin/env python3
"""Deploy the Plato-KBLaM Side-by-Side Workbench to Hugging Face Spaces (Docker SDK).

Stages a clean minimal bundle (`Dockerfile`, `README.md`, `pyproject.toml`, `src/plato_kblam/`,
`data/fda_2025_2026_approvals.json`) and pushes it via `huggingface_hub.HfApi`.

Usage:
    export HF_TOKEN="hf_..."  # Hugging Face Write token
    python scripts/deploy_hf_space.py --space-name plato-kblam-medevolve
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional


REPO_ROOT = Path(__file__).resolve().parents[1]


def stage_space_bundle(dest_dir: Path) -> Path:
    """Copy only the clean runtime files needed by the Docker Space into `dest_dir`."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "huggingface_space" / "Dockerfile", dest_dir / "Dockerfile")
    shutil.copy2(REPO_ROOT / "huggingface_space" / "README.md", dest_dir / "README.md")
    shutil.copy2(REPO_ROOT / "pyproject.toml", dest_dir / "pyproject.toml")

    data_dest = dest_dir / "data"
    data_dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        REPO_ROOT / "data" / "fda_2025_2026_approvals.json",
        data_dest / "fda_2025_2026_approvals.json",
    )

    shutil.copytree(
        REPO_ROOT / "src" / "plato_kblam",
        dest_dir / "src" / "plato_kblam",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )
    return dest_dir


def deploy_space(
    *,
    repo_id: Optional[str] = None,
    space_name: str = "plato-kblam-medevolve",
    private: bool = False,
    hardware: Optional[str] = None,
    token: Optional[str] = None,
    dry_run: bool = False,
) -> str:
    if dry_run:
        with tempfile.TemporaryDirectory(prefix="plato_hf_space_") as tmp:
            bundle = stage_space_bundle(Path(tmp))
            files = sorted(str(p.relative_to(bundle)) for p in bundle.rglob("*") if p.is_file())
            print(f"[Dry Run] Staged {len(files)} files for HF Space '{repo_id or space_name}':")
            for f in files:
                print(f"  - {f}")
        return repo_id or space_name

    from huggingface_hub import HfApi

    hf_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN is not set. Provide a Hugging Face Write token via HF_TOKEN.")

    api = HfApi(token=hf_token)
    me = api.whoami()
    username = me["name"]
    full_repo_id = repo_id if (repo_id and "/" in repo_id) else f"{username}/{repo_id or space_name}"

    print(f"[HF Space] Creating/updating Docker Space: {full_repo_id} (private={private})...")
    api.create_repo(
        repo_id=full_repo_id,
        repo_type="space",
        space_sdk="docker",
        private=private,
        exist_ok=True,
    )

    if hardware:
        print(f"[HF Space] Requesting Space hardware: {hardware}...")
        api.request_space_hardware(repo_id=full_repo_id, hardware=hardware)

    with tempfile.TemporaryDirectory(prefix="plato_hf_space_") as tmp:
        bundle = stage_space_bundle(Path(tmp))
        print(f"[HF Space] Uploading clean Space bundle to {full_repo_id}...")
        api.upload_folder(
            repo_id=full_repo_id,
            repo_type="space",
            folder_path=str(bundle),
            commit_message="Deploy Plato-KBLaM MedEvolve-KB Side-by-Side Workbench",
            delete_patterns=["*"],
        )

    space_url = f"https://huggingface.co/spaces/{full_repo_id}"
    print(f"\n[HF Space] Deployed successfully: {space_url}")
    print(
        "[HF Space] Reminder: Because google/gemma-3-1b-it is gated, add your HF_TOKEN in "
        f"{space_url}/settings under 'Variables and secrets' if not already set."
    )
    return space_url


def main() -> None:
    p = argparse.ArgumentParser(description="Deploy Plato-KBLaM Workbench to Hugging Face Spaces (Docker SDK).")
    p.add_argument("--repo-id", default=None, help="Full Space repo ID (e.g. username/plato-kblam-medevolve).")
    p.add_argument("--space-name", default="plato-kblam-medevolve", help="Space name under your HF account.")
    p.add_argument("--private", action="store_true", help="Create Space as private.")
    p.add_argument(
        "--hardware",
        default=None,
        help="Optional HF Space hardware tier (e.g. cpu-basic, t4-small, l4x1). Defaults to Space default.",
    )
    p.add_argument("--dry-run", action="store_true", help="Stage bundle locally and list files without uploading.")
    args = p.parse_args()
    deploy_space(
        repo_id=args.repo_id,
        space_name=args.space_name,
        private=args.private,
        hardware=args.hardware,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
