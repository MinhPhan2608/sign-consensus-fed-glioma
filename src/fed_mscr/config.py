"""Configuration loading, deterministic seeding, and canonical client resolution."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np

try:
    import yaml
except ImportError:
    yaml = None

CANONICAL_CLIENTS = ["ucsf_pdgm", "mu_glioma_post", "rhuh_gbm"]
MODALITY_ORDER = ["flair", "t1", "t1ce", "t2"]


def get_repo_root() -> Path:
    """Return the root directory of the repository."""
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML experiment configuration file."""
    cfg_p = Path(config_path) if config_path is not None else get_repo_root() / "configs" / "experiment_config.yaml"
    if not cfg_p.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_p}")
    text = cfg_p.read_text(encoding="utf-8")
    if yaml is not None:
        return yaml.safe_load(text)
    raise ImportError("PyYAML is required to load configs/experiment_config.yaml (`pip install pyyaml`).")


def resolve_path(path_value: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a path relative to the repository root unless already absolute."""
    p = Path(path_value)
    if p.is_absolute():
        return p
    root = base_dir if base_dir is not None else get_repo_root()
    return (root / p).resolve()


def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch (when installed) deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def resolve_canonical_clients(manifest: dict[str, Any]) -> list[str]:
    """Return active hospital site names in canonical order [ucsf_pdgm, mu_glioma_post, rhuh_gbm]."""
    sites = list(manifest.get("sites", {}).keys())
    ordered = [s for s in CANONICAL_CLIENTS if s in sites]
    for s in sites:
        if s not in ordered:
            ordered.append(s)
    return ordered


def load_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Load split_manifest.json from disk."""
    p = Path(manifest_path)
    if not p.exists():
        raise FileNotFoundError(
            f"Manifest not found at {p}. Run `python scripts/01_prepare_and_audit_data.py` first."
        )
    return json.loads(p.read_text(encoding="utf-8"))
