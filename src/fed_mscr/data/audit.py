"""Two-Layer Zero-Leakage Data Audit (Layer 1 Metadata Union + Layer 2 3D Volumetric Fingerprinting)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np

from fed_mscr.data.preprocessing import p95_normalize_volume


def compute_3d_fingerprint(vol_xyz: np.ndarray, grid_size: int = 8) -> dict[str, Any]:
    """
    Compute an orientation- and contrast-robust 3D volumetric fingerprint:
      - Crop tight foreground bounding box.
      - Resample to `grid_size^3` (8^3 = 512 dims, matching executed Stage 0B fingerprint banks) and L2-normalize.
      - Record normalized intensity quantiles [p10, p25, p50, p75, p90] and bbox ratios.
    """
    from scipy import ndimage
    v = p95_normalize_volume(vol_xyz)
    fg = v > 0.0
    if not np.any(fg):
        vec = np.zeros(grid_size ** 3, dtype=np.float32)
        return {
            "vec": vec.tolist(),
            "quantiles": [0.0] * 5,
            "bbox_ratio": [0.0, 0.0, 0.0],
            "hash": hashlib.sha256(vec.tobytes()).hexdigest(),
        }

    coords = np.argwhere(fg)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1
    crop = v[mins[0] : maxs[0], mins[1] : maxs[1], mins[2] : maxs[2]]
    bbox_ratio = [(maxs[i] - mins[i]) / max(v.shape[i], 1) for i in range(3)]
    quantiles = [float(np.percentile(v[fg], q)) for q in (10, 25, 50, 75, 90)]

    zooms = tuple(grid_size / max(s, 1) for s in crop.shape)
    thumb = ndimage.zoom(crop, zooms, order=1).astype(np.float32)
    vec = thumb.reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec = vec / norm

    return {
        "vec": vec.tolist(),
        "quantiles": quantiles,
        "bbox_ratio": bbox_ratio,
        "hash": hashlib.sha256(np.rint(thumb * 100.0).astype(np.int16).tobytes()).hexdigest(),
    }


def _orientation_variants(vec_flat: np.ndarray, grid_size: int = 8) -> np.ndarray:
    """Generate 8 axis-flip variants (x/y/z flips) of a `grid_size^3` normalized fingerprint."""
    cube = vec_flat.reshape(grid_size, grid_size, grid_size)
    variants = []
    for fx in (False, True):
        for fy in (False, True):
            for fz in (False, True):
                c = cube
                if fx:
                    c = c[::-1, :, :]
                if fy:
                    c = c[:, ::-1, :]
                if fz:
                    c = c[:, :, ::-1]
                v = c.reshape(-1)
                n = float(np.linalg.norm(v))
                variants.append(v / max(n, 1e-8))
    return np.stack(variants, axis=0)


def audit_ucsf_metadata_layer1(ucsf_csv_path: Path, brats21_xlsx_path: Path) -> set[str]:
    """
    Layer 1 Metadata Union Audit for UCSF-PDGM:
    Excludes the union of all patients carrying a `BraTS21 ID` in UCSF-PDGM-metadata_v5.csv (296)
    and all UCSF entries linked in BraTS2021_MappingToTCIA.xlsx (299 -> 302 unique excluded).
    """
    import pandas as pd

    excluded: set[str] = set()
    df_ucsf = pd.read_csv(ucsf_csv_path)
    id_col = [c for c in df_ucsf.columns if "id" in c.lower()][0]
    if "BraTS21 ID" in df_ucsf.columns:
        linked = df_ucsf.loc[df_ucsf["BraTS21 ID"].notna(), id_col].astype(str)
        for val in linked:
            m = re.search(r"UCSF-PDGM-\d+", val)
            if m:
                excluded.add(m.group(0))

    sheets = pd.read_excel(brats21_xlsx_path, sheet_name=None, dtype=str)
    for df in sheets.values():
        for col in df.columns:
            for val in df[col].dropna().astype(str):
                m = re.search(r"UCSF-PDGM-\d+", val)
                if m:
                    excluded.add(m.group(0))
    return excluded


def match_fingerprint_against_bank(
    query_fp: dict[str, Any],
    bank_vecs: np.ndarray,
    bank_quants: np.ndarray,
    bank_ids: list[str],
    cosine_thr: float = 0.970,
    q_diff_thr: float = 0.030,
    grid_size: int = 8,
) -> tuple[bool, float, float, str]:
    """
    Vectorized orientation-invariant cosine & quantile fingerprint matching.
    Note: Bounding-box canvas tolerances are intentionally relaxed (omitted) so different
    registration canvases (e.g., SRI24 vs native) cannot mask true pretraining overlaps.
    """
    q_vec = np.asarray(query_fp["vec"], dtype=np.float32)
    q_quants = np.asarray(query_fp["quantiles"], dtype=np.float32)
    variants = _orientation_variants(q_vec, grid_size=grid_size)  # [8, D]

    sims = variants @ bank_vecs.T  # [8, N]
    best_per_ref = sims.max(axis=0)
    best_idx = int(np.argmax(best_per_ref))
    best_cos = float(best_per_ref[best_idx])
    q_diff = float(np.max(np.abs(bank_quants[best_idx] - q_quants)))
    is_dup = (best_cos >= cosine_thr) and (q_diff <= q_diff_thr)
    return is_dup, best_cos, q_diff, bank_ids[best_idx]
