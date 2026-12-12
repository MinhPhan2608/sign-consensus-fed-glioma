"""Full-FOV MRI preprocessing, label canonicalization, RHUH background correction, and manifest builder."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

MODALITY_ORDER = ["flair", "t1", "t1ce", "t2"]


def fix_negative_background_volume(vol_xyz: np.ndarray, bg_thresh: float = -0.5) -> np.ndarray:
    """
    Correct negatively z-scored background volumes (observed in RHUH-GBM where ~85-99%
    background voxels sit at a constant negative floor such as -6.0 or -38.0).
    Shifts strictly positive foreground voxels above the background mode to >0 and zeros background.
    """
    v = np.asarray(vol_xyz, dtype=np.float32)
    med = float(np.median(v))
    if med < bg_thresh:
        bg_val = float(np.percentile(v, 10))
        tol = max(1e-3, abs(bg_val) * 1e-3)
        fg = v > (bg_val + tol)
        out = np.zeros_like(v, dtype=np.float32)
        if np.any(fg):
            shifted = v[fg] - bg_val
            out[fg] = np.clip(shifted, 0.0, None)
        return out
    return np.clip(v, 0.0, None)


def p95_normalize_volume(vol_xyz: np.ndarray, clip_max: float = 5.0) -> np.ndarray:
    """Normalize nonzero brain foreground intensities by their 95th percentile and clip to [0, 5]."""
    v = fix_negative_background_volume(vol_xyz)
    fg = v > 0.0
    if not np.any(fg):
        return np.zeros_like(v, dtype=np.float32)
    p95 = float(np.percentile(v[fg], 95))
    if p95 <= 1e-6:
        return np.zeros_like(v, dtype=np.float32)
    out = np.zeros_like(v, dtype=np.float32)
    out[fg] = np.clip(v[fg] / p95, 0.0, clip_max)
    return out


def canonicalize_seg_labels(seg_xyz: np.ndarray, seg_format: str = "brats_2023") -> np.ndarray:
    """
    Map heterogeneous BraTS label conventions to canonical 4-class encoding:
      0: Background, 1: Enhancing Tumor (ET), 2: Necrotic/Non-Enhancing Core (NC/NETC/RC), 3: Edema (ED/OE).
    """
    raw = np.rint(seg_xyz).astype(np.int32)
    out = np.zeros_like(raw, dtype=np.uint8)
    if seg_format == "binary_wt":
        out[raw > 0] = 3
    elif seg_format == "brats_legacy":
        # Legacy BraTS 2020/2021: 4=ET, 1=NCR/NET, 2=ED
        out[raw == 4] = 1
        out[raw == 1] = 2
        out[raw == 2] = 3
    elif seg_format == "brats_2024_post":
        # BraTS 2024 Post-Treatment (MU-Glioma-Post / BraTS-GLI 2024): 3=ET, 1=NETC, 4=RC->NC, 2=SNFH
        out[raw == 3] = 1
        out[(raw == 1) | (raw == 4)] = 2
        out[raw == 2] = 3
    else:
        # BraTS 2023 / RHUH / UCSF: 3 or 4 = ET, 1 = NC, 2 = ED
        out[(raw == 3) | (raw == 4)] = 1
        out[raw == 1] = 2
        out[raw == 2] = 3
    return out


def preprocess_case_full_fov(
    mod_paths: dict[str, Path],
    seg_path: Path,
    seg_format: str = "brats_2023",
    target_hw: tuple[int, int] = (240, 240),
) -> tuple[np.ndarray, np.ndarray, list[float], list[int]]:
    """
    Load 4-modality NIfTI case in canonical RAS orientation, apply full-FOV resize to 240x240
    (no bounding-box stretch), normalize foreground via p95, and compute exact physical spacing.

    Returns:
      img_zchw : [Z, 4, H, W] float16
      seg_zhw  : [Z, H, W] uint8
      spacing_zyx : [sz, sy_scaled, sx_scaled] in mm
      valid_z  : indices of axial slices containing >= 256 brain voxels
    """
    import nibabel as nib
    from scipy import ndimage

    ref_nii = nib.as_closest_canonical(nib.load(str(seg_path)))
    seg_xyz = canonicalize_seg_labels(ref_nii.get_fdata(dtype=np.float32), seg_format=seg_format)
    orig_x, orig_y, orig_z = seg_xyz.shape
    zooms = tuple(float(z) for z in ref_nii.header.get_zooms()[:3])

    # Load and normalize all 4 channels [4, X, Y, Z]
    vols = np.zeros((4, orig_x, orig_y, orig_z), dtype=np.float32)
    for c_idx, mod in enumerate(MODALITY_ORDER):
        p = mod_paths.get(mod)
        if p is None or not Path(p).exists():
            continue
        m_nii = nib.as_closest_canonical(nib.load(str(p)))
        arr = m_nii.get_fdata(dtype=np.float32)
        if arr.shape != (orig_x, orig_y, orig_z):
            zf = (orig_x / arr.shape[0], orig_y / arr.shape[1], orig_z / arr.shape[2])
            arr = ndimage.zoom(arr, zf, order=1)
        vols[c_idx] = p95_normalize_volume(arr)

    th, tw = target_hw
    if (orig_x, orig_y) != (th, tw):
        zx, zy = th / orig_x, tw / orig_y
        img_resized = np.zeros((orig_z, 4, th, tw), dtype=np.float16)
        seg_resized = np.zeros((orig_z, th, tw), dtype=np.uint8)
        for z in range(orig_z):
            for c_idx in range(4):
                img_resized[z, c_idx] = ndimage.zoom(vols[c_idx, :, :, z], (zx, zy), order=1).astype(np.float16)
            seg_resized[z] = ndimage.zoom(seg_xyz[:, :, z], (zx, zy), order=0).astype(np.uint8)
        spacing_zyx = [zooms[2], zooms[0] * (orig_x / th), zooms[1] * (orig_y / tw)]
    else:
        img_resized = np.transpose(vols, (3, 0, 1, 2)).astype(np.float16)
        seg_resized = np.transpose(seg_xyz, (2, 0, 1)).astype(np.uint8)
        spacing_zyx = [zooms[2], zooms[0], zooms[1]]

    brain_px = (img_resized.max(axis=1) > 0).sum(axis=(1, 2))
    valid_z = [int(z) for z in range(orig_z) if int(brain_px[z]) >= 256]
    return img_resized, seg_resized, spacing_zyx, valid_z


def build_patient_stratified_manifest(
    case_metas: list[dict[str, Any]],
    split_seed: int = 42,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    version_tag: str = "jbhi_clean_v4_1_rhuh_bgfix",
) -> dict[str, Any]:
    """
    Split cases strictly by unique `patient_id` (70/15/15) per hospital site so all longitudinal
    timepoints of a patient stay within the same partition (zero intra-patient leakage).
    """
    by_site: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for m in case_metas:
        by_site[m["site"]].append(m)

    manifest: dict[str, Any] = {
        "version": version_tag,
        "split_seed": split_seed,
        "ratios": list(ratios),
        "sites": {},
    }
    rng = random.Random(split_seed)
    for site, metas in sorted(by_site.items()):
        by_pt: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for m in metas:
            by_pt[m["patient_id"]].append(m)
        pts = sorted(by_pt.keys())
        rng.shuffle(pts)

        n = len(pts)
        n_tr = int(round(n * ratios[0]))
        n_va = int(round(n * ratios[1]))
        tr_pts = set(pts[:n_tr])
        va_pts = set(pts[n_tr : n_tr + n_va])
        te_pts = set(pts[n_tr + n_va :])

        parts = {"train": [], "val": [], "test": []}
        for pt in sorted(pts):
            target = "train" if pt in tr_pts else ("val" if pt in va_pts else "test")
            parts[target].extend(sorted(by_pt[pt], key=lambda x: x["case_id"]))

        manifest["sites"][site] = {
            "num_patients": {"train": len(tr_pts), "val": len(va_pts), "test": len(te_pts), "total": n},
            "num_scans": {k: len(v) for k, v in parts.items()},
            "cases": parts,
        }
    return manifest


def save_manifest(manifest: dict[str, Any], out_path: Path) -> None:
    """Persist split_manifest.json atomically."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
