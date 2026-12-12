"""From-scratch dataset acquisition & streaming ingestion for Stage 0A and Stage 0B cohorts."""

from __future__ import annotations

import json
import os
import re
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from fed_mscr.data.audit import (
    audit_ucsf_metadata_layer1,
    compute_3d_fingerprint,
    match_fingerprint_against_bank,
)
from fed_mscr.data.preprocessing import (
    build_patient_stratified_manifest,
    preprocess_case_full_fov,
    save_manifest,
)

STAGE0A_REGISTRY = [
    {"cohort": "brats2024_gli_hf", "source": "huggingface", "repo_ids": ["Spirit-26/BraTS-2024-Complete"], "allow_patterns": ["BraTS-GLI/*.nii*", "BraTS-GLI/**/*.nii*"], "seg_format": "brats_2024_post", "priority": 100},
    {"cohort": "brats2024_ped_hf", "source": "huggingface", "repo_ids": ["Spirit-26/BraTS-2024-Complete"], "allow_patterns": ["BraTS-PED/*.nii*", "BraTS-PED/**/*.nii*"], "seg_format": "brats_2023", "priority": 98},
    {"cohort": "brats2024_men_rt_hf", "source": "huggingface", "repo_ids": ["Spirit-26/BraTS-2024-Complete"], "allow_patterns": ["BraTS-MEN-RT/*.nii*", "BraTS-MEN-RT/**/*.nii*"], "seg_format": "binary_wt", "priority": 96},
    {"cohort": "brats2023_ssa_hf", "source": "huggingface", "repo_ids": ["Angelou0516/brats2023-ssa", "MedOtter/brats2023-ssa"], "allow_patterns": ["*.nii*", "*.tar*", "*.zip"], "seg_format": "brats_2023", "priority": 94},
    {"cohort": "brats_met24_kaggle", "source": "kaggle", "slug": "ahmedfb/bratsmet24", "seg_format": "brats_2023", "priority": 92},
    {"cohort": "brats2021_kaggle", "source": "kaggle", "slug": "dschettler8845/brats-2021-task1", "seg_format": "brats_legacy", "priority": 85},
    {"cohort": "brats2020_kaggle", "source": "kaggle", "slug": "awsaf49/brats20-dataset-training-validation", "seg_format": "brats_legacy", "priority": 75},
    {"cohort": "molab_bm_figshare", "source": "figshare_collection", "collection_id": 6194104, "seg_format": "binary_wt", "priority": 70},
    {"cohort": "ixi_unlabeled_hf", "source": "huggingface", "repo_ids": ["Yoorick/ixi-t1-t2-paired-raw"], "allow_patterns": ["*.nii*", "*.tar*", "*.zip"], "seg_format": "unlabeled", "priority": 10},
]


def build_brats21_fingerprint_bank(out_json: Path, tmp_dir: Path, slug: str = "dschettler8845/brats-2021-task1") -> dict[str, Any]:
    """Stream all BraTS 2021 tar archives via kagglehub and build the 1,252-case 3D fingerprint bank."""
    if out_json.exists():
        data = json.loads(out_json.read_text(encoding="utf-8"))
        if data.get("__complete__"):
            return {k: v for k, v in data.items() if not k.startswith("__")}

    import kagglehub
    import nibabel as nib

    ds_root = Path(kagglehub.dataset_download(slug))
    tar_files = sorted(ds_root.rglob("*.tar"))
    bank: dict[str, Any] = {}
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for tf_path in tar_files:
        with tarfile.open(tf_path, "r") as tf:
            members = [m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith((".nii", ".nii.gz"))]
            by_cid: dict[str, dict[str, Any]] = defaultdict(dict)
            for m in members:
                fn = Path(m.name).name.lower()
                cid = Path(m.name).parent.name or Path(m.name).stem.split("_")[0]
                if "_t1ce." in fn or "-t1c." in fn:
                    by_cid[cid]["t1ce"] = m
            for cid, files in sorted(by_cid.items()):
                if cid in bank or "t1ce" not in files:
                    continue
                m = files["t1ce"]
                ext_fp = tmp_dir / f"{cid}_t1ce.nii.gz"
                with tf.extractfile(m) as src_f, open(ext_fp, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                vol = nib.as_closest_canonical(nib.load(str(ext_fp))).get_fdata(dtype=np.float32)
                bank[cid] = compute_3d_fingerprint(vol)
                ext_fp.unlink(missing_ok=True)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    bank_save = dict(bank)
    bank_save["__complete__"] = True
    out_json.write_text(json.dumps(bank_save), encoding="utf-8")
    return bank


def build_brats24_gli_fingerprint_bank(out_json: Path, tmp_dir: Path, repo_id: str = "Spirit-26/BraTS-2024-Complete") -> dict[str, Any]:
    """Stream all BraTS 2024 GLI T1ce volumes from HuggingFace and build the 1,809-case fingerprint bank."""
    if out_json.exists():
        data = json.loads(out_json.read_text(encoding="utf-8"))
        if data.get("__complete__"):
            return {k: v for k, v in data.items() if not k.startswith("__")}

    import nibabel as nib
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", token=os.environ.get("HF_TOKEN"))
    t1c_files = sorted(f for f in files if "BraTS-GLI" in f and f.lower().endswith(("-t1c.nii.gz", "_t1ce.nii.gz")))
    bank: dict[str, Any] = {}
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for rel in t1c_files:
        cid = Path(rel).parent.name
        if cid in bank:
            continue
        local_fp = hf_hub_download(repo_id=repo_id, filename=rel, repo_type="dataset", local_dir=str(tmp_dir), token=os.environ.get("HF_TOKEN"))
        vol = nib.as_closest_canonical(nib.load(local_fp)).get_fdata(dtype=np.float32)
        bank[cid] = compute_3d_fingerprint(vol)
        Path(local_fp).unlink(missing_ok=True)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    bank_save = dict(bank)
    bank_save["__complete__"] = True
    out_json.write_text(json.dumps(bank_save), encoding="utf-8")
    return bank


def _bank_to_arrays(bank: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    ids = sorted(bank.keys())
    vecs = np.stack([np.asarray(bank[k]["vec"], dtype=np.float32) for k in ids], axis=0)
    quants = np.stack([np.asarray(bank[k]["quantiles"], dtype=np.float32) for k in ids], axis=0)
    return vecs, quants, ids


def _ingest_hf_cohort(
    site_name: str,
    repo_id: str,
    seg_format: str,
    cases_dir: Path,
    tmp_dir: Path,
    b21_arrays: tuple[np.ndarray, np.ndarray, list[str]],
    b24_arrays: tuple[np.ndarray, np.ndarray, list[str]],
    excluded_patients: set[str] | None = None,
    cosine_thr: float = 0.970,
    q_diff_thr: float = 0.030,
) -> list[dict[str, Any]]:
    """Download, audit against BraTS21 + BraTS24-GLI banks, and save compressed Full-FOV .npz volumes."""
    import nibabel as nib
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", token=os.environ.get("HF_TOKEN"))

    # Group files per scan (site-specific naming conventions)
    scans: dict[str, dict[str, str]] = defaultdict(dict)
    for f in all_files:
        low = f.lower()
        if not low.endswith((".nii", ".nii.gz")):
            continue
        if site_name == "mu_glioma_post":
            if not (f.startswith("images_native/") or "tumor_mask_multiclass" in low):
                continue
            m = re.search(r"(PatientID_\d+)/(Timepoint_\d+)/", f)
            if not m:
                continue
            scan_key = f"{m.group(1)}__{m.group(2)}"
            fname = Path(f).name.lower()
            if "tumor_mask_multiclass" in fname:
                scans[scan_key]["seg"] = f
            elif fname.startswith("flair"):
                scans[scan_key]["flair"] = f
            elif fname.startswith("t1c"):
                scans[scan_key]["t1ce"] = f
            elif fname.startswith("t1."):
                scans[scan_key]["t1"] = f
            elif fname.startswith("t2."):
                scans[scan_key]["t2"] = f
        elif site_name == "ucsf_pdgm":
            m = re.search(r"(UCSF-PDGM-\d+)", f)
            if not m:
                continue
            scan_key = m.group(1)
            fname = Path(f).name.lower()
            if "tumor_segmentation" in fname or "_seg." in fname:
                scans[scan_key]["seg"] = f
            elif "flair" in fname:
                scans[scan_key]["flair"] = f
            elif "t1c" in fname or "t1ce" in fname:
                scans[scan_key]["t1ce"] = f
            elif "_t1." in fname or "_t1_" in fname:
                scans[scan_key]["t1"] = f
            elif "_t2." in fname or "_t2_" in fname:
                scans[scan_key]["t2"] = f
        elif site_name == "rhuh_gbm":
            m = re.search(r"(RHUH-\d+)/(\d+)/", f)
            if not m:
                continue
            scan_key = f"{m.group(1)}_tp{m.group(2)}"
            fname = Path(f).name.lower()
            if "segmentation" in fname or "_seg." in fname:
                scans[scan_key]["seg"] = f
            elif "flair" in fname:
                scans[scan_key]["flair"] = f
            elif "t1ce" in fname or "t1c" in fname:
                scans[scan_key]["t1ce"] = f
            elif "_t1." in fname:
                scans[scan_key]["t1"] = f
            elif "_t2." in fname:
                scans[scan_key]["t2"] = f

    b21_v, b21_q, b21_ids = b21_arrays
    b24_v, b24_q, b24_ids = b24_arrays
    cases_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    kept_by_pt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    flagged_pts: set[str] = set(excluded_patients or set())

    for scan_key, rel_map in sorted(scans.items()):
        if not all(k in rel_map for k in ("flair", "t1", "t1ce", "t2", "seg")):
            continue
        pt_id = scan_key.split("__")[0].split("_tp")[0]
        if pt_id in flagged_pts:
            continue

        case_id = f"{site_name}__{scan_key}"
        npz_path = cases_dir / f"{case_id}.npz"
        meta_path = cases_dir / f"{case_id}_meta.json"
        if npz_path.exists() and meta_path.exists():
            kept_by_pt[pt_id].append(json.loads(meta_path.read_text(encoding="utf-8")))
            continue

        local_mods: dict[str, Path] = {}
        for k, rel in rel_map.items():
            lp = Path(hf_hub_download(repo_id=repo_id, filename=rel, repo_type="dataset", local_dir=str(tmp_dir), token=os.environ.get("HF_TOKEN")))
            local_mods[k] = lp

        t1ce_vol = nib.as_closest_canonical(nib.load(str(local_mods["t1ce"]))).get_fdata(dtype=np.float32)
        fp = compute_3d_fingerprint(t1ce_vol)
        dup21, c21, q21, id21 = match_fingerprint_against_bank(fp, b21_v, b21_q, b21_ids, cosine_thr, q_diff_thr)
        dup24, c24, q24, id24 = match_fingerprint_against_bank(fp, b24_v, b24_q, b24_ids, cosine_thr, q_diff_thr)

        if dup21 or dup24:
            flagged_pts.add(pt_id)
        else:
            img_zchw, seg_zhw, spacing_zyx, valid_z = preprocess_case_full_fov(
                {m: local_mods[m] for m in ("flair", "t1", "t1ce", "t2")},
                local_mods["seg"],
                seg_format=seg_format,
            )
            np.savez_compressed(npz_path, image=img_zchw, seg=seg_zhw)
            meta = {
                "case_id": case_id,
                "site": site_name,
                "patient_id": pt_id,
                "npz_relpath": f"cases_npz/{npz_path.name}",
                "shape_zchw": list(img_zchw.shape),
                "spacing_zyx": spacing_zyx,
                "valid_z": valid_z,
                "audit_b21_cos": c21,
                "audit_b21_qd": q21,
                "audit_b21_match": id21,
                "audit_b24_cos": c24,
                "audit_b24_qd": q24,
                "audit_b24_match": id24,
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            kept_by_pt[pt_id].append(meta)

        for lp in local_mods.values():
            lp.unlink(missing_ok=True)

    # Patient-level exclusion: if ANY timepoint matched BraTS21/24, drop ALL timepoints of that patient
    clean_metas: list[dict[str, Any]] = []
    for pt_id, mlist in sorted(kept_by_pt.items()):
        if pt_id in flagged_pts:
            for m in mlist:
                (cases_dir.parent / m["npz_relpath"]).unlink(missing_ok=True)
                (cases_dir / f"{m['case_id']}_meta.json").unlink(missing_ok=True)
            continue
        clean_metas.extend(mlist)
    return clean_metas


def run_stage0b_full_audit_and_build(cfg: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    """Execute end-to-end Stage 0B acquisition, 2-layer leakage audit, and manifest generation."""
    fp_dir = repo_root / cfg["paths"]["fingerprint_bank_dir"]
    raw_dir = repo_root / cfg["paths"]["raw_dir"]
    proc_dir = repo_root / cfg["paths"]["processed_dir"]
    cases_dir = repo_root / cfg["paths"]["cases_dir"]
    manifest_path = repo_root / cfg["paths"]["manifest_path"]

    ucsf_csv = repo_root / cfg["metadata_files"]["ucsf_metadata_csv"]
    brats21_xlsx = repo_root / cfg["metadata_files"]["brats21_tcia_mapping_xlsx"]
    ucsf_layer1_excl = audit_ucsf_metadata_layer1(ucsf_csv, brats21_xlsx)
    print(f"[Stage 0B] Layer 1 UCSF-PDGM metadata union exclusions: {len(ucsf_layer1_excl)} patients")

    b21_bank = build_brats21_fingerprint_bank(
        fp_dir / "brats21_fp_bank.json",
        raw_dir / "tmp_b21",
        slug=cfg["audit_stage0b"]["kaggle_slugs"]["brats21"],
    )
    b24_bank = build_brats24_gli_fingerprint_bank(
        fp_dir / "brats24_gli_fp_bank.json",
        raw_dir / "tmp_b24",
        repo_id=cfg["audit_stage0b"]["hf_repos"]["brats24_gli"],
    )
    print(f"[Stage 0B] Reference fingerprint banks ready: BraTS21={len(b21_bank)} | BraTS24-GLI={len(b24_bank)}")

    b21_arr = _bank_to_arrays(b21_bank)
    b24_arr = _bank_to_arrays(b24_bank)
    thr = cfg["audit_stage0b"]["positive_control_thresholds"]

    all_clean: list[dict[str, Any]] = []
    cohorts = [
        ("ucsf_pdgm", cfg["audit_stage0b"]["hf_repos"]["ucsf_pdgm"], "brats_2023", ucsf_layer1_excl),
        ("mu_glioma_post", cfg["audit_stage0b"]["hf_repos"]["mu_glioma_post"], "brats_2024_post", None),
        ("rhuh_gbm", cfg["audit_stage0b"]["hf_repos"]["rhuh_gbm"], "brats_2023", None),
    ]
    for site, repo_id, seg_fmt, excl in cohorts:
        print(f"[Stage 0B] Auditing and ingesting {site} ({repo_id})...")
        site_metas = _ingest_hf_cohort(
            site_name=site,
            repo_id=repo_id,
            seg_format=seg_fmt,
            cases_dir=cases_dir,
            tmp_dir=raw_dir / f"tmp_{site}",
            b21_arrays=b21_arr,
            b24_arrays=b24_arr,
            excluded_patients=excl,
            cosine_thr=thr["cosine_min"],
            q_diff_thr=thr["quantile_diff_max"],
        )
        print(f"  -> Retained {len(site_metas)} clean zero-leakage scans for {site}")
        all_clean.extend(site_metas)

    manifest = build_patient_stratified_manifest(
        all_clean,
        split_seed=cfg["audit_stage0b"]["split_seed"],
        ratios=tuple(cfg["audit_stage0b"]["split_ratios"]),
    )
    save_manifest(manifest, manifest_path)
    print(f"[Stage 0B] Saved manifest to {manifest_path}")
    return manifest
