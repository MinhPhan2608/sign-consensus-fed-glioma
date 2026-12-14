#!/usr/bin/env python3
"""
Stage 0B: End-to-End Overlap-Audited Data Acquisition, Two-Layer Audit, Preprocessing & Manifest Builder.
Downloads reference BraTS21 (1,252 unique) and BraTS24-GLI (1,809) fingerprint banks, audits UCSF-PDGM,
MU-Glioma-Post, and RHUH-GBM against pretraining leakage, fixes negative backgrounds, and builds
data/processed/split_manifest.json (342 patients / 590 scans, 70/15/15 patient-level splits).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fed_mscr.config import get_repo_root, load_config, seed_everything
from fed_mscr.data.acquisition import run_stage0b_full_audit_and_build


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0B: Acquire, audit, preprocess, and split clinical cohorts.")
    parser.add_argument("--config", type=Path, default=None, help="Path to experiment_config.yaml")
    args = parser.parse_args()

    repo_root = get_repo_root()
    cfg = load_config(args.config)
    seed_everything(int(cfg["audit_stage0b"]["split_seed"]))

    manifest = run_stage0b_full_audit_and_build(cfg, repo_root)
    print("\n=== Final Overlap-Audited Clinical Benchmark Manifest ===")
    for site, info in manifest["sites"].items():
        print(f"  {site:16s} | Patients={info['num_patients']} | Scans={info['num_scans']}")


if __name__ == "__main__":
    main()
