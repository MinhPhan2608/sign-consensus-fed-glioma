#!/usr/bin/env python3
"""
CLI entrypoint matching `notebooks/10-cp2a-ablation-3seeds-part1.ipynb`:
Unified Pres-Mean 3-seed S1 benchmark (Part 1):
  - FedWeightedAvg
  - Fed_TIES (k_r = 0.25)
  - Fed_MSCR (k_r = 0.25, stem_sign_consensus=True)
  - Fed_MSCR without stem sign-consensus (k_r = 0.25, stem_sign_consensus=False)
  - Fed_OPCM_Tuned (unconfounded, use_stem_gating=False)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fed_mscr.config import get_repo_root, load_config, load_manifest

PART1_SPECS = [
    ("FedWeightedAvg", "CP2_FedWeightedAvg", {}),
    ("Fed_TIES", "CP2_FedTIES_kr025", {"top_k": 0.25}),
    ("Fed_MSCR", "CP2_FedMSCR_kr025", {"top_k": 0.25, "stem_gating": True, "stem_sign_consensus": True}),
    ("Fed_MSCR", "CP2_FedMSCR_NoStemSC_kr025", {"top_k": 0.25, "stem_gating": True, "stem_sign_consensus": False}),
    ("Fed_OPCM_Tuned", "CP2_FedOPCM", {"use_stem_gating": False}),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="3-Seed S1 Benchmark & Ablation Part 1 (NB10).")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    args = parser.parse_args()

    import torch
    from fed_mscr.data.datasets import LowRAMVolumeStore
    from fed_mscr.fl.trainer_2d import run_federated_2d_experiment

    repo_root = get_repo_root()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = load_manifest(repo_root / cfg["paths"]["manifest_path"])
    store = LowRAMVolumeStore(repo_root / cfg["paths"]["processed_dir"])
    ckpt_path = repo_root / cfg["paths"]["pretrained_ckpt"]
    out_dir = args.out_dir or (repo_root / cfg["paths"]["results_dir"] / "results_cp2a_ablation_part1")
    s1_cfg = cfg["federated"]["scenarios"]["S1_Staggered_1_3_5"]

    for seed in args.seeds:
        for method_name, prefix, overrides in PART1_SPECS:
            run_federated_2d_experiment(
                method_name=method_name,
                scenario_cfg=s1_cfg,
                cfg=cfg,
                manifest=manifest,
                store=store,
                out_dir=out_dir,
                device=device,
                seed=seed,
                pretrained_ckpt=ckpt_path,
                in_channels=8,
                freeze_bn=True,
                ablation_overrides=overrides,
                run_tag=f"{prefix}_seed{seed}",
            )


if __name__ == "__main__":
    main()
