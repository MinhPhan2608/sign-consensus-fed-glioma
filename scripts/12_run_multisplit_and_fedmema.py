#!/usr/bin/env python3
"""
CLI entrypoint matching `notebooks/12-cp3-multisplit-and-fedmema-baseline.ipynb`:
  1. Exact-count patient-level multi-split CV (Split100 and Split2025; each N_test=53)
     for FedWeightedAvg, FedAvg_ModDrop, Fed_MSCR (k_r=0.25), and Fed_TIES (k_r=0.25).
  2. 3-seed FedMEMA-Style baseline (8-ch stem gating + cosine bottleneck anchor loss) on S1.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fed_mscr.config import get_repo_root, load_config, load_manifest

MULTISPLIT_SPECS = [
    ("FedWeightedAvg", "FedWeightedAvg", {}),
    ("FedAvg_ModDrop", "FedAvg_ModDrop", {"local_mod_drop_prob": 0.50}),
    ("Fed_MSCR", "FedMSCR_kr025", {"top_k": 0.25, "stem_gating": True, "stem_sign_consensus": True}),
    ("Fed_TIES", "FedTIES_kr025", {"top_k": 0.25}),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact-Count Multi-Split CV & 3-Seed FedMEMA-Style Baseline (NB12).")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--split-seeds", nargs="+", type=int, default=[100, 2025])
    parser.add_argument("--fedmema-seeds", nargs="+", type=int, default=[42, 123, 2026])
    args = parser.parse_args()

    import torch
    from fed_mscr.data.datasets import LowRAMVolumeStore
    from fed_mscr.fl.trainer_2d import make_resplit_manifest, run_federated_2d_experiment

    repo_root = get_repo_root()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = load_manifest(repo_root / cfg["paths"]["manifest_path"])
    store = LowRAMVolumeStore(repo_root / cfg["paths"]["processed_dir"])
    ckpt_path = repo_root / cfg["paths"]["pretrained_ckpt"]
    out_dir = args.out_dir or (repo_root / cfg["paths"]["results_dir"] / "results_cp3_multisplit_fedmema")
    s1_cfg = cfg["federated"]["scenarios"]["S1_Staggered_1_3_5"]

    for split_seed in args.split_seeds:
        resplit_manifest = make_resplit_manifest(manifest, split_seed=split_seed)
        for method_name, tag_suffix, overrides in MULTISPLIT_SPECS:
            run_federated_2d_experiment(
                method_name=method_name,
                scenario_cfg=s1_cfg,
                cfg=cfg,
                manifest=resplit_manifest,
                store=store,
                out_dir=out_dir,
                device=device,
                seed=42,
                pretrained_ckpt=ckpt_path,
                in_channels=8,
                freeze_bn=True,
                ablation_overrides=overrides,
                run_tag=f"CP3_Split{split_seed}_{tag_suffix}",
            )

    for seed in args.fedmema_seeds:
        run_federated_2d_experiment(
            method_name="FedMEMA_Style",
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
            ablation_overrides={"anchor_weight": 0.10},
            run_tag=f"CP3_FedMEMA_Style_seed{seed}",
        )


if __name__ == "__main__":
    main()
