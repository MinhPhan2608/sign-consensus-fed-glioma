#!/usr/bin/env python3
"""
CLI entrypoint matching `notebooks/13-unified-table2-oracles-locals-and-baselines.ipynb`:
Unified Pres-Mean validation-selected S1 runs on Seed 42:
  - Centralized Oracles: Oracle_Full4Mod (evaluated on Full4 and S1 masks) & Oracle_S1Mask
  - 3 Pretrained Local-Only models (UCSF-PDGM, MU-Glioma-Post, RHUH-GBM)
  - Remaining FL baselines: FedProx, Fed_DARE, Fed_TaskArithmetic, Fed_ModConsist, Fed_MHCM_Proposed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fed_mscr.config import get_repo_root, load_config, load_manifest, resolve_canonical_clients


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified S1 Oracles, Local-Only, and FL Baselines (NB13).")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["oracles", "locals", "fl_baselines"],
        choices=["oracles", "locals", "fl_baselines"],
    )
    args = parser.parse_args()

    import torch
    from fed_mscr.data.datasets import LowRAMVolumeStore
    from fed_mscr.fl.trainer_2d import run_centralized_oracle, run_federated_2d_experiment

    repo_root = get_repo_root()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = load_manifest(repo_root / cfg["paths"]["manifest_path"])
    store = LowRAMVolumeStore(repo_root / cfg["paths"]["processed_dir"])
    ckpt_path = repo_root / cfg["paths"]["pretrained_ckpt"]
    out_dir = args.out_dir or (repo_root / cfg["paths"]["results_dir"] / "results_unified_table2")
    s1_cfg = cfg["federated"]["scenarios"]["S1_Staggered_1_3_5"]
    clients = resolve_canonical_clients(manifest)
    full4_masks = {s: [1.0, 1.0, 1.0, 1.0] for s in clients}

    if "oracles" in args.tasks:
        run_centralized_oracle(
            oracle_name="UnifiedT2_Oracle_Full4Mod",
            site_masks=full4_masks,
            cfg=cfg,
            manifest=manifest,
            store=store,
            out_dir=out_dir,
            device=device,
            pretrained_ckpt=ckpt_path,
            seed=args.seed,
            secondary_eval_masks=s1_cfg["masks"],
        )
        run_centralized_oracle(
            oracle_name="UnifiedT2_Oracle_S1Mask",
            site_masks=s1_cfg["masks"],
            cfg=cfg,
            manifest=manifest,
            store=store,
            out_dir=out_dir,
            device=device,
            pretrained_ckpt=ckpt_path,
            seed=args.seed,
        )

    if "locals" in args.tasks:
        for site in clients:
            single_site_cfg = {
                "join_rounds": {s: (1 if s == site else 999) for s in clients},
                "masks": s1_cfg["masks"],
                "controlled_local_lr": False,
            }
            run_federated_2d_experiment(
                method_name="FedWeightedAvg",
                scenario_cfg=single_site_cfg,
                cfg=cfg,
                manifest=manifest,
                store=store,
                out_dir=out_dir,
                device=device,
                seed=args.seed,
                pretrained_ckpt=ckpt_path,
                in_channels=8,
                freeze_bn=True,
                run_tag=f"UnifiedT2_Local2D_{site}",
            )

    if "fl_baselines" in args.tasks:
        for method_name, tag_name in [
            ("FedProx", "UnifiedT2_FedProx"),
            ("Fed_DARE", "UnifiedT2_FedDARE"),
            ("Fed_TaskArithmetic", "UnifiedT2_FedTaskArith"),
            ("Fed_ModConsist", "UnifiedT2_FedModConsist"),
            ("Fed_MHCM_Proposed", "UnifiedT2_FedMHCM"),
        ]:
            run_federated_2d_experiment(
                method_name=method_name,
                scenario_cfg=s1_cfg,
                cfg=cfg,
                manifest=manifest,
                store=store,
                out_dir=out_dir,
                device=device,
                seed=args.seed,
                pretrained_ckpt=ckpt_path,
                in_channels=8,
                freeze_bn=True,
                run_tag=f"{tag_name}_seed{args.seed}",
            )


if __name__ == "__main__":
    main()
