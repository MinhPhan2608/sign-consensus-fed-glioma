#!/usr/bin/env python3
"""
Stage 2B: Complete 9-Method Pretrained Federated Adaptation Benchmark on Scenario S1 (1-3-5 Staggered).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fed_mscr.config import get_repo_root, load_config, load_manifest

ALL_9_METHODS = [
    "FedWeightedAvg",
    "FedProx",
    "Fed_TaskArithmetic",
    "Fed_TIES",
    "Fed_DARE",
    "Fed_ModConsist",
    "Fed_OPCM_Tuned",
    "Fed_MSCR",
    "Fed_MHCM_Proposed",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2B: 9-Method Pretrained FL Benchmark on Scenario S1.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--methods", nargs="+", default=ALL_9_METHODS, help="Subset of methods to run")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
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
    out_dir = args.out_dir or (repo_root / cfg["paths"]["results_dir"] / "results_stage2b_s1_foundation_9methods")
    s1_cfg = cfg["federated"]["scenarios"]["S1_Staggered_1_3_5"]

    for method in args.methods:
        run_federated_2d_experiment(
            method_name=method,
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
            run_tag=f"S1_{method}",
        )


if __name__ == "__main__":
    main()
