#!/usr/bin/env python3
"""
Stage 3: Controlled Cross-Scenario Benchmark across S0 (All-Join R1), S2 (Controlled Reversed 1-3-5),
and S3 (Severe Single-Modality) for the Top-4 Validation-Selected Federated Methods.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fed_mscr.config import get_repo_root, load_config, load_manifest

DEFAULT_SCENARIOS = [
    "S0_AllJoin_R1",
    "S2_Controlled_Reversed_1_3_5",
    "S3_Severe_SingleModality",
]
DEFAULT_TOP4 = ["FedWeightedAvg", "Fed_OPCM_Tuned", "Fed_MSCR", "Fed_TIES"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Cross-Scenario Benchmark (S0, S2, S3).")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--scenarios", nargs="+", default=DEFAULT_SCENARIOS)
    parser.add_argument("--methods", nargs="+", default=DEFAULT_TOP4)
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
    out_dir = args.out_dir or (repo_root / cfg["paths"]["results_dir"] / "results_stage3_s0_s2_s3_top4")

    for sc_name in args.scenarios:
        sc_cfg = cfg["federated"]["scenarios"][sc_name]
        for method in args.methods:
            run_federated_2d_experiment(
                method_name=method,
                scenario_cfg=sc_cfg,
                cfg=cfg,
                manifest=manifest,
                store=store,
                out_dir=out_dir,
                device=device,
                seed=args.seed,
                pretrained_ckpt=ckpt_path,
                in_channels=8,
                freeze_bn=True,
                run_tag=f"{sc_name}__{method}",
            )


if __name__ == "__main__":
    main()
