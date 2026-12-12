#!/usr/bin/env python3
"""
Stage 2A: From-Scratch Federated Baselines on Scenario S1 (4-ch vs 8-ch, FreezeBN / UnfreezeBN / FedBN).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fed_mscr.config import get_repo_root, load_config, load_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2A: From-Scratch Federated Baselines on S1.")
    parser.add_argument("--config", type=Path, default=None)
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
    out_dir = args.out_dir or (repo_root / cfg["paths"]["results_dir"] / "results_stage2a_s1_scratch")
    s1_cfg = cfg["federated"]["scenarios"]["S1_Staggered_1_3_5"]

    configs = [
        ("Scratch_4ch_FreezeBN_FedWeightedAvg", 4, True, False),
        ("Scratch_4ch_UnfreezeBN_FedWeightedAvg", 4, False, False),
        ("Scratch_8ch_FreezeBN_FedWeightedAvg", 8, True, False),
        ("Scratch_8ch_FedBN_FedWeightedAvg", 8, False, True),
    ]
    for tag, in_ch, freeze_bn, fedbn in configs:
        run_federated_2d_experiment(
            method_name="FedWeightedAvg",
            scenario_cfg=s1_cfg,
            cfg=cfg,
            manifest=manifest,
            store=store,
            out_dir=out_dir,
            device=device,
            seed=args.seed,
            pretrained_ckpt=None,
            in_channels=in_ch,
            freeze_bn=freeze_bn,
            fedbn=fedbn,
            run_tag=tag,
        )


if __name__ == "__main__":
    main()
