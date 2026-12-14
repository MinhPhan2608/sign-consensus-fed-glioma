#!/usr/bin/env python3
"""
CLI entrypoint matching `notebooks/14-unified-table3-scenarios-s0-s2-s3.ipynb`:
Unified Pres-Mean validation-selected cross-scenario benchmark across:
  - S0_AllJoin_R1 (all sites join R1)
  - S2_Controlled_Reversed_1_3_5 (reversed onboarding 5-3-1 with controlled local LR)
  - S3_Severe_SingleModality (extreme single-modality stress test)
for FedWeightedAvg, Fed_OPCM_Tuned (clean), Fed_TIES (k_r=0.25), and Fed_MSCR (k_r=0.25).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fed_mscr.config import get_repo_root, load_config, load_manifest

SCENARIO_SPECS = [
    ("S0_AllJoin_R1", "S0_AllJoin"),
    ("S2_Controlled_Reversed_1_3_5", "S2_Reversed"),
    ("S3_Severe_SingleModality", "S3_SingleMod"),
]

METHOD_SPECS = [
    ("FedWeightedAvg", "FedWeightedAvg", {}),
    ("Fed_OPCM_Tuned", "FedOPCM", {"use_stem_gating": False}),
    ("Fed_TIES", "FedTIES_kr025", {"top_k": 0.25}),
    ("Fed_MSCR", "FedMSCR_kr025", {"top_k": 0.25, "stem_gating": True, "stem_sign_consensus": True}),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Cross-Scenario Benchmark S0/S2/S3 (NB14).")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenarios", nargs="+", default=[s[0] for s in SCENARIO_SPECS])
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
    out_dir = args.out_dir or (repo_root / cfg["paths"]["results_dir"] / "results_unified_table3")

    for scen_key, scen_tag in SCENARIO_SPECS:
        if scen_key not in args.scenarios:
            continue
        scen_cfg = cfg["federated"]["scenarios"][scen_key]
        for method_name, m_tag, overrides in METHOD_SPECS:
            run_federated_2d_experiment(
                method_name=method_name,
                scenario_cfg=scen_cfg,
                cfg=cfg,
                manifest=manifest,
                store=store,
                out_dir=out_dir,
                device=device,
                seed=args.seed,
                pretrained_ckpt=ckpt_path,
                in_channels=8,
                freeze_bn=True,
                ablation_overrides=overrides,
                run_tag=f"UnifiedT3_{scen_tag}__{m_tag}",
            )


if __name__ == "__main__":
    main()
