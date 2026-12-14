#!/usr/bin/env python3
"""
CLI entrypoint matching `notebooks/11-cp2b-ablation-3seeds-part2.ipynb`:
Unified Pres-Mean 3-seed S1 benchmark (Part 2) + symmetric Fed-MSCR val k_r sweep:
  - StemGateOnly (k_r = 1.0, stem_gating=True, no body trimming) across seeds {42, 123, 2026}
  - Fed_TIES (k_r = 0.30) across seeds {42, 123, 2026}
  - FedAvg_ModDrop (local_mod_drop_prob = 0.50) across seeds {42, 123, 2026}
  - Fed_MSCR validation k_r sweep {0.15, 0.50} on Seed 42
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fed_mscr.config import get_repo_root, load_config, load_manifest

PART2_SPECS = [
    ("StemGateOnly", "CP2_StemGateOnly_kr100", {"top_k": 1.0, "stem_gating": True, "use_sign_consensus": False}),
    ("Fed_TIES", "CP2_FedTIES_kr030", {"top_k": 0.30}),
    ("FedAvg_ModDrop", "CP2_FedAvg_ModDrop", {"local_mod_drop_prob": 0.50}),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="3-Seed S1 Benchmark & Ablation Part 2 + MSCR k_r Sweep (NB11).")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--skip-mscr-sweep", action="store_true")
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
    out_dir = args.out_dir or (repo_root / cfg["paths"]["results_dir"] / "results_cp2b_ablation_part2")
    s1_cfg = cfg["federated"]["scenarios"]["S1_Staggered_1_3_5"]

    for seed in args.seeds:
        for method_name, prefix, overrides in PART2_SPECS:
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

    if not args.skip_mscr_sweep:
        for kr in (0.15, 0.50):
            run_federated_2d_experiment(
                method_name="Fed_MSCR",
                scenario_cfg=s1_cfg,
                cfg=cfg,
                manifest=manifest,
                store=store,
                out_dir=out_dir,
                device=device,
                seed=42,
                pretrained_ckpt=ckpt_path,
                in_channels=8,
                freeze_bn=True,
                ablation_overrides={"top_k": kr, "stem_gating": True, "stem_sign_consensus": True},
                run_tag=f"CP2_FedMSCR_kr{int(round(kr * 100)):03d}_seed42",
            )


if __name__ == "__main__":
    main()
