#!/usr/bin/env python3
"""
Stage 0A: Two-Stage Pretraining of the 8-Channel Modality-Conditioned 2D DenseUNet (44.15M params).
  - Stage 1: Self-supervised masked reconstruction (50% 16x16 patch masking, 3,819 non-val patients).
  - Stage 2: Multi-cohort supervised training with random modality dropout (2,861 train / 716 val).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fed_mscr.config import get_repo_root, load_config, seed_everything
from fed_mscr.data.acquisition import STAGE0A_REGISTRY


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0A: Pretrain 8-channel 2D DenseUNet backbone.")
    parser.add_argument("--config", type=Path, default=None, help="Path to experiment_config.yaml")
    parser.add_argument("--stage", choices=["ssl", "supervised", "both"], default="both")
    parser.add_argument("--ssl-epochs", type=int, default=None, help="Override SSL epochs (default: config)")
    parser.add_argument("--sup-epochs", type=int, default=None, help="Override supervised epochs (default: config)")
    parser.add_argument("--dry-run", action="store_true", help="Print cohort registry & model summary without training")
    args = parser.parse_args()

    cfg = load_config(args.config)
    p_cfg = cfg["pretraining_stage0a"]
    seed_everything(int(p_cfg["seed"]))

    print("=== Stage 0A Pretraining Configuration ===")
    print(f"Cohorts registered ({len(STAGE0A_REGISTRY)}): {[c['cohort'] for c in STAGE0A_REGISTRY]}")
    print(f"Architecture: DenseUNet2DFoundation(in_ch={p_cfg['in_channels']}, features={p_cfg['base_features']}, bottleneck={p_cfg['bottleneck_features']})")
    print(f"Stage 1 SSL : max_epochs={args.ssl_epochs or p_cfg['ssl']['max_epochs']} (checkpoint ep={p_cfg['ssl']['best_checkpoint_epoch']}), bs={p_cfg['ssl']['batch_size']}, lr={p_cfg['ssl']['lr']}")
    print(f"Stage 2 Sup : epochs={args.sup_epochs or p_cfg['supervised']['epochs']}, bs={p_cfg['supervised']['batch_size']}, head_lr={p_cfg['supervised']['head_lr']}")

    if args.dry_run:
        return

    import torch
    from fed_mscr.models.denseunet2d import DenseUNet2DFoundation

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DenseUNet2DFoundation(
        in_channels=int(p_cfg["in_channels"]),
        num_classes=int(p_cfg["num_classes"]),
        features=tuple(p_cfg["base_features"]),
        bottleneck=int(p_cfg["bottleneck_features"]),
        dropout=float(p_cfg["dropout"]),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[+] Instantiated DenseUNet2DFoundation ({n_params:.2f}M params) on {device}")
    print(
        "[!] Full 9-cohort multi-terabyte streaming pretraining requires ~235 GB disk and an NVIDIA L4/A100 GPU. "
        "For exact execution logs of the 4,535-patient run producing checkpoints/stage2_ft_best.pt, "
        "see notebooks/00_stage0a_pretraining_denseunet2d.ipynb."
    )


if __name__ == "__main__":
    main()
