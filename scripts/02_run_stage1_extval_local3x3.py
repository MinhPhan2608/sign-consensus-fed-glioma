#!/usr/bin/env python3
"""
Stage 1: External Zero-Shot Validation (Full 4-Mod, S1 Clinical Masks, Single-Modality)
and Local-Only Single-Hospital 3x3 Cross-Hospital Generalization Matrix.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fed_mscr.config import get_repo_root, load_config, load_manifest, resolve_canonical_clients, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: External Zero-Shot Validation & Local-Only 3x3 Matrix.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from torch.utils.data import DataLoader
    from fed_mscr.data.datasets import LowRAMVolumeStore, build_2d_slice_dataset
    from fed_mscr.fl.trainer_2d import (
        _train_local_client_epoch,
        compute_site_class_weights,
        cosine_lr,
        evaluate_2d_split,
    )
    from fed_mscr.models.denseunet2d import load_pretrained_2d_checkpoint

    repo_root = get_repo_root()
    cfg = load_config(args.config)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = load_manifest(repo_root / cfg["paths"]["manifest_path"])
    store = LowRAMVolumeStore(repo_root / cfg["paths"]["processed_dir"])
    ckpt_path = repo_root / cfg["paths"]["pretrained_ckpt"]
    out_dir = args.out_dir or (repo_root / cfg["paths"]["results_dir"] / "results_stage1_extval_local3x3")
    out_dir.mkdir(parents=True, exist_ok=True)

    clients = resolve_canonical_clients(manifest)
    s1_masks = cfg["federated"]["scenarios"]["S1_Staggered_1_3_5"]["masks"]
    full_masks = {s: [1.0, 1.0, 1.0, 1.0] for s in clients}

    # Part A: External Zero-Shot Validation
    model = load_pretrained_2d_checkpoint(ckpt_path, device=device, in_channels=8)
    profiles = {
        "Full_4Mod": full_masks,
        "S1_ClinicalMask": s1_masks,
        "Only_T1ce": {s: [0.0, 0.0, 1.0, 0.0] for s in clients},
        "Only_FLAIR": {s: [1.0, 0.0, 0.0, 0.0] for s in clients},
    }
    for split_name in ("val", "test"):
        for prof_name, p_masks in profiles.items():
            csv_p = out_dir / f"ExtVal_Foundation_{split_name}_{prof_name}_per_case.csv"
            summ, _ = evaluate_2d_split(model, manifest, store, split_name, p_masks, device, compute_surface=True, csv_out=csv_p)
            print(f"[ExtVal | {split_name:4s} | {prof_name:15s}] Dice={summ['Pooled_Pt_Mean_Dice']:.4f} | HD95={summ['Pooled_Pt_Mean_HD95']:.2f}mm")

    # Part B: Local-Only Training per Hospital + Cross-Hospital 3x3 Evaluation
    fl_cfg = cfg["federated"]
    for site in clients:
        loc_model = load_pretrained_2d_checkpoint(ckpt_path, device=device, in_channels=8)
        loader = DataLoader(
            build_2d_slice_dataset(manifest["sites"][site]["cases"]["train"], store, s1_masks[site], in_channels=8),
            batch_size=int(fl_cfg["batch_size"]),
            shuffle=True,
        )
        cw = compute_site_class_weights(manifest, store, site)
        best_val = -1.0
        best_ckpt = out_dir / f"Local_foundation_{site}_best.pt"
        for r in range(1, int(fl_cfg["rounds"]) + 1):
            lr_h = cosine_lr(r - 1, int(fl_cfg["rounds"]), float(fl_cfg["lr_head_init"]), float(fl_cfg["lr_head_min"]))
            _train_local_client_epoch(
                loc_model, loader, cw, device, lr_h, float(fl_cfg["lr_backbone_mult"]),
                float(fl_cfg["weight_decay"]), float(fl_cfg["grad_clip"]),
                int(fl_cfg["local_epochs"]), int(fl_cfg["max_steps_per_epoch"]),
                freeze_bn=True, in_channels=8,
            )
            val_s, _ = evaluate_2d_split(loc_model, manifest, store, "val", {site: s1_masks[site]}, device, compute_surface=False)
            if val_s["Pooled_Pt_Mean_Dice"] > best_val:
                best_val = float(val_s["Pooled_Pt_Mean_Dice"])
                torch.save({"round": r, "model_state_dict": {k: v.cpu() for k, v in loc_model.state_dict().items()}}, best_ckpt)

        loc_model.load_state_dict(torch.load(best_ckpt, map_location="cpu", weights_only=False)["model_state_dict"])
        test_s, _ = evaluate_2d_split(
            loc_model, manifest, store, "test", s1_masks, device,
            compute_surface=True, csv_out=out_dir / f"Local_foundation_{site}_test_per_case.csv",
        )
        print(f"[Local 2D | {site:14s}] Pooled Test Dice={test_s['Pooled_Pt_Mean_Dice']:.4f} | HD95={test_s['Pooled_Pt_Mean_HD95']:.2f}mm")


if __name__ == "__main__":
    main()
