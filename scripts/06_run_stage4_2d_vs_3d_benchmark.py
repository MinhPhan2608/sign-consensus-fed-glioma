#!/usr/bin/env python3
"""
Stage 4: Head-to-Head 2D Pretrained Backbone vs 3D SOTA (MONAI Pretrained BraTS 3D SegResNet,
8-ch 3D SegResNet, 8-ch 3D SwinUNETR) across 1/3/5 mm Thick-Slice Anisotropy, Small-N Local RHUH,
and Pure-GPU Synchronized Hardware Profiling.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fed_mscr.config import get_repo_root, load_config, load_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: 2D vs 3D SOTA & Thick-Slice Hardware Benchmark.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--hardware-only", action="store_true", help="Run only pure-GPU VRAM & latency profiling")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from fed_mscr.data.datasets import LowRAMVolumeStore
    from fed_mscr.fl.trainer_3d import (
        benchmark_pure_gpu_hardware,
        evaluate_thick_slice_benchmark,
        train_3d_sota_federated,
    )
    from fed_mscr.models.denseunet2d import load_pretrained_2d_checkpoint
    from fed_mscr.models.models3d import (
        build_segresnet_3d,
        build_swinunetr_3d,
        load_monai_pretrained_brats_segresnet3d,
    )

    repo_root = get_repo_root()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir or (repo_root / cfg["paths"]["results_dir"] / "results_stage4_2d_vs_3d_sota")
    out_dir.mkdir(parents=True, exist_ok=True)

    hw_rows = benchmark_pure_gpu_hardware(device, out_dir / "benchmark_hardware_fair_gpu_only.csv")
    print(f"[Stage 4] Pure-GPU hardware benchmark exported ({len(hw_rows)} profiles).")
    if args.hardware_only:
        return

    manifest = load_manifest(repo_root / cfg["paths"]["manifest_path"])
    store = LowRAMVolumeStore(repo_root / cfg["paths"]["processed_dir"])
    s0_masks = cfg["federated"]["scenarios"]["S0_AllJoin_R1"]["masks"]
    z_factors = [int(v) for v in cfg["benchmark_3d"]["thick_slice_factors"]]

    # Train 3D from-scratch S0 and Local RHUH baselines
    seg3d_ckpt = train_3d_sota_federated("SegResNet3D_S0_FedAvg", cfg, manifest, store, s0_masks, out_dir, device, seed=args.seed)
    swin3d_ckpt = train_3d_sota_federated("SwinUNETR3D_S0_FedAvg", cfg, manifest, store, s0_masks, out_dir, device, seed=args.seed)
    train_3d_sota_federated("SegResNet3D_Local_RHUH", cfg, manifest, store, s0_masks, out_dir, device, clients_subset=["rhuh_gbm"], seed=args.seed)
    train_3d_sota_federated("SwinUNETR3D_Local_RHUH", cfg, manifest, store, s0_masks, out_dir, device, clients_subset=["rhuh_gbm"], seed=args.seed)

    # Evaluate thick-slice stress test across 2D Zero-Shot, Pretrained 3D MONAI, and 3D Scratch
    all_summ = []
    m2d_zs = load_pretrained_2d_checkpoint(repo_root / cfg["paths"]["pretrained_ckpt"], device=device)
    all_summ.extend(evaluate_thick_slice_benchmark("2D_Pretrained_ZeroShot", "2d", m2d_zs, manifest, store, s0_masks, z_factors, device, out_dir))

    m3d_monai, _ = load_monai_pretrained_brats_segresnet3d(device=device, repo_id=cfg["benchmark_3d"]["monai_pretrained_repo"])
    all_summ.extend(evaluate_thick_slice_benchmark("3D_MONAI_BraTS_ZeroShot", "3d_monai", m3d_monai, manifest, store, s0_masks, z_factors, device, out_dir))

    m3d_seg = build_segresnet_3d(8, 4).to(device)
    m3d_seg.load_state_dict(torch.load(seg3d_ckpt, map_location="cpu", weights_only=False)["model_state_dict"])
    all_summ.extend(evaluate_thick_slice_benchmark("3D_SegResNet_8ch_Scratch", "3d_8ch", m3d_seg, manifest, store, s0_masks, z_factors, device, out_dir))

    m3d_swin = build_swinunetr_3d(8, 4).to(device)
    m3d_swin.load_state_dict(torch.load(swin3d_ckpt, map_location="cpu", weights_only=False)["model_state_dict"])
    all_summ.extend(evaluate_thick_slice_benchmark("3D_SwinUNETR_8ch_Scratch", "3d_8ch", m3d_swin, manifest, store, s0_masks, z_factors, device, out_dir))

    with open(out_dir / "stage4_thick_slice_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_summ[0].keys()))
        w.writeheader()
        w.writerows(all_summ)
    print(f"[Stage 4] Thick-slice benchmark summary saved to {out_dir / 'stage4_thick_slice_summary.csv'}")


if __name__ == "__main__":
    main()
