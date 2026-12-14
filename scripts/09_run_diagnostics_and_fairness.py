#!/usr/bin/env python3
"""
CLI entrypoint matching `notebooks/09-cp1-diagnostics-and-fairness.ipynb`:
  - CP1A: Zero-shot S1 evaluation (RawNoPost vs post-processed)
  - CP1B: Pretrained 3D MONAI BraTS FairFT (768 steps/site, 35% ModDrop, LR=3e-5) & 1/3/5 mm thick-slice
  - CP1C: Low-VRAM gradient-accumulation verification (Fed-TIES bs=4, accum=3)
  - CP1D: Extended-budget 36-round from-scratch 8-ch FedBN baseline
  - CP1E: In-plane non-square FOV audit across all 590 scans & Fed-TIES validation k_r sweep
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fed_mscr.config import get_repo_root, load_config, load_manifest, resolve_canonical_clients


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnostics, fairness controls, low-VRAM check, and val k_r sweep (NB09).")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["zeroshot", "fov_audit", "low_vram", "scratch_36rds", "ties_kr_sweep", "monai_fairft"],
        choices=["zeroshot", "fov_audit", "low_vram", "scratch_36rds", "ties_kr_sweep", "monai_fairft"],
    )
    args = parser.parse_args()

    import torch
    from fed_mscr.data.datasets import LowRAMVolumeStore
    from fed_mscr.fl.trainer_2d import evaluate_2d_split, run_federated_2d_experiment
    from fed_mscr.fl.trainer_3d import evaluate_thick_slice_benchmark, finetune_monai_brats_fairft
    from fed_mscr.models.denseunet2d import load_pretrained_2d_checkpoint

    repo_root = get_repo_root()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = load_manifest(repo_root / cfg["paths"]["manifest_path"])
    store = LowRAMVolumeStore(repo_root / cfg["paths"]["processed_dir"])
    ckpt_path = repo_root / cfg["paths"]["pretrained_ckpt"]
    out_dir = args.out_dir or (repo_root / cfg["paths"]["results_dir"] / "results_cp1_diagnostics")
    out_dir.mkdir(parents=True, exist_ok=True)
    s1_cfg = cfg["federated"]["scenarios"]["S1_Staggered_1_3_5"]
    s0_cfg = cfg["federated"]["scenarios"]["S0_AllJoin_R1"]
    full4_masks = {s: [1.0, 1.0, 1.0, 1.0] for s in resolve_canonical_clients(manifest)}

    if "zeroshot" in args.tasks:
        model = load_pretrained_2d_checkpoint(ckpt_path, device=device, in_channels=8)
        post_s, _ = evaluate_2d_split(
            model, manifest, store, "test", s1_cfg["masks"], device,
            compute_surface=True, csv_out=out_dir / "CP1A_ZeroShot_S1_post_test_per_case.csv", apply_postprocess=True,
        )
        raw_s, _ = evaluate_2d_split(
            model, manifest, store, "test", s1_cfg["masks"], device,
            compute_surface=False, csv_out=out_dir / "CP1A_ZeroShot_S1_raw_test_per_case.csv", apply_postprocess=False,
        )
        (out_dir / "CP1A_ZeroShot_S1_summary.json").write_text(
            json.dumps({"Post": post_s, "RawNoPost": raw_s}, indent=2), encoding="utf-8"
        )

    if "fov_audit" in args.tasks:
        non_sq, total = 0, 0
        for s in resolve_canonical_clients(manifest):
            for sp in ("train", "val", "test"):
                for m in manifest["sites"][s]["cases"][sp]:
                    total += 1
                    hw = m.get("orig_shape_zyx", [0, 240, 240])[1:]
                    if len(hw) == 2 and hw[0] != hw[1]:
                        non_sq += 1
        fov_report = {"total_scans": total, "non_square_fov_scans": non_sq}
        (out_dir / "CP1E_fov_aspect_audit.json").write_text(json.dumps(fov_report, indent=2), encoding="utf-8")
        print(f"[CP1E] FOV audit: {non_sq}/{total} non-square FOV scans.")

    if "low_vram" in args.tasks:
        run_federated_2d_experiment(
            method_name="Fed_TIES",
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
            batch_size_override=4,
            grad_accum_override=3,
            run_tag=f"CP1C_FedTIES_bs4_accum3_seed{args.seed}",
        )

    if "scratch_36rds" in args.tasks:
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
            in_channels=8,
            freeze_bn=False,
            fedbn=True,
            rounds_override=36,
            run_tag=f"CP1D_Scratch8ch_FedBN_36rds_seed{args.seed}",
        )

    if "ties_kr_sweep" in args.tasks:
        for kr in (0.15, 0.25, 0.30, 0.50):
            tag = f"CP1F_FedTIES_kr{int(round(kr * 100)):03d}_seed{args.seed}"
            run_federated_2d_experiment(
                method_name="Fed_TIES",
                scenario_cfg=s1_cfg,
                cfg=cfg,
                manifest=manifest,
                store=store,
                out_dir=out_dir,
                device=device,
                seed=args.seed,
                pretrained_ckpt=ckpt_path,
                ablation_overrides={"top_k": kr},
                run_tag=tag,
            )

    if "monai_fairft" in args.tasks:
        monai_ft = finetune_monai_brats_fairft(
            cfg=cfg, manifest=manifest, store=store, site_masks=s0_cfg["masks"],
            out_dir=out_dir, device=device, seed=args.seed,
        )
        z_factors = [int(z) for z in cfg["benchmark_3d"]["thick_slice_factors"]]
        s_full = evaluate_thick_slice_benchmark(
            "MONAI_FairFT_Full4", "3d_monai", monai_ft, manifest, store, full4_masks, z_factors, device, out_dir
        )
        s_s0 = evaluate_thick_slice_benchmark(
            "MONAI_FairFT_S0Missing", "3d_monai", monai_ft, manifest, store, s0_cfg["masks"], z_factors, device, out_dir
        )
        (out_dir / "CP1B_MONAI_3D_FairFT_summary.json").write_text(
            json.dumps({"Full4": s_full, "S0_Missing": s_s0}, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
