#!/usr/bin/env python3
"""
CLI entrypoint matching `notebooks/15-s0-table6-inference-and-s3-3seeds-{first,second}-run.ipynb`:
  - Part 1 (`--part thickslice`): Protocol-unified 2D S0 thick-slice evaluation (1 / 3 / 5 mm,
    sigma_z = 0.45 * z_f) on Full 4-Modality and S0 Missing-Modality regimes using Pres-Mean-selected
    S0 checkpoints (2D Zero-Shot, FedWeightedAvg, Fed-OPCM, Fed-TIES, Fed-MSCR).
  - Part 2 (`--part s3_3seeds`): Complete 5-method x 3-seed S3 single-modality benchmark
    (FedWeightedAvg, Fed-OPCM, StemGateOnly, Fed-TIES, Fed-MSCR across seeds {42, 123, 2026}).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fed_mscr.config import get_repo_root, load_config, load_manifest, resolve_canonical_clients

S3_5METHODS = [
    ("FedWeightedAvg", "FedWeightedAvg", {}),
    ("Fed_OPCM_Tuned", "FedOPCM", {"use_stem_gating": False}),
    ("StemGateOnly", "StemGateOnly", {"top_k": 1.0, "stem_gating": True, "use_sign_consensus": False}),
    ("Fed_TIES", "FedTIES", {"top_k": 0.25}),
    ("Fed_MSCR", "FedMSCR", {"top_k": 0.25, "stem_gating": True, "stem_sign_consensus": True}),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified S0 Thick-Slice Inference & 5-Method 3-Seed S3 Benchmark (NB15).")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--s0-ckpt-dir", type=Path, default=None, help="Directory holding UnifiedT3_S0_AllJoin__*_best.pt checkpoints")
    parser.add_argument("--part", choices=["all", "thickslice", "s3_3seeds"], default="all")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    args = parser.parse_args()

    import torch
    from fed_mscr.data.datasets import LowRAMVolumeStore
    from fed_mscr.fl.trainer_2d import run_federated_2d_experiment
    from fed_mscr.fl.trainer_3d import evaluate_thick_slice_benchmark
    from fed_mscr.models.denseunet2d import load_pretrained_2d_checkpoint

    repo_root = get_repo_root()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = load_manifest(repo_root / cfg["paths"]["manifest_path"])
    store = LowRAMVolumeStore(repo_root / cfg["paths"]["processed_dir"])
    ckpt_path = repo_root / cfg["paths"]["pretrained_ckpt"]
    s0_dir = args.s0_ckpt_dir or (repo_root / cfg["paths"]["results_dir"] / "results_unified_table3")
    out_dir = args.out_dir or (repo_root / cfg["paths"]["results_dir"] / "results_nb15_table6_and_s3_3seeds")
    out_dir.mkdir(parents=True, exist_ok=True)
    clients = resolve_canonical_clients(manifest)
    full4_masks = {s: [1.0, 1.0, 1.0, 1.0] for s in clients}
    s0_cfg = cfg["federated"]["scenarios"]["S0_AllJoin_R1"]
    s3_cfg = cfg["federated"]["scenarios"]["S3_Severe_SingleModality"]

    if args.part in ("all", "thickslice"):
        ts_dir = out_dir / "table6_unified_2d_thickslice"
        z_factors = [int(z) for z in cfg["benchmark_3d"]["thick_slice_factors"]]
        model_ckpts = [("2D_ZeroShot", ckpt_path)]
        for label, fname in [
            ("2D_S0_FedWeightedAvg_BestPres", "UnifiedT3_S0_AllJoin__FedWeightedAvg_best.pt"),
            ("2D_S0_FedOPCM_BestPres", "UnifiedT3_S0_AllJoin__FedOPCM_best.pt"),
            ("2D_S0_FedTIES_BestPres", "UnifiedT3_S0_AllJoin__FedTIES_kr025_best.pt"),
            ("2D_S0_FedMSCR_BestPres", "UnifiedT3_S0_AllJoin__FedMSCR_kr025_best.pt"),
        ]:
            cand = s0_dir / fname
            if cand.exists():
                model_ckpts.append((label, cand))

        all_rows = []
        for label, cpath in model_ckpts:
            model = load_pretrained_2d_checkpoint(cpath, device=device, in_channels=8)
            for reg_name, masks in (("Full4", full4_masks), ("S0_Missing", s0_cfg["masks"])):
                rows = evaluate_thick_slice_benchmark(
                    f"{label}_{reg_name}", "2d", model, manifest, store, masks, z_factors, device, ts_dir
                )
                for r in rows:
                    r["Model"] = label
                    r["Regime"] = reg_name
                    all_rows.append(r)

        if all_rows:
            out_csv = ts_dir / "table6_unified_2d_s0_thickslice_summary.csv"
            with open(out_csv, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
                w.writeheader()
                w.writerows(all_rows)
            print(f"[+] Wrote {out_csv}")

    if args.part in ("all", "s3_3seeds"):
        s3_dir = out_dir / "s3_3seeds"
        for seed in args.seeds:
            for method_name, m_tag, overrides in S3_5METHODS:
                run_federated_2d_experiment(
                    method_name=method_name,
                    scenario_cfg=s3_cfg,
                    cfg=cfg,
                    manifest=manifest,
                    store=store,
                    out_dir=s3_dir,
                    device=device,
                    seed=seed,
                    pretrained_ckpt=ckpt_path,
                    in_channels=8,
                    freeze_bn=True,
                    ablation_overrides=overrides,
                    run_tag=f"NB15_S3_{m_tag}_seed{seed}",
                )


if __name__ == "__main__":
    main()
