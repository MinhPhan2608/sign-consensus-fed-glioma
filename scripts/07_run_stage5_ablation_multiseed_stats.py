#!/usr/bin/env python3
"""
Stage 5: Multi-Seed Top-5 Stability (Seeds 123 & 2026), Fed-MSCR Component Ablation & top_k Sensitivity,
Centralized Pooled Oracles, Planned Family-Wise Wilcoxon + Holm-Bonferroni Statistics, and 300-DPI Figures.

Use `--stats-only` to reproduce all statistical CSVs and 300-DPI figures purely on CPU from `results/`!
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fed_mscr.analysis.plotting import generate_stage5_figures
from fed_mscr.analysis.stats import run_stage5_statistical_audit
from fed_mscr.config import get_repo_root, load_config, load_manifest, resolve_canonical_clients


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5: Multi-Seed, Ablation, Oracles, Statistics & Figures.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--results-root", type=Path, default=None, help="Directory holding results_stage1..5")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for Stage 5 artifacts")
    parser.add_argument("--stats-only", action="store_true", help="CPU-only: run Wilcoxon/Bootstrap stats and figures on existing CSVs")
    args = parser.parse_args()

    repo_root = get_repo_root()
    cfg = load_config(args.config)
    results_root = args.results_root or (repo_root / cfg["paths"]["results_dir"])
    out_dir = args.out_dir or (results_root / "results_stage5_ablation_multiseed_stats")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.stats_only:
        import torch
        from fed_mscr.data.datasets import LowRAMVolumeStore
        from fed_mscr.fl.trainer_2d import run_centralized_oracle, run_federated_2d_experiment

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        manifest = load_manifest(repo_root / cfg["paths"]["manifest_path"])
        store = LowRAMVolumeStore(repo_root / cfg["paths"]["processed_dir"])
        ckpt_path = repo_root / cfg["paths"]["pretrained_ckpt"]
        s1_cfg = cfg["federated"]["scenarios"]["S1_Staggered_1_3_5"]

        # Part A: Multi-Seed Top 5 (Seeds 123 & 2026; Seed 42 from Stage 2B)
        for seed in (123, 2026):
            for method in ("Fed_MSCR", "Fed_TIES", "Fed_ModConsist", "FedWeightedAvg", "Fed_OPCM_Tuned"):
                run_federated_2d_experiment(
                    method, s1_cfg, cfg, manifest, store, out_dir, device,
                    seed=seed, pretrained_ckpt=ckpt_path, run_tag=f"MS_{method}_seed{seed}",
                )

        # Part B: Component Ablation & top_k Sensitivity of Fed-MSCR (Seed 42)
        ablations = [
            ("Abl_MSCR_wo_StemGating", {"stem_gating": False, "use_sign_consensus": True, "top_k": 0.30}),
            ("Abl_MSCR_wo_SignConsensus", {"stem_gating": True, "use_sign_consensus": False, "top_k": 1.00}),
            ("Abl_MSCR_topK_0.15", {"stem_gating": True, "use_sign_consensus": True, "top_k": 0.15}),
            ("Abl_MSCR_topK_0.50", {"stem_gating": True, "use_sign_consensus": True, "top_k": 0.50}),
        ]
        for tag, overrides in ablations:
            run_federated_2d_experiment(
                "Fed_MSCR", s1_cfg, cfg, manifest, store, out_dir, device,
                seed=42, pretrained_ckpt=ckpt_path, ablation_overrides=overrides, run_tag=tag,
            )

        # Part C: Centralized Pooled Oracles (Seed 42)
        full_masks = {s: [1.0, 1.0, 1.0, 1.0] for s in resolve_canonical_clients(manifest)}
        run_centralized_oracle("Oracle_Centralized_S1Mask", s1_cfg["masks"], cfg, manifest, store, out_dir, device, ckpt_path, seed=42)
        run_centralized_oracle("Oracle_Centralized_Full4Mod", full_masks, cfg, manifest, store, out_dir, device, ckpt_path, seed=42)

    # Part D: Planned Family-Wise Wilcoxon + Holm-Bonferroni & 95% Bootstrap CI + Publication Figures
    summary = run_stage5_statistical_audit(results_root, out_dir)
    figs = generate_stage5_figures(results_root, out_dir, out_dir / "figures_300dpi")
    print(f"[Stage 5] Statistical audit complete: {summary}")
    print(f"[Stage 5] Generated {len(figs)} publication 300-DPI figures in {out_dir / 'figures_300dpi'}")


if __name__ == "__main__":
    main()
