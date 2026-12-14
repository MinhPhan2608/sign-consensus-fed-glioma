"""300-DPI Matplotlib figure generators for federated brain tumor segmentation benchmarks."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fed_mscr.analysis.stats import load_patient_level_metrics

DISPLAY_NAMES = {
    "Oracle_Centralized_S1Mask": "Oracle Centralized (S1)",
    "Oracle_Centralized_Full4Mod_on_S1": "Oracle Full4 -> S1",
    "Fed_MSCR": "Fed-MSCR (Ours)",
    "Fed_TIES": "Fed-TIES",
    "Fed_ModConsist": "Fed-ModConsist",
    "FedWeightedAvg": "FedWeightedAvg",
    "Fed_TaskArithmetic": "Fed-TaskArithmetic",
    "Fed_OPCM_Tuned": "Fed-OPCM",
    "Fed_MHCM_Proposed": "Fed-MHCM",
    "Fed_DARE": "Fed-DARE",
    "FedProx": "FedProx",
    "Local_foundation_rhuh_gbm": "Local 2D (RHUH)",
    "Local_foundation_ucsf_pdgm": "Local 2D (UCSF)",
    "Local_foundation_mu_glioma_post": "Local 2D (MU)",
    "Foundation_ZeroShot_S1": "Pretrained Zero-Shot",
    "Scratch_8ch_FedBN_FedWeightedAvg": "Scratch 8-ch FedBN",
    "Scratch_8ch_FreezeBN_FedWeightedAvg": "Scratch 8-ch FrzBN",
    "Scratch_4ch_UnfreezeBN_FedWeightedAvg": "Scratch 4-ch UnfrzBN",
    "Scratch_4ch_FreezeBN_FedWeightedAvg": "Scratch 4-ch FrzBN",
}


def plot_s1_convergence(results_root: Path, out_png: Path) -> None:
    """Fig. 3: S1 validation convergence curves across 12 rounds for Top-5 FL methods."""
    s2b_dir = results_root / "results_stage2b_s1_foundation_9methods"
    methods = [
        ("Fed_MSCR", "Fed-MSCR (Ours)", "#1f77b4", "-"),
        ("Fed_TIES", "Fed-TIES", "#ff7f0e", "-"),
        ("Fed_ModConsist", "Fed-ModConsist", "#2ca02c", "-"),
        ("FedWeightedAvg", "FedWeightedAvg", "#d62728", "-"),
        ("Fed_OPCM_Tuned", "Fed-OPCM", "#9467bd", "-"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=300)
    for key, label, col, ls in methods:
        fp = s2b_dir / f"S1_{key}_history.csv"
        if not fp.exists():
            fp = s2b_dir / f"{key}_history.csv"
        if not fp.exists():
            continue
        with open(fp, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        xs = [int(float(r.get("round", i + 1))) for i, r in enumerate(rows)]
        ys = [float(r["Pooled_Pt_Mean_Dice"]) for r in rows]
        ax.plot(xs, ys, marker="o", linewidth=2.0, markersize=4.5, color=col, linestyle=ls, label=label)

    ax.axvline(3, color="#666666", linestyle="--", linewidth=1.1)
    ax.axvline(5, color="#666666", linestyle="--", linewidth=1.1)
    ax.text(3.1, 0.835, "R3: MU-Glioma-Post\nJoins", fontsize=8, color="#333333")
    ax.text(5.1, 0.835, "R5: RHUH-GBM\nJoins", fontsize=8, color="#333333")
    ax.set_xlabel("Federated Communication Round", fontsize=10)
    ax.set_ylabel("Validation Patient-Level Mean Dice", fontsize=10)
    ax.set_xticks(range(1, 13))
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_s1_patient_boxplot(results_root: Path, stats_dir: Path, out_png: Path) -> None:
    """Fig. 4: Per-patient held-out S1 Mean Dice boxplots (N=53) ordered by mean performance."""
    ci_csv = stats_dir / "s1_bootstrap_ci95.csv"
    if not ci_csv.exists():
        return
    with open(ci_csv, encoding="utf-8") as fh:
        order = [r["Method"] for r in csv.DictReader(fh)]

    s1_dir = results_root / "results_stage1_extval_local3x3"
    s2a_dir = results_root / "results_stage2a_s1_scratch"
    s2b_dir = results_root / "results_stage2b_s1_foundation_9methods"
    s5_dir = results_root / "results_stage5_ablation_multiseed_stats"
    file_map = {
        "Foundation_ZeroShot_S1": s1_dir / "ExtVal_Foundation_test_S1_ClinicalMask_per_case.csv",
        "Local_foundation_ucsf_pdgm": s1_dir / "Local_foundation_ucsf_pdgm_test_per_case.csv",
        "Local_foundation_mu_glioma_post": s1_dir / "Local_foundation_mu_glioma_post_test_per_case.csv",
        "Local_foundation_rhuh_gbm": s1_dir / "Local_foundation_rhuh_gbm_test_per_case.csv",
        "Scratch_4ch_FreezeBN_FedWeightedAvg": s2a_dir / "Scratch_4ch_FreezeBN_FedWeightedAvg_test_per_case.csv",
        "Scratch_4ch_UnfreezeBN_FedWeightedAvg": s2a_dir / "Scratch_4ch_UnfreezeBN_FedWeightedAvg_test_per_case.csv",
        "Scratch_8ch_FreezeBN_FedWeightedAvg": s2a_dir / "Scratch_8ch_FreezeBN_FedWeightedAvg_test_per_case.csv",
        "Scratch_8ch_FedBN_FedWeightedAvg": s2a_dir / "Scratch_8ch_FedBN_FedWeightedAvg_test_per_case.csv",
        "Oracle_Centralized_S1Mask": s5_dir / "Oracle_Centralized_S1Mask_test_per_case.csv",
        "Oracle_Centralized_Full4Mod_on_S1": s5_dir / "Oracle_Centralized_Full4Mod_on_S1_test_per_case.csv",
    }
    for m in order:
        if m not in file_map:
            cand = s2b_dir / f"S1_{m}_test_per_case.csv"
            file_map[m] = cand if cand.exists() else (s2b_dir / f"{m}_test_per_case.csv")

    data, labels, colors = [], [], []
    for m in order:
        fp = file_map.get(m)
        if fp is None or not fp.exists():
            continue
        tbl = load_patient_level_metrics(fp)
        data.append([v["Mean_Dice"] for v in tbl.values()])
        labels.append(DISPLAY_NAMES.get(m, m))
        if m.startswith("Oracle"):
            colors.append("#f39c12")
        elif m in ("Fed_MSCR", "Fed_TIES"):
            colors.append("#3498db")
        elif m.startswith("Scratch"):
            colors.append("#bdc3c7")
        elif m.startswith(("Local", "Foundation")):
            colors.append("#1abc9c")
        else:
            colors.append("#a9cce3")

    fig, ax = plt.subplots(figsize=(13.0, 5.2), dpi=300)
    bp = ax.boxplot(data, patch_artist=True, showmeans=True,
                    meanprops={"marker": "^", "markerfacecolor": "#c0392b", "markeredgecolor": "#c0392b", "markersize": 5},
                    medianprops={"color": "#111111", "linewidth": 1.4})
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.85)
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.5)
    ax.set_ylabel("Patient-Level Mean Dice (Held-Out Test, N=53)", fontsize=10)
    ax.set_ylim(0.0, 1.02)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_hardware_pareto(results_root: Path, out_png: Path) -> None:
    """Fig. 7: Elastic 2D VRAM vs Fixed 3D VRAM Floor and Pure-GPU Latency across 1/3/5 mm."""
    hw_csv = results_root / "results_stage4_2d_vs_3d_sota" / "benchmark_hardware_fair_gpu_only.csv"
    if not hw_csv.exists():
        return
    with open(hw_csv, encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("Phase", "Inference_PureGPU") == "Inference_PureGPU"]

    pretty_map = {
        "2D_DenseUNet_bs1": "2D DenseUNet (bs=1)",
        "2D_DenseUNet_bs8": "2D DenseUNet (bs=8)",
        "2D_DenseUNet_bs32": "2D DenseUNet (bs=32)",
        "3D_SegResNet_8ch": "3D SegResNet (8-ch)",
        "3D_SegResNet_MONAI_4ch": "3D MONAI SegResNet (4-ch)",
        "3D_SwinUNETR_8ch": "3D SwinUNETR (8-ch)",
    }

    by_model: dict[str, dict[int, tuple[float, float]]] = {}
    for r in rows:
        m = r["Model"]
        th_raw = str(r["Slice_Thickness_mm"]).strip()
        vram_val = float(r["Peak_VRAM_GB"])
        lat_val = float(r["Mean_Sec_Per_Pt"])
        if "1/3/5" in th_raw:
            for th in (1, 3, 5):
                by_model.setdefault(m, {})[th] = (vram_val, lat_val)
        else:
            th = int(float(th_raw))
            by_model.setdefault(m, {})[th] = (vram_val, lat_val)

    order_a = [
        "2D_DenseUNet_bs1", "2D_DenseUNet_bs8", "2D_DenseUNet_bs32",
        "3D_SegResNet_8ch", "3D_SegResNet_MONAI_4ch", "3D_SwinUNETR_8ch",
    ]
    order_a = [m for m in order_a if m in by_model] + [m for m in by_model if m not in order_a]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3), dpi=300)
    names_a = [pretty_map.get(m, m.replace("_", " ")) for m in order_a]
    vrams_a = [by_model[m][1][0] for m in order_a]
    cols_a = ["#d95f02" if "3D" in m else "#2b83ba" for m in order_a]
    y_pos = np.arange(len(names_a))
    ax1.barh(y_pos, vrams_a, color=cols_a, height=0.62)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names_a, fontsize=9)
    ax1.set_xlabel("Peak Inference VRAM (GB)", fontsize=10)
    ax1.set_title("(a) Elastic 2D VRAM vs. Fixed 3D VRAM Floor", fontsize=10, fontweight="bold")
    ax1.set_xlim(0, max(vrams_a) * 1.24)
    for y, v in zip(y_pos, vrams_a):
        ax1.text(v + 0.08, y, f"{v:.2f} GB", va="center", fontsize=8.5, fontweight="bold")
    ax1.grid(axis="x", linestyle=":", alpha=0.5)

    xs = [1, 3, 5]
    for m in order_a:
        if "bs32" in m:
            continue
        ys = [by_model[m][th][1] for th in xs if th in by_model[m]]
        if len(ys) != 3:
            continue
        is_3d = "3D" in m
        ax2.plot(
            xs, ys, marker="s" if is_3d else "o", linestyle="--" if is_3d else "-", linewidth=2.0,
            label=f"{pretty_map.get(m, m)} ({by_model[m][1][0]:.2f} GB)",
        )
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["1 mm", "3 mm", "5 mm"])
    ax2.set_xlabel("Clinical Slice Thickness", fontsize=10)
    ax2.set_ylabel("Pure-GPU Latency (s / patient)", fontsize=10)
    ax2.set_title("(b) Slice-Linear 2D Scaling vs. Constant 3D Latency", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=7.8, loc="upper right")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def generate_stage5_figures(results_root: Path, stats_dir: Path, fig_dir: Path) -> list[Path]:
    """Regenerate core summary figures directly from CSV artifacts."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    produced = []
    for fn, path in [
        (lambda: plot_s1_convergence(results_root, fig_dir / "fig1_s1_convergence_curves.png"), fig_dir / "fig1_s1_convergence_curves.png"),
        (lambda: plot_s1_patient_boxplot(results_root, stats_dir, fig_dir / "fig3_s1_per_patient_boxplot.png"), fig_dir / "fig3_s1_per_patient_boxplot.png"),
        (lambda: plot_hardware_pareto(results_root, fig_dir / "fig6_hardware_pareto_vram_latency.png"), fig_dir / "fig6_hardware_pareto_vram_latency.png"),
    ]:
        fn()
        if path.exists():
            produced.append(path)
    return produced
