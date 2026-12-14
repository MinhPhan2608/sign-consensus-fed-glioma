#!/usr/bin/env python3
"""
Regenerate all benchmark figures (Fig. 0 through Fig. 6) from the unified
Pres-Mean verified outputs in `results/`.

Run:
    python3 scripts/17_generate_figures.py --out-dir results/figures
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG_DIR = RES / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))
from fed_mscr.analysis.stats import load_patient_level_metrics

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def find_f(name: str) -> Path:
    for p in RES.rglob(name):
        if "unified_final_tables" not in str(p):
            return p
    raise FileNotFoundError(name)


def build_fig0_overview() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 5.45))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 5.45)
    ax.axis("off")

    def panel(x, y, w, h, title, edge, fill):
        r = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            linewidth=1.4, edgecolor=edge, facecolor=fill, linestyle="--",
        )
        ax.add_patch(r)
        ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top",
                fontsize=10.4, fontweight="bold", color=edge)

    def box(x, y, w, h, title, body, edge, fill, tcolor):
        r = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
            linewidth=1.5, edgecolor=edge, facecolor=fill,
        )
        ax.add_patch(r)
        ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top",
                fontsize=9.3, fontweight="bold", color=tcolor)
        ax.text(x + w / 2, y + h / 2 - 0.12, body, ha="center", va="center",
                fontsize=8.1, color="#1f2937", linespacing=1.32)

    # Panel (a)
    panel(0.15, 0.2, 3.45, 5.05, "(a) Stage 0A: Pretrained 2D Backbone", "#2b5c8f", "#f4f8fc")
    box(0.35, 3.30, 3.05, 1.32, "Multi-Cohort Pool (9 Cohorts)",
        "SSL: 3,819 pts (50% Masked Recon)\nSupervised: 2,861 pts (40% Full /\n35% Drop-1 / 25% Drop-2)",
        "#2b5c8f", "#e6f0fa", "#1d4269")
    box(0.35, 1.78, 3.05, 1.25, "8-Ch Input Tensor [240x240]",
        "Ch 0-3: [FLAIR, T1, T1ce, T2] $\\odot$ m\nCh 4-7: Binary Mask $[m_0..m_3]$\nFull-FOV $p_{95}$ Norm (0/590 non-sq.)",
        "#2b5c8f", "#ffffff", "#1d4269")
    box(0.35, 0.35, 3.05, 1.18, "DenseUNet2D (44.15M Params)",
        "Stem Conv(8$\\to$48) + 4 Dense Enc/Dec\nBottleneck 768 | Frozen BN in FL\nTrain 2.55 GB (bs=4) | Infer 0.65 GB",
        "#2b5c8f", "#d7e8f7", "#1d4269")

    # Panel (b)
    panel(3.95, 0.2, 4.15, 5.05, "(b) Simulated Staggered FL (S1: 1-3-5)", "#9c6318", "#fdf9f2")
    box(4.15, 3.33, 3.75, 1.26, "Hospital 1: UCSF-PDGM (Joins R1)",
        "Pre-op LGG/HGG | 139 tr / 30 val / 30 te\nSimulated Mask: [1, 1, 1, 1] (Full 4-Mod)",
        "#b5741e", "#fef3dc", "#7a4a0d")
    box(4.15, 1.84, 3.75, 1.26, "Hospital 2: MU-Glioma-Post (Joins R3)",
        "Post-op Cavity | 71 tr / 17 val / 15 te\nSimulated Mask: [0, 1, 1, 0] (T1 + T1ce)",
        "#b5741e", "#fef3dc", "#7a4a0d")
    box(4.15, 0.35, 3.75, 1.26, "Hospital 3: RHUH-GBM (Joins R5)",
        "Longitudinal (3 tp) | 24 tr / 8 val / 8 te\nSimulated Mask: [1, 0, 1, 0] (FLAIR + T1ce)",
        "#b5741e", "#fef3dc", "#7a4a0d")

    # Panel (c)
    panel(8.45, 0.2, 4.60, 5.05, "(c) Sign-Consensus Server Merging (CPU)", "#1f6e43", "#f3faf5")
    box(8.65, 3.30, 4.20, 1.32, "1) Task-Vector Trim & Sign Consensus (Fed-TIES)",
        "$\\Delta_k = \\theta_k - \\theta^{(t-1)}$ | Top $k_r=25\\%$ mag.\nElect weighted majority sign $s_\\ell$\nDisjoint mean over sign-agreeing active sites",
        "#1f6e43", "#e6f5ec", "#144d2e")
    box(8.65, 1.78, 4.20, 1.25, "2) Optional 8-Ch Stem Gating (Fed-MSCR)",
        "On stem.weight [48,8,3,3] & mod $m \\in \\{0..3\\}$:\nRestrict sign-consensus to sites with $m_{k,m}=1$\nRedundant with global trimming in 3-seed S1 & S3",
        "#1f6e43", "#e6f5ec", "#144d2e")
    box(8.65, 0.35, 4.20, 1.18, "Updated Global Model $\\theta^{(t)}$",
        "Broadcast to active sites (12 Rds, 10.60 GB FP32 S1)\nS1 3-seed: Fed-TIES 0.8246 (98.3% of S1 Oracle)\nS3 3-seed: TIES 0.7817 $\\approx$ MSCR 0.7810 ($p\\leq 0.002$ vs Avg)",
        "#1f6e43", "#cdebd9", "#144d2e")

    # Arrows
    arrow_kw = dict(arrowstyle="-|>", lw=1.6, color="#374151", mutation_scale=13)
    ax.annotate("", xy=(1.88, 3.00), xytext=(1.88, 3.25), arrowprops=arrow_kw)
    ax.annotate("", xy=(1.88, 1.53), xytext=(1.88, 1.75), arrowprops=arrow_kw)
    ax.annotate("", xy=(4.15, 3.85), xytext=(3.40, 0.95),
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#2b5c8f", mutation_scale=13))
    ax.text(3.76, 2.48, "Init\n$\\theta^{(0)}$", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#1d4269",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#2b5c8f", lw=0.8))

    for y0 in (3.90, 2.45, 0.98):
        ax.annotate("", xy=(8.65, 3.90 if y0 > 3 else 2.40), xytext=(7.90, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#9c6318", mutation_scale=12))
    ax.text(8.27, 3.05, "$\\Delta_k$", ha="center", va="center",
            fontsize=8.4, fontweight="bold", color="#7a4a0d",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#b5741e", lw=0.8))

    ax.annotate("", xy=(10.75, 3.00), xytext=(10.75, 3.25), arrowprops=arrow_kw)
    ax.annotate("", xy=(10.75, 1.53), xytext=(10.75, 1.75), arrowprops=arrow_kw)
    ax.annotate("", xy=(7.90, 0.72), xytext=(8.65, 0.72),
                arrowprops=dict(arrowstyle="-|>", lw=1.6, ls="--", color="#1f6e43", mutation_scale=13))

    plt.tight_layout(pad=0.2)
    fig.savefig(FIG_DIR / "fig0_framework_overview.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig0_framework_overview.png", bbox_inches="tight")
    plt.close(fig)
    print("[+] Saved fig0_framework_overview.pdf/.png")


def build_fig1_convergence() -> None:
    specs = [
        ("Fed-TIES ($k_r=0.25$)", "CP2_FedTIES_kr025_seed42_history.csv", "#1f77b4", "-o", 2.2),
        ("Fed-MSCR ($k_r=0.25$)", "CP2_FedMSCR_Fixed_kr025_seed42_history.csv", "#d62728", "-s", 2.0),
        ("FedMEMA-Style", "CP3_FedMEMA_Style_seed42_history.csv", "#9467bd", "-^", 1.7),
        ("FedAvg + ModDrop", "CP2_FedAvg_ModDrop_seed42_history.csv", "#2ca02c", "--d", 1.6),
        ("Fed-OPCM", "CP2_FedOPCM_Clean_seed42_history.csv", "#ff7f0e", ":v", 1.6),
        ("FedWeightedAvg", "CP2_FedWeightedAvg_seed42_history.csv", "#555555", "-.", 1.6),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for lbl, fn, col, fmt, lw in specs:
        p = find_f(fn)
        rounds, vals = [], []
        with open(p, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                rounds.append(int(r["round"]))
                vals.append(float(r["Pooled_Pt_Present_Mean_Dice"]))
        ax.plot(rounds, vals, fmt, label=lbl, color=col, linewidth=lw, markersize=4.5, alpha=0.92)

    ax.axvline(3, color="#b45309", linestyle="--", linewidth=1.1, alpha=0.75)
    ax.text(3.12, 0.8408, "MU joins (R3)", fontsize=7.8, color="#92400e", va="top")
    ax.axvline(5, color="#b45309", linestyle="--", linewidth=1.1, alpha=0.75)
    ax.text(5.12, 0.8408, "RHUH joins (R5)", fontsize=7.8, color="#92400e", va="top")

    ax.set_xlabel("Federated Communication Round")
    ax.set_ylabel("Validation Present-Only Mean Dice ($N=55$)")
    ax.set_title("Scenario S1 Validation Trajectories Under Staggered Onboarding (Seed 42)")
    ax.set_xticks(range(1, 13))
    ax.set_ylim(0.798, 0.8425)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, ncol=2)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_s1_convergence_curves.png", bbox_inches="tight")
    plt.close(fig)
    print("[+] Saved fig1_s1_convergence_curves.png")


def build_fig2_local_3x3() -> None:
    sites = ["ucsf_pdgm", "mu_glioma_post", "rhuh_gbm"]
    labels = ["UCSF\n(4-Mod)", "MU\n(T1+T1ce)", "RHUH\n(FL+T1ce)"]

    # Panel (a): Unified Pretrained Local 2D (Pres-Mean)
    mat_pre = np.zeros((3, 3))
    for i, tr in enumerate(sites):
        d = json.loads(find_f(f"UnifiedT2_Local2D_{tr}_test_summary.json").read_text())
        for j, te in enumerate(sites):
            mat_pre[i, j] = d[f"{te}_Pres_Dice"]

    # Panel (b): From-Scratch 8-ch Local 2D (Pres-Mean computed from per-case CSVs)
    mat_scr = np.zeros((3, 3))
    for i, tr in enumerate(sites):
        pt = load_patient_level_metrics(find_f(f"Local_scratch8ch_{tr}_test_per_case.csv"))
        for j, te in enumerate(sites):
            vals = [v["Present_Mean_Dice"] for (s, _), v in pt.items() if s == te]
            mat_scr[i, j] = float(np.nanmean(vals))

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=True)
    for ax, mat, title in zip(
        axes,
        [mat_pre, mat_scr],
        ["(a) Pretrained 2D Local-Only", "(b) From-Scratch 8-ch Local-Only"],
    ):
        im = ax.imshow(mat, vmin=0.0, vmax=0.95, cmap="YlGnBu")
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(["UCSF", "MU", "RHUH"])
        ax.set_xlabel("Test Hospital (S1 Mask)")
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        for i in range(3):
            for j in range(3):
                val = mat[i, j]
                color = "white" if val > 0.55 else "#111827"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                        color=color, fontsize=9.2, fontweight="bold" if i == j else "normal")
    axes[0].set_ylabel("Training Hospital")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.86, pad=0.03)
    cbar.set_label("Present-Only Mean Dice", fontsize=8.8)
    fig.savefig(FIG_DIR / "fig2_local_3x3_heatmap.png", bbox_inches="tight")
    plt.close(fig)
    print("[+] Saved fig2_local_3x3_heatmap.png (Pretrained & Scratch Pres-Mean)")
    print("    Scratch 3x3 Pres-Mean:\n", np.round(mat_scr, 4))


def build_fig3_boxplot() -> None:
    order = [
        ("Oracle Full4", "UnifiedT2_Oracle_Full4Mod_test_per_case.csv", "#0f766e"),
        ("Oracle S1", "UnifiedT2_Oracle_S1Mask_test_per_case.csv", "#0f766e"),
        ("Oracle F4->S1", "UnifiedT2_Oracle_Full4Mod_on_S1Mask_test_per_case.csv", "#14b8a6"),
        ("Scratch 36rd", "CP1D_Scratch8ch_FedBN_36rds_seed42_test_per_case.csv", "#9ca3af"),
        ("Zero-Shot S1", "CP1A_ZeroShot_S1_post_per_case.csv", "#f59e0b"),
        ("Local UCSF", "UnifiedT2_Local2D_ucsf_pdgm_test_per_case.csv", "#f59e0b"),
        ("Local MU", "UnifiedT2_Local2D_mu_glioma_post_test_per_case.csv", "#f59e0b"),
        ("Local RHUH", "UnifiedT2_Local2D_rhuh_gbm_test_per_case.csv", "#f59e0b"),
        ("FedWeightedAvg", "CP2_FedWeightedAvg_seed42_test_per_case.csv", "#3b82f6"),
        ("Fed-DARE", "UnifiedT2_FedDARE_seed42_test_per_case.csv", "#3b82f6"),
        ("Fed-OPCM", "CP2_FedOPCM_Clean_seed42_test_per_case.csv", "#3b82f6"),
        ("Fed-MSCR", "CP2_FedMSCR_Fixed_kr025_seed42_test_per_case.csv", "#dc2626"),
        ("FedMEMA-Style", "CP3_FedMEMA_Style_seed42_test_per_case.csv", "#3b82f6"),
        ("Fed-TaskArith", "UnifiedT2_FedTaskArith_seed42_test_per_case.csv", "#3b82f6"),
        ("FedProx", "UnifiedT2_FedProx_seed42_test_per_case.csv", "#3b82f6"),
        ("FedAvg+ModDrop", "CP2_FedAvg_ModDrop_seed42_test_per_case.csv", "#3b82f6"),
        ("Fed-TIES", "CP2_FedTIES_kr025_seed42_test_per_case.csv", "#1d4ed8"),
        ("Fed-ModConsist", "CP3_UnifiedT2_FedModConsist_seed42_test_per_case.csv", "#3b82f6"),
    ]
    data, labels, colors = [], [], []
    for lbl, fn, col in order:
        pt = load_patient_level_metrics(find_f(fn))
        vals = [v["Present_Mean_Dice"] for v in pt.values()]
        data.append(vals)
        labels.append(lbl)
        colors.append(col)

    fig, ax = plt.subplots(figsize=(12.2, 4.3))
    bp = ax.boxplot(
        data, patch_artist=True, showmeans=True, widths=0.58,
        meanprops=dict(marker="^", markerfacecolor="#dc2626", markeredgecolor="#7f1d1d", markersize=5.5),
        medianprops=dict(color="#111827", linewidth=1.3),
        flierprops=dict(marker="o", markersize=2.8, alpha=0.45, markerfacecolor="#6b7280", markeredgecolor="none"),
    )
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.1)

    for sep in (3.5, 4.5, 8.5):
        ax.axvline(sep, color="#9ca3af", linestyle="--", linewidth=0.9)

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.3)
    ax.set_ylabel("Patient-Level Present-Only Mean Dice ($N=53$)")
    ax.set_title("Scenario S1 Held-Out Test Distribution Across 18 Unified Models (Seed 42)")
    ax.set_ylim(0.15, 1.02)
    ax.grid(axis="y", linestyle=":", alpha=0.55)

    ax.text(2.0, 0.19, "Centralized\nOracles", ha="center", fontsize=8.0, color="#0f766e", fontweight="bold")
    ax.text(4.0, 0.19, "Scratch\n(36 rd)", ha="center", fontsize=8.0, color="#4b5563", fontweight="bold")
    ax.text(6.5, 0.19, "Zero-Shot &\nLocal-Only", ha="center", fontsize=8.0, color="#b45309", fontweight="bold")
    ax.text(13.5, 0.19, "Pretrained 2D Federated Adaptation Methods (12 Rounds)", ha="center", fontsize=8.4, color="#1d4ed8", fontweight="bold")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_s1_per_patient_boxplot.png", bbox_inches="tight")
    plt.close(fig)
    print("[+] Saved fig3_s1_per_patient_boxplot.png")


def build_fig4_scenarios() -> None:
    scenarios = ["S0\n(All-Join, s42)", "S1\n(Stag., 3-seed)", "S2\n(Rev., s42)", "S3\n(Single-Mod, 3-seed)"]
    # Exact verified unified Pres-Mean values (S0 & S2: Seed 42; S1 & S3: 3-seed means +/- SD)
    vals = {
        "FedWeightedAvg": [0.8206, 0.8171, 0.8217, 0.7675],
        "Fed-OPCM":       [0.8177, 0.8180, 0.8199, 0.7594],
        "Fed-TIES":       [0.8233, 0.8246, 0.8241, 0.7817],
        "Fed-MSCR":       [0.8246, 0.8206, 0.8217, 0.7810],
    }
    errs = {
        "FedWeightedAvg": [0.0, 0.0047, 0.0, 0.0021],
        "Fed-OPCM":       [0.0, 0.0024, 0.0, 0.0035],
        "Fed-TIES":       [0.0, 0.0048, 0.0, 0.0043],
        "Fed-MSCR":       [0.0, 0.0022, 0.0, 0.0021],
    }
    colors = {
        "FedWeightedAvg": "#6b7280",
        "Fed-OPCM": "#f59e0b",
        "Fed-TIES": "#1d4ed8",
        "Fed-MSCR": "#dc2626",
    }

    x = np.arange(len(scenarios))
    w = 0.19
    fig, ax = plt.subplots(figsize=(6.8, 3.85))
    for idx, (m, ys) in enumerate(vals.items()):
        offset = (idx - 1.5) * w
        es = errs[m]
        bars = ax.bar(
            x + offset, ys, yerr=[e if e > 0 else np.nan for e in es],
            capsize=2.5, error_kw=dict(lw=0.9, ecolor="#111827"),
            width=w, label=m, color=colors[m], alpha=0.9, edgecolor="#1f2937", linewidth=0.5,
        )
        for b, y, e in zip(bars, ys, es):
            ax.text(b.get_x() + b.get_width() / 2, y + e + 0.0022, f"{y:.3f}",
                    ha="center", va="bottom", fontsize=6.7, rotation=90)

    ax.annotate("TIES > Avg, OPCM\n($p_{\\mathrm{glob}}=0.016$)", xy=(2 + 0.5 * w, 0.840),
                ha="center", fontsize=6.9, color="#1d4ed8", fontweight="bold")
    ax.annotate("TIES & MSCR > Avg, OPCM\n($p_{\\mathrm{holm-10}} \\leq 0.002$; TIES$\\approx$MSCR)", xy=(3, 0.805),
                ha="center", fontsize=6.8, color="#1d4ed8", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios)
    ax.set_ylabel("Test Present-Only Mean Dice ($N=53$)")
    ax.set_title("Cross-Scenario Robustness Across Four Simulated Regimes (Unified Protocol)", pad=24)
    ax.set_ylim(0.740, 0.858)
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=True, framealpha=0.95, fontsize=8.0)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_scenarios_s0_s1_s2_s3_grouped.png", bbox_inches="tight")
    plt.close(fig)
    print("[+] Saved fig4_scenarios_s0_s1_s2_s3_grouped.png")


def build_fig5_2d_vs_3d() -> None:
    zs = [1, 3, 5]
    # Exact verified unified NB15 Part 1 (best_pres, sigma_z=0.45*zf) + NB09 CP1B MONAI_3D_FairFT
    full4 = {
        "2D S0 Fed-MSCR (44.15M)":      [0.8477, 0.8255, 0.7978],
        "2D S0 Fed-TIES (44.15M)":      [0.8470, 0.8244, 0.7960],
        "2D Zero-Shot (44.15M)":        [0.8368, 0.8164, 0.7905],
        "3D MONAI Zero-Shot (4.70M)":   [0.8123, 0.7650, 0.6935],
        "3D MONAI FairFT (ModDrop)":    [0.7908, 0.7093, 0.6045],
        "3D MONAI S0 FT (4.70M)":       [0.7986, 0.6851, 0.5735],
    }
    s0miss = {
        "2D S0 Fed-MSCR (44.15M)":      [0.8246, 0.8043, 0.7764],
        "2D S0 Fed-TIES (44.15M)":      [0.8233, 0.8032, 0.7779],
        "2D Zero-Shot (44.15M)":        [0.8093, 0.7918, 0.7684],
        "3D MONAI Zero-Shot (4.70M)":   [0.5977, 0.5748, 0.5230],
        "3D MONAI FairFT (ModDrop)":    [0.7037, 0.6443, 0.5436],
        "3D MONAI S0 FT (4.70M)":       [0.7087, 0.6297, 0.5188],
    }
    styles = {
        "2D S0 Fed-MSCR (44.15M)":    ("#dc2626", "-s", 2.1),
        "2D S0 Fed-TIES (44.15M)":    ("#1d4ed8", "-o", 2.3),
        "2D Zero-Shot (44.15M)":      ("#059669", "--^", 1.7),
        "3D MONAI Zero-Shot (4.70M)": ("#6b7280", ":d", 1.8),
        "3D MONAI FairFT (ModDrop)":  ("#d97706", "-.P", 2.0),
        "3D MONAI S0 FT (4.70M)":     ("#7c3aed", "--v", 1.7),
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1), sharey=True)
    for ax, dat, title in zip(
        axes,
        [full4, s0miss],
        ["(a) Full 4-Modality Simulated Thick-Slice Stress Test", "(b) S0 Missing-Modality Simulated Thick-Slice Stress Test"],
    ):
        for lbl, ys in dat.items():
            col, fmt, lw = styles[lbl]
            ax.plot(zs, ys, fmt, label=lbl, color=col, linewidth=lw, markersize=5.5)
        ax.set_xticks(zs)
        ax.set_xticklabels(["1 mm\n(Isotropic)", "3 mm\n(Clinical)", "5 mm\n(Thick-Slice)"])
        ax.set_xlabel("Through-Plane Slice Thickness")
        ax.set_title(title, fontsize=10.0, fontweight="bold")
        ax.set_ylim(0.48, 0.88)
        ax.grid(True, linestyle=":", alpha=0.55)

    axes[0].set_ylabel("Patient-Level Present-Only Mean Dice ($N=53$)")
    axes[1].annotate("+23.43 pp vs FairFT\nat 5 mm", xy=(5, 0.7779), xytext=(3.30, 0.722),
                     arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.2),
                     fontsize=8.0, fontweight="bold", color="#1d4ed8")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05), frameon=True)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(FIG_DIR / "fig5_2d_vs_3d_pretrained_fair_thickslice.png", bbox_inches="tight")
    plt.close(fig)
    print("[+] Saved fig5_2d_vs_3d_pretrained_fair_thickslice.png")


def build_fig6_hardware() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))

    # Panel (a): Peak VRAM (Inference + Training)
    ax = axes[0]
    models = [
        "2D Infer\n(bs=1)",
        "2D Infer\n(bs=8)",
        "3D SegRes\nInfer",
        "3D MONAI\nInfer",
        "3D Swin\nInfer",
        "2D Train\n(bs=4,a=3)",
        "3D SegRes\nTrain",
        "2D Train\n(bs=12)",
    ]
    vrams = [0.65, 1.53, 1.34, 2.80, 3.24, 2.55, 4.64, 5.95]
    cols = ["#1d4ed8", "#3b82f6", "#9ca3af", "#d97706", "#7c3aed", "#059669", "#6b7280", "#dc2626"]
    bars = ax.bar(range(len(models)), vrams, color=cols, alpha=0.88, edgecolor="#1f2937", linewidth=0.5)
    for b, v in zip(bars, vrams):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6)
    ax.axhline(4.0, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.75)
    ax.text(0.1, 4.12, "4 GB GPU budget", fontsize=7.5, color="#b91c1c")
    ax.axvline(4.5, color="#6b7280", linestyle=":", linewidth=1.0)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=28, ha="right", fontsize=7.5)
    ax.set_ylabel("Peak GPU VRAM (GB)")
    ax.set_title("(a) Inference & Training VRAM Footprint (T4)", fontsize=9.8, fontweight="bold")
    ax.set_ylim(0, 6.8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel (b): Inference Latency vs Slice Thickness (1 / 3 / 5 mm)
    ax2 = axes[1]
    zs = [1, 3, 5]
    lat = {
        "2D DenseUNet (bs=8, 1.53 GB)":   ([2.633, 0.900, 0.531], "#1d4ed8", "-o"),
        "2D DenseUNet (bs=1, 0.65 GB)":   ([3.037, 0.995, 0.592], "#3b82f6", "--s"),
        "3D SegResNet 8-ch (1.34 GB)":    ([1.276, 1.276, 1.276], "#6b7280", ":^"),
        "3D MONAI SegResNet (2.80 GB)":   ([2.534, 2.534, 2.534], "#d97706", "-.d"),
        "3D SwinUNETR 8-ch (3.24 GB)":    ([4.413, 4.413, 4.413], "#7c3aed", "--v"),
    }
    for lbl, (ys, col, fmt) in lat.items():
        ax2.plot(zs, ys, fmt, label=lbl, color=col, linewidth=1.9, markersize=5.2)
    ax2.set_xticks(zs)
    ax2.set_xticklabels(["1 mm", "3 mm", "5 mm"])
    ax2.set_xlabel("Simulated Through-Plane Spacing")
    ax2.set_ylabel("Pure-GPU Inference Latency (s / patient)")
    ax2.set_title("(b) Latency Scaling vs. Slice Thickness", fontsize=9.8, fontweight="bold")
    ax2.set_ylim(0, 6.2)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.95)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig6_hardware_pareto_vram_latency.png", bbox_inches="tight")
    plt.close(fig)
    print("[+] Saved fig6_hardware_pareto_vram_latency.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate benchmark figures from unified results/.")
    parser.add_argument("--out-dir", type=Path, default=RES / "figures", help="Output directory for figures")
    args = parser.parse_args()
    FIG_DIR = args.out_dir
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    build_fig0_overview()
    build_fig1_convergence()
    build_fig2_local_3x3()
    build_fig3_boxplot()
    build_fig4_scenarios()
    build_fig5_2d_vs_3d()
    build_fig6_hardware()
    print(f"[DONE] All unified figures saved to {FIG_DIR}.")
