# Sign-Consensus Federated Adaptation for Multi-Modal Brain Tumor Segmentation

Decentralized federated adaptation of an 8-channel modality-conditioned pretrained 2D `DenseUNet` (`44.15M` parameters) for multi-hospital glioma segmentation under simulated missing MRI protocols, staggered site onboarding, and through-plane thick-slice anisotropy (`1 / 3 / 5 mm`).

---

## Overview

- **Modality-Conditioned 2D Backbone (`DenseUNet2DFoundation`)**: Concatenates four canonical MRI channels (`[FLAIR, T1, T1ce, T2]`) with four binary spatial availability mask channels (`8` input channels total). Pretrained in two stages (Stage 1 masked reconstruction + Stage 2 supervised training with random modality dropout) over a deduplicated multi-cohort pool of `4,535` unique patients (`3,577` labeled + `958` unlabeled).
- **Overlap-Audited 3-Hospital External Benchmark (`342` patients / `590` scans)**:
  - Two-layer overlap screening (Layer 1 metadata union + Layer 2 orientation-invariant `8×8×8` 3D intensity fingerprinting) against BraTS 2021 (`1,252` volumes) and BraTS 2024-GLI (`1,809` volumes).
  - Strict patient-level `70 / 15 / 15` splits across three distinct clinical cohorts:
    - `UCSF-PDGM`: `199` preoperative patients (`199` scans; `139 / 30 / 30`)
    - `MU-Glioma-Post`: `103` postoperative patients (`271` scans; `71 / 17 / 15`)
    - `RHUH-GBM`: `40` longitudinal patients (`120` scans across pre-op, early post-op, and recurrence; `24 / 8 / 8`, with negative-background median correction)
- **Federated Aggregation & Ablation Suite**:
  - Evaluates uniform magnitude-trimmed sign-consensus merging (`Fed-TIES`), modality-aware stem-gated sign-consensus merging (`Fed-MSCR`), `StemGateOnly`, `FedWeightedAvg`, `FedAvg + ModDrop`, `FedProx`, `Fed-DARE`, `Fed-TaskArithmetic`, `Fed-ModConsist`, `FedMEMA-Style`, and SVD-based `Fed-OPCM` under a unified validation selection protocol on patient-level Present-Only Mean Dice (`Pres-Mean`).
- **2D vs. 3D Thick-Slice & Hardware Profiling**:
  - Compares the 8-channel 2D backbone against from-scratch 8-channel 3D `SegResNet` / `SwinUNETR` and the official 4-channel pretrained MONAI BraTS 3D `SegResNet` (zero-shot, S0 fine-tuned, and modality-dropout `FairFT`) across simulated `1 / 3 / 5 mm` axial slices (`sigma_z = 0.45 * z_factor`), alongside Tesla T4 VRAM, latency, CPU server aggregation, and communication payload profiling.

---

## Repository Structure

```text
.
├── configs/
│   └── experiment_config.yaml         # Single source of truth for paths, masks (S0–S3), seeds & hyperparameters
├── data/
│   ├── README.md                      # Dataset acquisition instructions & directory layout
│   ├── metadata/                      # Clinical metadata for Layer 1 overlap audit (UCSF CSV & BraTS21 TCIA XLSX)
│   ├── raw/                           # (Git-ignored) Temporary raw downloads
│   ├── fingerprint_banks/             # (Git-ignored) Cached BraTS21 & BraTS24-GLI 3D fingerprint JSONs
│   └── processed/                     # (Git-ignored) Full-FOV .npz volumes & split_manifest.json
├── checkpoints/
│   └── README.md                      # Pretrained stage2_ft_best.pt placement & specification
├── src/fed_mscr/                      # Reusable Python package
│   ├── config.py                      # Config loader, deterministic seeding, canonical site ordering
│   ├── losses_metrics.py              # Dice+CE losses, 3D LCC postprocessing, Pres-Mean & EDT HD95/ASSD
│   ├── data/
│   │   ├── acquisition.py             # Stage 0A cohort registry & Stage 0B streaming download/audit/ingestion
│   │   ├── audit.py                   # Layer 1 metadata union & Layer 2 orientation-invariant 3D fingerprinting
│   │   ├── preprocessing.py           # Full-FOV 240x240 p95 normalization, RHUH bg-fix & manifest builder
│   │   └── datasets.py                # Low-RAM LRU 2D/3D PyTorch datasets & GPU augmentations
│   ├── models/
│   │   ├── denseunet2d.py             # 8-ch DenseUNet2DFoundation (44.15M params)
│   │   └── models3d.py                # 3D SegResNet (8-ch), 3D SwinUNETR (8-ch), MONAI 3D BraTS wrapper
│   ├── fl/
│   │   ├── aggregators.py             # Server-side FL aggregators (FedAvg, TIES, MSCR, OPCM, DARE, TaskArith...)
│   │   ├── trainer_2d.py              # Unified Pres-Mean 2D FL, Local-Only, Scratch, Multi-Split & Oracle engines
│   │   └── trainer_3d.py              # 3D baselines, MONAI FairFT, thick-slice simulator & GPU hardware bench
│   └── analysis/
│       ├── stats.py                   # Patient-level aggregation, 95% Bootstrap CI, two-sided Wilcoxon + Holm
│       └── plotting.py                # 300-DPI Matplotlib visualization helpers
├── scripts/                           # Standalone CLI entrypoints aligned 1-to-1 with notebooks/
│   ├── 00_pretrain_stage0a.py
│   ├── 01_prepare_and_audit_data.py
│   ├── 02_run_stage1_extval_local3x3.py
│   ├── 03_run_stage2a_scratch.py
│   ├── 04_run_stage2b_s1_9methods.py
│   ├── 05_run_stage3_scenarios_s0_s2_s3.py
│   ├── 06_run_stage4_2d_vs_3d_benchmark.py
│   ├── 07_run_stage5_ablation_multiseed_stats.py
│   ├── 08_benchmark_server_aggregation.py
│   ├── 09_run_diagnostics_and_fairness.py
│   ├── 10_run_s1_3seed_ablation_part1.py
│   ├── 11_run_s1_3seed_ablation_part2.py
│   ├── 12_run_multisplit_and_fedmema.py
│   ├── 13_run_unified_s1_oracles_locals_baselines.py
│   ├── 14_run_unified_scenarios_s0_s2_s3.py
│   ├── 15_run_s0_thickslice_and_s3_3seeds.py
│   ├── 16_aggregate_unified_results.py
│   └── 17_generate_figures.py
├── notebooks/                         # Executed Colab/Kaggle notebooks (00–15)
└── results/                           # Experimental CSV/JSON outputs and aggregated summary tables
```

---

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

For automated dataset downloads in Stage 0A/0B, configure credentials via environment variables:

```bash
export HF_TOKEN="<your_huggingface_token>"
export KAGGLE_USERNAME="<your_kaggle_username>"
export KAGGLE_KEY="<your_kaggle_api_key>"
```

---

## Reproducing Results (CLI)

### 1. Fast CPU-Only Aggregation & Visualization from Committed Results (< 1 min)

```bash
# Rebuild all unified summary CSVs and two-sided Wilcoxon-Holm tables in results/unified_final_tables/
python3 scripts/16_aggregate_unified_results.py

# Regenerate all benchmark plots (Fig. 0 – Fig. 6) into results/figures/
python3 scripts/17_generate_figures.py --out-dir results/figures
```

### 2. Data Preparation & Pretraining

```bash
# Stage 0A: Inspect or launch 8-channel DenseUNet2D pretraining (or place stage2_ft_best.pt in checkpoints/)
python3 scripts/00_pretrain_stage0a.py --dry-run

# Stage 0B: Download public cohorts, run two-layer overlap audit, preprocess to Full-FOV 240x240 & build manifest
python3 scripts/01_prepare_and_audit_data.py
```

### 3. Unified `Pres-Mean` Benchmark Pipeline (Aligned with Notebooks `09`–`15`)

```bash
# Diagnostics, RawNoPost zero-shot, 36-round scratch, bs=4 low-VRAM check, val k_r sweep & MONAI 3D FairFT
python3 scripts/09_run_diagnostics_and_fairness.py

# 3-seed S1 benchmark & component ablation (Parts 1 & 2 across seeds 42, 123, 2026)
python3 scripts/10_run_s1_3seed_ablation_part1.py
python3 scripts/11_run_s1_3seed_ablation_part2.py

# Exact-count 3-split patient CV (Split100, Split2025) & 3-seed FedMEMA-Style baseline
python3 scripts/12_run_multisplit_and_fedmema.py

# Unified S1 centralized oracles (Full4, S1Mask), 3 local-only models, and remaining FL baselines
python3 scripts/13_run_unified_s1_oracles_locals_baselines.py

# Unified cross-scenario runs (S0 All-Join, S2 Controlled Reversed, S3 Single-Modality)
python3 scripts/14_run_unified_scenarios_s0_s2_s3.py

# Unified 2D S0 thick-slice inference (1/3/5 mm) & 5-method 3-seed S3 single-modality benchmark
python3 scripts/15_run_s0_thickslice_and_s3_3seeds.py --part all

# CPU/GPU server aggregation wall-clock latency benchmark
python3 scripts/08_benchmark_server_aggregation.py
```

Legacy Stage 1–5 entrypoints (`scripts/02_run_stage1_extval_local3x3.py` through `scripts/07_run_stage5_ablation_multiseed_stats.py`) are also preserved to mirror `notebooks/02`–`07`.

---

## License

This project is released under the [MIT License](LICENSE). Third-party public MRI cohorts (`BraTS`, `UCSF-PDGM`, `MU-Glioma-Post`, `RHUH-GBM`, `MOLAB`, `IXI`) and the official MONAI BraTS bundle remain subject to their respective original data licenses.
