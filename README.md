# Fed-MSCR: Modality-Aware Federated Adaptation of a Pretrained 2D Backbone for Brain Tumor Segmentation
---

## Key Highlights

1. **Zero-Leakage Multi-Hospital Clinical Benchmark (`342` unique patients / `590` scans)**:
   - Two-layer audit combining metadata union exclusion (`UCSF-PDGM-metadata_v5.csv` $\cup$ `BraTS2021_MappingToTCIA.xlsx`) and orientation-invariant 3D volumetric fingerprinting against **BraTS 2021 (`1,252` unique volumes)** and **BraTS 2024-GLI (`1,809` volumes)**.
   - Comprises three distinct clinical regimes with strict patient-level 70/15/15 splits: `UCSF-PDGM` (`199` pre-op LGG/HGG), `MU-Glioma-Post` (`103` post-operative / `271` scans), and `RHUH-GBM` (`40` longitudinal / `120` scans, with negative-background intensity correction).
2. **Parsimonious SVD-Free Federated Aggregation (`Fed-MSCR`)**:
   - Decouples **8-Channel Modality-Aware Stem Gating** (aggregating image channel $m$ and availability mask channel $m+4$ strictly across active hospitals acquiring modality $m$) from **Sign-Consensus Magnitude Trimming ($k_\tau = 0.30$)** on network body layers.
   - Recovers **95.85%** of the centralized S1-masked oracle (`0.7897` vs. `0.8239` Dice; $+6.74\%$ over zero-shot, $p_{\mathrm{holm}} = 0.010$; $+29.5\%$ to $+50.2\%$ over from-scratch FL, $p_{\mathrm{holm}} < 10^{-5}$), leads across staggered regimes (`S1` and `S2`) and 3-seed stability (`42, 123, 2026`), and runs in **`4.65 ± 0.16 s/round`** on a **CPU-only** server (**5.82× faster** than CPU `Fed-OPCM` SVD).
3. **Clinical Thick-Slice & Elastic Hardware Advantage over 3D SOTA**:
   - Across `1 mm -> 3 mm -> 5 mm` clinical thick-slice anisotropy, adapted 2D (`Fed-TIES` / `Fed-MSCR`) achieves **`0.6818` Dice (`7.48 mm` HD95)** at 5 mm missing-modality testing versus **`0.4353` Dice (`40.49 mm` HD95)** for fine-tuned pretrained 3D MONAI BraTS SegResNet (**+24.64% Dice**, **5.4× lower HD95**).
   - 2D inference scales elastically down to **`0.65 GB` peak VRAM** (`bs=1`) and accelerates linearly with slice thickness (`0.53–0.59 s/patient` at 5 mm).

---

## Repository Structure

```text
.
├── configs/
│   └── experiment_config.yaml         # Single source of truth for paths, masks (S0-S3), seeds & hyperparameters
├── data/
│   ├── README.md                      # Dataset acquisition instructions & directory contract
│   ├── metadata/                      # Clinical metadata for Layer 1 audit (UCSF CSV & BraTS21 TCIA XLSX)
│   ├── raw/                           # (Git-ignored) Temporary raw downloads
│   ├── fingerprint_banks/             # (Git-ignored) Cached BraTS21 & BraTS24-GLI 3D fingerprint JSONs
│   └── processed/                     # (Git-ignored) Full-FOV .npz volumes & split_manifest.json
├── checkpoints/
│   └── README.md                      # Pretrained stage2_ft_best.pt instructions (44.15M params, ~168 MB)
├── src/fed_mscr/                      # Modular from-scratch Python package
│   ├── config.py                      # Config loader, seeding, canonical site ordering
│   ├── losses_metrics.py              # Dice+CE losses, tight-bbox 3D LCC postprocessing & EDT HD95/ASSD
│   ├── data/
│   │   ├── acquisition.py             # Stage 0A cohort registry & Stage 0B streaming download/audit/ingestion
│   │   ├── audit.py                   # Layer 1 metadata union & Layer 2 orientation-invariant 3D fingerprinting
│   │   ├── preprocessing.py           # Full-FOV 240x240 p95 normalization, RHUH bg-fix & manifest builder
│   │   └── datasets.py                # Bounded Low-RAM LRU 2D/3D PyTorch datasets & GPU augmentations
│   ├── models/
│   │   ├── denseunet2d.py             # 8-ch DenseUNet2DFoundation (44.15M params)
│   │   └── models3d.py                # 3D SegResNet (8-ch), 3D SwinUNETR (8-ch), Pretrained MONAI 3D BraTS
│   ├── fl/
│   │   ├── aggregators.py             # All 9 FL server aggregators (FedAvg .. Fed-OPCM, Fed-MSCR, Fed-MHCM)
│   │   ├── trainer_2d.py              # 2D FL, Scratch, Local-Only, Multi-Seed, Ablation & Oracle engines
│   │   └── trainer_3d.py              # 3D SOTA FL, thick-slice simulator (1/3/5 mm) & pure-GPU hardware bench
│   └── analysis/
│       ├── stats.py                   # Patient-level aggregation, 95% Bootstrap CI, Wilcoxon + Holm-Bonferroni
│       └── plotting.py                # Publication 300-DPI figure generators
├── scripts/                           # Standalone end-to-end CLI entrypoints (no notebook required)
│   ├── 00_pretrain_stage0a.py
│   ├── 01_prepare_and_audit_data.py
│   ├── 02_run_stage1_extval_local3x3.py
│   ├── 03_run_stage2a_scratch.py
│   ├── 04_run_stage2b_s1_9methods.py
│   ├── 05_run_stage3_scenarios_s0_s2_s3.py
│   ├── 06_run_stage4_2d_vs_3d_benchmark.py
│   ├── 07_run_stage5_ablation_multiseed_stats.py
│   └── 08_benchmark_server_aggregation.py
├── notebooks/                         # 10 canonical executed Colab/Kaggle notebooks (English comments/markdown)
├── results/                           # Complete experimental CSV/JSON/PNG outputs (Stages 1–5 + server latency)
├── manuscript/                        # IEEE JBHI LaTeX source (main.tex, supplementary.tex, figures/, PDFs)
└── docs/
    └── DATA_PROVENANCE_AND_AUDIT.md   # Exact table-by-table & figure-by-figure provenance audit map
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

## Reproducing All Experiments from Scratch (CLI)

### 1. Fast CPU-Only Reproduction of All Statistical Tables & Core Figures (< 1 min)
Using the committed per-case CSV outputs in `results/`:
```bash
python scripts/07_run_stage5_ablation_multiseed_stats.py --stats-only --out-dir /tmp/stage5_repro
```

### 2. Full End-to-End Pipeline from Raw Public Datasets
```bash
# Stage 0A: Inspect or run 8-channel DenseUNet2D pretraining (or place stage2_ft_best.pt in checkpoints/)
python scripts/00_pretrain_stage0a.py --dry-run

# Stage 0B: Download BraTS21/24 banks + UCSF-PDGM, MU-Glioma-Post, RHUH-GBM, run 2-layer audit & build manifest
python scripts/01_prepare_and_audit_data.py

# Stage 1: Zero-shot external validation & 3x3 cross-hospital local-only generalization
python scripts/02_run_stage1_extval_local3x3.py

# Stage 2A: From-scratch federated baselines (4-ch vs 8-ch, FreezeBN / UnfreezeBN / FedBN)
python scripts/03_run_stage2a_scratch.py

# Stage 2B: 9-method pretrained federated adaptation benchmark on Scenario S1 (1-3-5 staggered)
python scripts/04_run_stage2b_s1_9methods.py

# Stage 3: Controlled cross-scenario benchmark (S0 All-Join, S2 Controlled Reversed, S3 Single-Modality)
python scripts/05_run_stage3_scenarios_s0_s2_s3.py

# Stage 4: Pretrained 2D vs 3D SOTA (1/3/5 mm thick-slice anisotropy, small-N RHUH, pure-GPU VRAM/latency)
python scripts/06_run_stage4_2d_vs_3d_benchmark.py

# Stage 5: Multi-seed stability (seeds 123, 2026), Fed-MSCR ablation/top-k sensitivity, centralized oracles & stats
python scripts/07_run_stage5_ablation_multiseed_stats.py

# Server Aggregation Latency Benchmark (FedWeightedAvg, Fed-TIES, Fed-MSCR, Fed-OPCM CPU/GPU)
python scripts/08_benchmark_server_aggregation.py
```

---

## Provenance & Manuscript Compilation

- Every table (`Table I–VII`, `Table S-I–S-V`) and figure (`Fig. 1–9`) is traced to its exact source CSV, script, and notebook cell in [docs/DATA_PROVENANCE_AND_AUDIT.md](docs/DATA_PROVENANCE_AND_AUDIT.md).
- To recompile the IEEE JBHI PDFs locally (requires TeX Live / MacTeX):
  ```bash
  cd manuscript
  pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
  pdflatex supplementary.tex && bibtex supplementary && pdflatex supplementary.tex && pdflatex supplementary.tex
  ```

## License

This project is released under the [MIT License](LICENSE). Third-party public MRI cohorts (`BraTS`, `UCSF-PDGM`, `MU-Glioma-Post`, `RHUH-GBM`, `MOLAB`, `IXI`) and the official MONAI BraTS bundle remain subject to their respective original data licenses.
