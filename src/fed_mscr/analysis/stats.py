"""Patient-level aggregation, 95% Bootstrap CI, and Paired Wilcoxon + Holm-Bonferroni statistics."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np


def load_patient_level_metrics(csv_path: Path) -> dict[tuple[str, str], dict[str, float]]:
    """Read a per-case evaluation CSV and average longitudinal scans to patient level."""
    grouped: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    with open(csv_path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = (row["site"], row["patient_id"])
            rec: dict[str, float] = {}
            for k, v in row.items():
                if k in ("site", "patient_id", "scan_id", "case_id"):
                    continue
                try:
                    fv = float(v)
                    if not math.isnan(fv):
                        rec[k] = fv
                except (TypeError, ValueError):
                    pass
            # Compute per-case Pres-Mean over present subregions (WT + TC_Present + ET_Present)
            if "Present_Mean_Dice" not in rec:
                pres = []
                if "WT_Dice" in rec:
                    pres.append(rec["WT_Dice"])
                for col in ("TC_Dice_Present", "Present_TC_Dice"):
                    if col in rec:
                        pres.append(rec[col])
                        break
                for col in ("ET_Dice_Present", "Present_ET_Dice"):
                    if col in rec:
                        pres.append(rec[col])
                        break
                if pres:
                    rec["Present_Mean_Dice"] = float(np.mean(pres))
            grouped[key].append(rec)

    out: dict[tuple[str, str], dict[str, float]] = {}
    for key, recs in sorted(grouped.items()):
        keys = set().union(*(r.keys() for r in recs))
        out[key] = {k: float(np.mean([r[k] for r in recs if k in r])) for k in keys}
    return out


def bootstrap_ci95(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    """Compute sample mean and percentile 95% bootstrap confidence interval."""
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return float(vals.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni family-wise error rate correction."""
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: (1.0 if math.isnan(x[1]) else x[1]))
    adj = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        if math.isnan(p):
            adj[orig_idx] = float("nan")
        else:
            val = min(1.0, p * (m - rank))
            running_max = max(running_max, val)
            adj[orig_idx] = running_max
    return adj


def paired_wilcoxon_signed_rank(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """
    Two-sided paired Wilcoxon signed-rank test.
    Uses `scipy.stats.wilcoxon` when SciPy is installed, with a tie-corrected asymptotic
    normal fallback so statistical verification also works in minimal environments.
    """
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    diff = diff[~np.isnan(diff)]
    nz = diff[diff != 0.0]
    if len(nz) == 0:
        return 0.0, 1.0
    try:
        from scipy.stats import wilcoxon

        res = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        return float(res.statistic), float(res.pvalue)
    except ImportError:
        n = len(nz)
        abs_d = np.abs(nz)
        order = np.argsort(abs_d)
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        tie_sum = 0.0
        while i < n:
            j = i
            while j + 1 < n and abs_d[order[j + 1]] == abs_d[order[i]]:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_rank
            t = j - i + 1
            if t > 1:
                tie_sum += t * (t * t - 1)
            i = j + 1
        w_pos = float(ranks[nz > 0].sum())
        w_neg = float(ranks[nz < 0].sum())
        w_stat = min(w_pos, w_neg)
        mean_w = n * (n + 1) / 4.0
        var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_sum) / 24.0
        if var_w <= 0:
            return w_stat, 1.0
        z = (abs(w_pos - mean_w) - 0.5) / math.sqrt(var_w)
        p_val = math.erfc(max(z, 0.0) / math.sqrt(2.0))
        return w_stat, float(min(1.0, max(0.0, p_val)))


def paired_wilcoxon_detailed(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """
    Compute two-sided paired Wilcoxon signed-rank test WITH direction diagnostics:
    median difference, win/loss counts, rank-biserial correlation `r_rb` in [-1, 1],
    and a `Sign_Reversal_Warning` flag when mean difference disagrees with signed-rank direction.
    """
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    diff = diff[~np.isnan(diff)]
    w_stat, p_val = paired_wilcoxon_signed_rank(x, y)
    nz = diff[diff != 0.0]
    n = len(nz)
    wins = int((diff > 1e-12).sum())
    losses = int((diff < -1e-12).sum())
    ties = int(len(diff) - wins - losses)
    mean_d = float(np.mean(diff)) if len(diff) > 0 else float("nan")
    med_d = float(np.median(diff)) if len(diff) > 0 else float("nan")
    if n == 0:
        r_rb = 0.0
    else:
        abs_d = np.abs(nz)
        order = np.argsort(abs_d)
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and abs_d[order[j + 1]] == abs_d[order[i]]:
                j += 1
            ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        w_pos = float(ranks[nz > 0].sum())
        w_neg = float(ranks[nz < 0].sum())
        r_rb = (w_pos - w_neg) / (n * (n + 1) / 2.0)
    sign_rev = bool((mean_d * r_rb < 0.0) and (p_val < 0.05))
    return {
        "N_Paired_Pt": len(diff),
        "Delta_Mean": round(mean_d, 4),
        "Median_Diff": round(med_d, 4),
        "Wins_A_gt_B": wins,
        "Losses_A_lt_B": losses,
        "Ties": ties,
        "Rank_Biserial_r": round(r_rb, 3),
        "Wilcoxon_W": round(w_stat, 1),
        "p_raw": p_val,
        "Sign_Reversal_Warning": sign_rev,
    }


def run_planned_wilcoxon_families(
    patient_tables: dict[str, dict[tuple[str, str], dict[str, float]]],
    reference_method: str = "Fed_MSCR",
    metric: str = "Mean_Dice",
) -> list[dict[str, Any]]:
    """
    Compute planned family-wise Holm-Bonferroni Wilcoxon comparisons against `reference_method`:
      - Family A: 8 paradigm baselines (4 scratch + Zero-Shot + 3 local-only)
      - Family B: 8 pretrained federated baselines
      - Family C: 2 centralized pooled oracles
    """
    families = [
        (
            "FamilyA_Paradigm_vs_FedMSCR (8 pairs)",
            [
                "Scratch_4ch_FreezeBN_FedWeightedAvg",
                "Scratch_4ch_UnfreezeBN_FedWeightedAvg",
                "Scratch_8ch_FreezeBN_FedWeightedAvg",
                "Scratch_8ch_FedBN_FedWeightedAvg",
                "Foundation_ZeroShot_S1",
                "Local_foundation_mu_glioma_post",
                "Local_foundation_ucsf_pdgm",
                "Local_foundation_rhuh_gbm",
            ],
        ),
        (
            "FamilyB_FL_Baselines_vs_FedMSCR (8 pairs)",
            [
                "FedWeightedAvg",
                "FedProx",
                "Fed_TaskArithmetic",
                "Fed_TIES",
                "Fed_DARE",
                "Fed_ModConsist",
                "Fed_OPCM_Tuned",
                "Fed_MHCM_Proposed",
            ],
        ),
        (
            "FamilyC_Oracle_vs_FedMSCR (2 pairs)",
            [
                "Oracle_Centralized_S1Mask",
                "Oracle_Centralized_Full4Mod_on_S1",
            ],
        ),
    ]

    ref_tbl = patient_tables.get(reference_method)
    if not ref_tbl:
        return []

    rows: list[dict[str, Any]] = []
    for fam_name, targets in families:
        fam_rows = []
        p_raws = []
        for tgt in targets:
            tgt_tbl = patient_tables.get(tgt)
            if not tgt_tbl:
                continue
            shared = sorted(set(ref_tbl.keys()) & set(tgt_tbl.keys()))
            xa = np.array([ref_tbl[k].get(metric, float("nan")) for k in shared], dtype=np.float64)
            xb = np.array([tgt_tbl[k].get(metric, float("nan")) for k in shared], dtype=np.float64)
            det = paired_wilcoxon_detailed(xa, xb)
            p_raws.append(det["p_raw"])
            fam_rows.append({
                "Family": fam_name,
                "Metric": metric,
                "Method_A": reference_method,
                "Method_B": tgt,
                "Mean_A": round(float(np.nanmean(xa)), 4),
                "Mean_B": round(float(np.nanmean(xb)), 4),
                **det,
            })
        p_holms = holm_bonferroni(p_raws)
        for r, ph in zip(fam_rows, p_holms):
            r["p_holm_planned"] = ph
            r["Sig_holm_0.05"] = bool(ph < 0.05)
        rows.extend(fam_rows)
    return rows


def run_pairwise_wilcoxon_scenario(
    scenario_name: str,
    method_tables: dict[str, dict[tuple[str, str], dict[str, float]]],
    metrics: tuple[str, ...] = ("Mean_Dice", "Present_Mean_Dice", "Mean_HD95", "Present_Mean_HD95", "Mean_ASSD"),
) -> list[dict[str, Any]]:
    """Run all C(M, 2) paired Wilcoxon tests with Holm-Bonferroni adjustment and direction checks within a scenario."""
    names = sorted(method_tables.keys())
    all_rows: list[dict[str, Any]] = []
    for metric in metrics:
        m_rows = []
        p_raws = []
        for ma, mb in combinations(names, 2):
            ta, tb = method_tables[ma], method_tables[mb]
            shared = sorted(set(ta.keys()) & set(tb.keys()))
            xa = np.array([ta[k].get(metric, float("nan")) for k in shared], dtype=np.float64)
            xb = np.array([tb[k].get(metric, float("nan")) for k in shared], dtype=np.float64)
            det = paired_wilcoxon_detailed(xa, xb)
            p_raws.append(det["p_raw"])
            m_rows.append({
                "Scenario": scenario_name,
                "Metric": metric,
                "Method_A": ma,
                "Method_B": mb,
                "Mean_A": round(float(np.nanmean(xa)), 4),
                "Mean_B": round(float(np.nanmean(xb)), 4),
                "Delta_A_minus_B": det["Delta_Mean"],
                **det,
            })
        p_holms = holm_bonferroni(p_raws)
        for r, ph in zip(m_rows, p_holms):
            r["p_holm"] = ph
            r["Sig_raw_0.05"] = bool(r["p_raw"] < 0.05)
            r["Sig_holm_0.05"] = bool(ph < 0.05)
        all_rows.extend(m_rows)
    return all_rows


def run_stage5_statistical_audit(results_root: Path, out_dir: Path) -> dict[str, Any]:
    """
    Collect all Stage 1-5 per-case CSVs from `results_root`, compute Bootstrap 95% CIs,
    planned Family A/B/C Wilcoxon tests on S1, and all-pair Wilcoxon tests on S0/S2/S3.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    s1_dir = results_root / "results_stage1_extval_local3x3"
    s2a_dir = results_root / "results_stage2a_s1_scratch"
    s2b_dir = results_root / "results_stage2b_s1_foundation_9methods"
    s3_dir = results_root / "results_stage3_s0_s2_s3_top4"
    s5_dir = results_root / "results_stage5_ablation_multiseed_stats"

    s1_files = {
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
    for m in (
        "FedWeightedAvg", "FedProx", "Fed_TaskArithmetic", "Fed_TIES",
        "Fed_DARE", "Fed_ModConsist", "Fed_OPCM_Tuned", "Fed_MSCR", "Fed_MHCM_Proposed",
    ):
        cand_s1 = s2b_dir / f"S1_{m}_test_per_case.csv"
        s1_files[m] = cand_s1 if cand_s1.exists() else (s2b_dir / f"{m}_test_per_case.csv")

    s1_tables = {name: load_patient_level_metrics(fp) for name, fp in s1_files.items() if fp.exists()}

    # 1. Bootstrap 95% CI table
    ci_rows = []
    for name, tbl in sorted(s1_tables.items()):
        dice_vals = np.array([v.get("Mean_Dice", float("nan")) for v in tbl.values()], dtype=np.float64)
        pres_vals = np.array([v.get("Present_Mean_Dice", float("nan")) for v in tbl.values()], dtype=np.float64)
        hd_vals = np.array([v.get("Mean_HD95", float("nan")) for v in tbl.values()], dtype=np.float64)
        mean_d, lo_d, hi_d = bootstrap_ci95(dice_vals)
        ci_rows.append({
            "Method": name,
            "N_Patients": len(tbl),
            "Mean_Dice": round(mean_d, 4),
            "CI95_Lo": round(lo_d, 4),
            "CI95_Hi": round(hi_d, 4),
            "Present_Mean_Dice": round(float(np.nanmean(pres_vals)), 4),
            "Mean_HD95_mm": round(float(np.nanmean(hd_vals)), 2),
        })
    ci_rows.sort(key=lambda r: r["Mean_Dice"], reverse=True)
    _write_csv(out_dir / "s1_bootstrap_ci95.csv", ci_rows)

    # 2. Planned Family A/B/C Wilcoxon
    planned_rows = run_planned_wilcoxon_families(s1_tables, reference_method="Fed_MSCR", metric="Mean_Dice")
    _write_csv(out_dir / "s1_planned_wilcoxon_holm.csv", planned_rows)

    # 3. Cross-scenario S0/S2/S3 pairwise Wilcoxon
    s023_rows: list[dict[str, Any]] = []
    for sc in ("S0_AllJoin_R1", "S2_Controlled_Reversed_1_3_5", "S3_Severe_SingleModality"):
        sc_tbls = {}
        for m in ("FedWeightedAvg", "Fed_OPCM_Tuned", "Fed_MSCR", "Fed_TIES"):
            fp = s3_dir / f"{sc}__{m}_test_per_case.csv"
            if fp.exists():
                sc_tbls[m] = load_patient_level_metrics(fp)
        if len(sc_tbls) >= 2:
            s023_rows.extend(run_pairwise_wilcoxon_scenario(sc, sc_tbls))
    _write_csv(out_dir / "s0_s2_s3_wilcoxon_holm.csv", s023_rows)

    return {
        "n_s1_models": len(s1_tables),
        "n_planned_tests": len(planned_rows),
        "n_s023_tests": len(s023_rows),
        "top_s1": ci_rows[0] if ci_rows else {},
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
