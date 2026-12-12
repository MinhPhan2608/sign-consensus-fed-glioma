#!/usr/bin/env python3
"""
Post-Kaggle Unified Aggregator for All 6 Notebooks (09 -> 14).

Unzip the 6 Kaggle output bundles into `results/` and run:
    python3 scripts/09_aggregate_cp1_cp3_results.py

Produces zero-protocol-mixing publication tables in `results/unified_final_tables/`:
  1. table2_unified_s1_complete.csv (Oracles, Locals, ZeroShot, Scratch, all FL methods)
  2. table3_unified_s0_s2_s3_summary.csv & table3_unified_s0_s2_s3_wilcoxon.csv
  3. table4_3seed_benchmark.csv & table4_3seed_paired_wilcoxon.csv
  4. table5_val_kr_sweep_ties_vs_mscr.csv
  5. table_multisplit_3fold_exact.csv (Split42, Split100, Split2025 — all N_test=53, RHUH=8)
  6. table_audit_0960_sensitivity.csv (Test metrics WITH vs WITHOUT MU borderline cos>=0.960 patients)
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fed_mscr.analysis.stats import holm_bonferroni, load_patient_level_metrics, paired_wilcoxon_detailed

RES = ROOT / "results"
OUT = RES / "unified_final_tables"
OUT.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def find_file(name: str) -> Path | None:
    for hit in RES.rglob(name):
        return hit
    return None


def main() -> None:
    # 1. Unified Table II (Seed 42, 100% Pres-Mean Val-Selected protocol — ZERO protocol mixing!)
    t2_specs = [
        ("Oracle_S1Mask", "UnifiedT2_Oracle_S1Mask"),
        ("Oracle_Full4Mod", "UnifiedT2_Oracle_Full4Mod"),
        ("Scratch_8ch_FedBN_36rds", "CP1D_Scratch8ch_FedBN_36rds_seed42"),
        ("Local_2D_UCSF", "UnifiedT2_Local2D_ucsf_pdgm"),
        ("Local_2D_MU", "UnifiedT2_Local2D_mu_glioma_post"),
        ("Local_2D_RHUH", "UnifiedT2_Local2D_rhuh_gbm"),
        ("FedWeightedAvg", "CP2_FedWeightedAvg_seed42"),
        ("FedProx", "UnifiedT2_FedProx_seed42"),
        ("Fed_DARE", "UnifiedT2_FedDARE_seed42"),
        ("Fed_TaskArithmetic", "UnifiedT2_FedTaskArith_seed42"),
        ("Fed_ModConsist", "CP3_UnifiedT2_FedModConsist_seed42"),
        ("Fed_MHCM", "UnifiedT2_FedMHCM_seed42"),
        ("Fed_OPCM_Clean", "CP2_FedOPCM_Clean_seed42"),
        ("FedAvg_ModDrop", "CP2_FedAvg_ModDrop_seed42"),
        ("FedMEMA_Style_Anchor", "CP3_FedMEMA_Style_seed42"),
        ("Fed_TIES_kr025", "CP2_FedTIES_kr025_seed42"),
        ("Fed_TIES_kr030", "CP2_FedTIES_kr030_seed42"),
        ("Fed_MSCR_Fixed_kr025", "CP2_FedMSCR_Fixed_kr025_seed42"),
        ("Fed_MSCR_Orig_kr025", "CP2_FedMSCR_Orig_kr025_seed42"),
        ("StemGateOnly_kr100", "CP2_StemGateOnly_kr100_seed42"),
        ("Fed_TIES_bs4_accum3", "CP1C_FedTIES_bs4_accum3_seed42"),
    ]
    t2_rows = []
    zs_p = find_file("CP1A_ZeroShot_S1_Raw_vs_Post.json")
    if zs_p:
        zs = json.loads(zs_p.read_text(encoding="utf-8"))
        ps, rs = zs["post"], zs["raw"]
        t2_rows.append({
            "Model": "ZeroShot_S1", "Best_Val_Pres_Round": 0,
            "Pres_Mean": round(ps["Pooled_Pt_Present_Mean_Dice"], 4),
            "Std_Mean": round(ps["Pooled_Pt_Mean_Dice"], 4),
            "Pres_HD95": round(ps["Pooled_Pt_Present_Mean_HD95"], 2),
            "Pres_HD95_Pen": round(ps["Pooled_Pt_Present_Mean_HD95_Pen"], 2),
            "Empty_ET_Spec": round(ps["Empty_ET_Spec"], 4),
            "Missed_ET_Rate": round(ps.get("Missed_ET_Rate", float("nan")), 4),
            "RawNoPost_Pres": round(rs["Pooled_Pt_Present_Mean_Dice"], 4),
            "RawNoPost_Std": round(rs["Pooled_Pt_Mean_Dice"], 4),
            "StdSel_Std": round(ps["Pooled_Pt_Mean_Dice"], 4),
            "Peak_Train_VRAM_GB": 0.0,
        })
    for lbl, tag in t2_specs:
        jp = find_file(f"{tag}_test_summary.json")
        if not jp:
            continue
        d = json.loads(jp.read_text(encoding="utf-8"))
        t2_rows.append({
            "Model": lbl, "Best_Val_Pres_Round": d.get("Best_Val_Pres_Round"),
            "Pres_Mean": round(d.get("Pooled_Pt_Present_Mean_Dice", float("nan")), 4),
            "Std_Mean": round(d.get("Pooled_Pt_Mean_Dice", float("nan")), 4),
            "Pres_HD95": round(d.get("Pooled_Pt_Present_Mean_HD95", float("nan")), 2),
            "Pres_HD95_Pen": round(d.get("Pooled_Pt_Present_Mean_HD95_Pen", float("nan")), 2),
            "Empty_ET_Spec": round(d.get("Empty_ET_Spec", float("nan")), 4),
            "Missed_ET_Rate": round(d.get("Missed_ET_Rate", float("nan")), 4),
            "RawNoPost_Pres": round(d.get("RawNoPost_Pres_Dice", float("nan")), 4),
            "RawNoPost_Std": round(d.get("RawNoPost_Std_Dice", float("nan")), 4),
            "StdSel_Std": round(d.get("StdSel_Std_Dice", float("nan")), 4),
            "Peak_Train_VRAM_GB": d.get("Peak_Train_VRAM_GB", float("nan")),
        })
    write_csv(OUT / "table2_unified_s1_complete.csv", t2_rows)
    print(f"[+] Wrote table2_unified_s1_complete.csv ({len(t2_rows)} models)")

    # 2. Unified Table III (S0, S2, S3) + Directed Wilcoxon with Global Holm
    t3_rows, t3_wilc = [], []
    sc_names = ("S0_AllJoin", "S2_Reversed", "S3_SingleMod")
    m4 = ("FedWeightedAvg", "FedTIES_kr025", "FedMSCR_Fixed_kr025", "FedOPCM_Clean")
    for sc in sc_names:
        sc_pts = {}
        for m in m4:
            tag = f"UnifiedT3_{sc}__{m}"
            jp = find_file(f"{tag}_test_summary.json")
            cp = find_file(f"{tag}_test_per_case.csv")
            if jp:
                d = json.loads(jp.read_text(encoding="utf-8"))
                t3_rows.append({
                    "Scenario": sc, "Method": m, "Best_Val_Pres_Round": d.get("Best_Val_Pres_Round"),
                    "Pres_Mean": round(d.get("Pooled_Pt_Present_Mean_Dice", float("nan")), 4),
                    "Std_Mean": round(d.get("Pooled_Pt_Mean_Dice", float("nan")), 4),
                    "Pres_HD95": round(d.get("Pooled_Pt_Present_Mean_HD95", float("nan")), 2),
                    "Pres_HD95_Pen": round(d.get("Pooled_Pt_Present_Mean_HD95_Pen", float("nan")), 2),
                    "Empty_ET_Spec": round(d.get("Empty_ET_Spec", float("nan")), 4),
                })
            if cp:
                sc_pts[m] = load_patient_level_metrics(cp)
        if len(sc_pts) >= 2:
            for metric in ("Present_Mean_Dice", "Mean_Dice", "Present_Mean_HD95", "Present_Mean_HD95_Pen"):
                fam = []
                for ma, mb in combinations(sorted(sc_pts.keys()), 2):
                    ta, tb = sc_pts[ma], sc_pts[mb]
                    sh = sorted(set(ta.keys()) & set(tb.keys()))
                    xa = np.array([ta[k].get(metric, float("nan")) for k in sh], dtype=np.float64)
                    xb = np.array([tb[k].get(metric, float("nan")) for k in sh], dtype=np.float64)
                    det = paired_wilcoxon_detailed(xa, xb)
                    fam.append({"Scenario": sc, "Metric": metric, "Method_A": ma, "Method_B": mb, "Mean_A": round(float(np.nanmean(xa)), 4), "Mean_B": round(float(np.nanmean(xb)), 4), **det})
                for r, ph in zip(fam, holm_bonferroni([x["p_raw"] for x in fam])):
                    r["p_holm_family"] = round(ph, 6)
                t3_wilc.extend(fam)
    write_csv(OUT / "table3_unified_s0_s2_s3_summary.csv", t3_rows)
    write_csv(OUT / "table3_unified_s0_s2_s3_wilcoxon.csv", t3_wilc)
    print(f"[+] Wrote Table III unified summary ({len(t3_rows)} rows) & Wilcoxon ({len(t3_wilc)} pairs)")

    # 3. 3-Seed Benchmark & Patient-Averaged Paired Wilcoxon (9 methods x 3 seeds)
    methods_3seed = [
        ("FedWeightedAvg", "CP2_FedWeightedAvg_seed{s}"),
        ("Fed_OPCM_Clean", "CP2_FedOPCM_Clean_seed{s}"),
        ("Fed_TIES_kr025", "CP2_FedTIES_kr025_seed{s}"),
        ("Fed_TIES_kr030", "CP2_FedTIES_kr030_seed{s}"),
        ("Fed_MSCR_Fixed_kr025", "CP2_FedMSCR_Fixed_kr025_seed{s}"),
        ("Fed_MSCR_Orig_kr025", "CP2_FedMSCR_Orig_kr025_seed{s}"),
        ("StemGateOnly_kr100", "CP2_StemGateOnly_kr100_seed{s}"),
        ("FedAvg_ModDrop", "CP2_FedAvg_ModDrop_seed{s}"),
        ("FedMEMA_Style_Anchor", "CP3_FedMEMA_Style_seed{s}"),
    ]
    t4_rows, pt_3s = [], {}
    for lbl, pat in methods_3seed:
        js, spts = [], []
        for s in (42, 123, 2026):
            jp, cp = find_file(f"{pat.format(s=s)}_test_summary.json"), find_file(f"{pat.format(s=s)}_test_per_case.csv")
            if jp and cp:
                js.append(json.loads(jp.read_text(encoding="utf-8")))
                spts.append(load_patient_level_metrics(cp))
        if not js:
            continue
        def _ms(k):
            vs = [float(j[k]) for j in js if k in j and not math.isnan(float(j[k]))]
            return "N/A" if not vs else (f"{vs[0]:.4f}" if len(vs) == 1 else f"{statistics.mean(vs):.4f} +/- {statistics.stdev(vs):.4f}")
        t4_rows.append({
            "Method": lbl, "Seeds": len(js),
            "Val_Pres_Mean": _ms("Best_Val_Pres_Score"),
            "Test_Pres_Mean": _ms("Pooled_Pt_Present_Mean_Dice"),
            "Test_Std_Mean": _ms("Pooled_Pt_Mean_Dice"),
            "Test_Pres_HD95": _ms("Pooled_Pt_Present_Mean_HD95"),
            "Test_Pres_HD95_Pen": _ms("Pooled_Pt_Present_Mean_HD95_Pen"),
            "RawNoPost_Pres": _ms("RawNoPost_Pres_Dice"),
            "Empty_ET_Spec": _ms("Empty_ET_Spec"),
            "Missed_ET_Rate": _ms("Missed_ET_Rate"),
            "StdSel_Std_Mean": _ms("StdSel_Std_Dice"),
        })
        if len(spts) == 3:
            sh = sorted(set(spts[0]) & set(spts[1]) & set(spts[2]))
            pt_3s[lbl] = {k: {c: float(np.nanmean([sp[k].get(c, float("nan")) for sp in spts])) for c in ("Mean_Dice", "Present_Mean_Dice", "Present_Mean_HD95", "Present_Mean_HD95_Pen")} for k in sh}
    write_csv(OUT / "table4_3seed_benchmark.csv", t4_rows)

    t4_wilc = []
    if len(pt_3s) >= 2:
        for metric in ("Present_Mean_Dice", "Mean_Dice", "Present_Mean_HD95", "Present_Mean_HD95_Pen"):
            fam = []
            for ma, mb in combinations(sorted(pt_3s.keys()), 2):
                ta, tb = pt_3s[ma], pt_3s[mb]
                sh = sorted(set(ta) & set(tb))
                xa = np.array([ta[k][metric] for k in sh], dtype=np.float64)
                xb = np.array([tb[k][metric] for k in sh], dtype=np.float64)
                det = paired_wilcoxon_detailed(xa, xb)
                fam.append({"Metric": metric, "Method_A": ma, "Method_B": mb, "Mean_A": round(float(np.nanmean(xa)), 4), "Mean_B": round(float(np.nanmean(xb)), 4), **det})
            for r, ph in zip(fam, holm_bonferroni([x["p_raw"] for x in fam])):
                r["p_holm"] = round(ph, 6)
                r["Sig_holm_0.05"] = bool(ph < 0.05)
            t4_wilc.extend(fam)
        write_csv(OUT / "table4_3seed_paired_wilcoxon.csv", t4_wilc)
    print(f"[+] Wrote Table IV 3-seed benchmark ({len(t4_rows)} methods) & Wilcoxon ({len(t4_wilc)} pairs)")

    # 4. Symmetric Val-only kr Sweep (TIES vs MSCR_Fixed across kr in {0.15, 0.25, 0.30, 0.50})
    kr_rows = []
    for fam, kr, tag in [
        ("Fed_TIES", 0.15, "CP1_ValSweep_FedTIES_kr015_seed42"),
        ("Fed_TIES", 0.25, "CP2_FedTIES_kr025_seed42"),
        ("Fed_TIES", 0.30, "CP2_FedTIES_kr030_seed42"),
        ("Fed_TIES", 0.50, "CP1_ValSweep_FedTIES_kr050_seed42"),
        ("Fed_MSCR_Fixed", 0.15, "CP1_ValSweep_FedMSCR_Fixed_kr015_seed42"),
        ("Fed_MSCR_Fixed", 0.25, "CP2_FedMSCR_Fixed_kr025_seed42"),
        ("Fed_MSCR_Fixed", 0.50, "CP1_ValSweep_FedMSCR_Fixed_kr050_seed42"),
    ]:
        jp = find_file(f"{tag}_test_summary.json")
        if jp:
            d = json.loads(jp.read_text(encoding="utf-8"))
            kr_rows.append({
                "Family": fam, "kr": kr, "Best_Val_Pres_Round": d.get("Best_Val_Pres_Round"),
                "Val_Pres_Dice": d.get("Best_Val_Pres_Score"),
                "Test_Pres_Dice": round(d.get("Pooled_Pt_Present_Mean_Dice", float("nan")), 4),
                "Test_Std_Dice": round(d.get("Pooled_Pt_Mean_Dice", float("nan")), 4),
                "Test_Pres_HD95": round(d.get("Pooled_Pt_Present_Mean_HD95", float("nan")), 2),
            })
    write_csv(OUT / "table5_val_kr_sweep_ties_vs_mscr.csv", kr_rows)

    # 5. Exact-Count 3-Split Multi-Split Summary (Split42, Split100, Split2025)
    ms_rows = []
    for m_lbl, t42, t100, t2025 in [
        ("FedWeightedAvg", "CP2_FedWeightedAvg_seed42", "CP3_Split100_FedWeightedAvg", "CP3_Split2025_FedWeightedAvg"),
        ("Fed_TIES_kr025", "CP2_FedTIES_kr025_seed42", "CP3_Split100_FedTIES_kr025", "CP3_Split2025_FedTIES_kr025"),
        ("Fed_MSCR_Fixed_kr025", "CP2_FedMSCR_Fixed_kr025_seed42", "CP3_Split100_FedMSCR_Fixed_kr025", "CP3_Split2025_FedMSCR_Fixed_kr025"),
        ("FedAvg_ModDrop", "CP2_FedAvg_ModDrop_seed42", "CP3_Split100_FedAvg_ModDrop", "CP3_Split2025_FedAvg_ModDrop"),
    ]:
        sp_d = {}
        for sn, tg in (("Split42", t42), ("Split100", t100), ("Split2025", t2025)):
            jp = find_file(f"{tg}_test_summary.json")
            if jp:
                sp_d[sn] = json.loads(jp.read_text(encoding="utf-8"))
        if not sp_d:
            continue
        def _ms_s(k):
            vs = [float(v[k]) for v in sp_d.values() if k in v]
            return f"{statistics.mean(vs):.4f} +/- {statistics.stdev(vs):.4f}" if len(vs) > 1 else f"{vs[0]:.4f}"
        ms_rows.append({
            "Method": m_lbl, "Splits": len(sp_d),
            "Pres_Mean_3Split": _ms_s("Pooled_Pt_Present_Mean_Dice"),
            "Std_Mean_3Split": _ms_s("Pooled_Pt_Mean_Dice"),
            "MU_Pres_3Split": _ms_s("mu_glioma_post_Pres_Dice"),
            "RHUH_Pres_3Split": _ms_s("rhuh_gbm_Pres_Dice"),
        })
    write_csv(OUT / "table_multisplit_3fold_exact.csv", ms_rows)

    # 6. Audit Threshold 0.960 Sensitivity on MU-Glioma-Post Test Patients
    bp_json = find_file("cp1e_mu_borderline_0960_test_patients.json")
    if bp_json:
        border_pts = set(json.loads(bp_json.read_text(encoding="utf-8")).get("borderline_test_patients", []))
        sens_rows = []
        for lbl, tag in [("FedWeightedAvg", "CP2_FedWeightedAvg_seed42"), ("Fed_TIES_kr025", "CP2_FedTIES_kr025_seed42"), ("Fed_MSCR_Fixed_kr025", "CP2_FedMSCR_Fixed_kr025_seed42")]:
            cp = find_file(f"{tag}_test_per_case.csv")
            if not cp:
                continue
            pt = load_patient_level_metrics(cp)
            all_pres = float(np.nanmean([v["Present_Mean_Dice"] for v in pt.values()]))
            excl_pres = float(np.nanmean([v["Present_Mean_Dice"] for (s, p), v in pt.items() if not (s == "mu_glioma_post" and p in border_pts)]))
            sens_rows.append({
                "Method": lbl, "N_All_Pts": len(pt), "N_Borderline_MU_Excluded": len(border_pts),
                "Pres_Mean_All": round(all_pres, 4), "Pres_Mean_Excl_0960": round(excl_pres, 4),
                "Delta": round(excl_pres - all_pres, 4),
            })
        write_csv(OUT / "table_audit_0960_sensitivity.csv", sens_rows)
        print(f"[+] Wrote table_audit_0960_sensitivity.csv (excluded {len(border_pts)} borderline MU pts)")


if __name__ == "__main__":
    main()
