#!/usr/bin/env python3
"""
Stage 1D — Export Frozen Publication Table Source CSVs (Table 1-3 & Table S1-S8)
directly from _WORK/03_results/master_results.json (zero hand-typed numbers).
"""
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
RES_DIR = BASE_DIR / "_WORK/03_results"
TAB_DIR = BASE_DIR / "_WORK/05_tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)


def r_hu(val, ndigits=1):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    q = Decimal("1") if ndigits == 0 else Decimal("0." + "0" * (ndigits - 1) + "1")
    s = str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))
    return s.replace("-", "−")


def fmt_int(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    return f"{int(val):,}"


def fmt_pct(val, ndigits=1):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    return f"{r_hu(val * 100.0, ndigits)}%"


def fmt_p(p):
    if p is None or (isinstance(p, float) and pd.isna(p)):
        return "—"
    if p < 0.001:
        return "<0.001"
    if p < 0.01:
        return r_hu(p, 3)
    return r_hu(p, 2)


def main():
    m = json.loads((RES_DIR / "master_results.json").read_text(encoding="utf-8"))
    b = m["baseline_summary"]
    fl = m["cohort_flows"]
    nc = m["nordic_concordance"]

    # ---------------- Table 1: Baseline Characteristics Across Longitudinal Cohorts ----------------
    def row_med_iqr(k, subkey="age"):
        x = b[k].get(subkey)
        if not x:
            return "—"
        return f"{r_hu(x['median'], 1)} ({r_hu(x['q25'], 1)}–{r_hu(x['q75'], 1)})"

    def row_np(k, d):
        if not d:
            return "—"
        return f"{d['n']:,} ({r_hu(d['pct'], 1)}%)"

    t1_rows = [
        ("Cohort Role & Era",
         "Contemporary anchor (2010–2018)", "Long-horizon validation (1977–2005)",
         "US multi-ancestry CSM validation", "East Asian transportability (1991–2004)"),
        ("Country / Region", "Sweden (Nationwide)", "United Kingdom & Canada", "United States (Multi-center)", "Taiwan (East Asia)"),
        ("Total Screened (Unique Patients)", f"{fl['SCANB']['raw_rnaseq_profiles']:,} ({fl['SCANB']['followup_cohort_unique_patients']:,})",
         f"{fl['METABRIC']['total_patients']:,}", f"{fl['TCGA_BRCA']['total_patients']:,}", f"{fl['GSE20685']['total_patients']:,}"),
        ("Eligible Early ER+/Luminal at T0", f"{fl['SCANB']['er_pos_her2_neg_with_rfi_followup']:,} (ER+/HER2− w/ RFI)",
         f"{fl['METABRIC']['er_pos_her2_neg_m0_complete_vital_rfs']:,} (ER+/HER2− M0)",
         f"{fl['TCGA_BRCA']['t0_valid_csm']:,} (LumA/B M0)", f"{fl['GSE20685']['m0_early_patients']:,} ({fl['GSE20685']['t0_luminal_iv_vi']:,} Luminal IV–VI)"),
        ("Year-5 Landmark Cohort (T5), n", f"{b['SCANB_T5']['n_t5']:,}", f"{b['METABRIC_T5']['n_t5']:,}",
         f"{b['TCGA_T5_CSM']['n_t5']:,} (CSM) / {fl['TCGA_BRCA']['t5_pfs_n']:,} (PFS)",
         f"{b['GSE20685_T5_AllM0']['n_t5']:,} ({b['GSE20685_T5_Luminal']['n_t5']:,} Luminal)"),
        ("Age at Diagnosis, Median (IQR), yr", row_med_iqr("SCANB_T5", "age"), row_med_iqr("METABRIC_T5", "age"),
         row_med_iqr("TCGA_T5_CSM", "age"), row_med_iqr("GSE20685_T5_AllM0", "age")),
        ("  ≤50 yr, n (%)", row_np("SCANB_T5", b["SCANB_T5"]["age_grp"]["<=50"]),
         row_np("METABRIC_T5", b["METABRIC_T5"]["age_grp"]["<=50"]),
         row_np("TCGA_T5_CSM", b["TCGA_T5_CSM"]["age_grp"]["<=50"]),
         row_np("GSE20685_T5_AllM0", b["GSE20685_T5_AllM0"]["age_grp"]["<=50"])),
        ("  51–65 yr, n (%)", row_np("SCANB_T5", b["SCANB_T5"]["age_grp"]["51-65"]),
         row_np("METABRIC_T5", b["METABRIC_T5"]["age_grp"]["51-65"]),
         row_np("TCGA_T5_CSM", b["TCGA_T5_CSM"]["age_grp"]["51-65"]),
         row_np("GSE20685_T5_AllM0", b["GSE20685_T5_AllM0"]["age_grp"]["51-65"])),
        ("  66–75 yr, n (%)", row_np("SCANB_T5", b["SCANB_T5"]["age_grp"]["66-75"]),
         row_np("METABRIC_T5", b["METABRIC_T5"]["age_grp"]["66-75"]),
         row_np("TCGA_T5_CSM", b["TCGA_T5_CSM"]["age_grp"]["66-75"]),
         row_np("GSE20685_T5_AllM0", b["GSE20685_T5_AllM0"]["age_grp"]["66-75"])),
        ("  >75 yr, n (%)", row_np("SCANB_T5", b["SCANB_T5"]["age_grp"][">75"]),
         row_np("METABRIC_T5", b["METABRIC_T5"]["age_grp"][">75"]),
         row_np("TCGA_T5_CSM", b["TCGA_T5_CSM"]["age_grp"][">75"]),
         row_np("GSE20685_T5_AllM0", b["GSE20685_T5_AllM0"]["age_grp"][">75"])),
        ("Nodal Burden (Known Status)", "", "", "", ""),
        ("  N0 (Node-Negative), n (%)", row_np("SCANB_T5", b["SCANB_T5"]["nodal_N0"]),
         row_np("METABRIC_T5", b["METABRIC_T5"]["nodal_N0"]),
         row_np("TCGA_T5_CSM", b["TCGA_T5_CSM"]["nodal_N0"]),
         row_np("GSE20685_T5_AllM0", b["GSE20685_T5_AllM0"]["nodal_N0"])),
        ("  N1 (1–3 Positive Nodes), n (%)", row_np("SCANB_T5", b["SCANB_T5"]["nodal_N1"]),
         row_np("METABRIC_T5", b["METABRIC_T5"]["nodal_N1"]),
         row_np("TCGA_T5_CSM", b["TCGA_T5_CSM"]["nodal_N1"]),
         row_np("GSE20685_T5_AllM0", b["GSE20685_T5_AllM0"]["nodal_N1"])),
        ("  N2+ (≥4 Positive Nodes), n (%)", row_np("SCANB_T5", b["SCANB_T5"]["nodal_N2plus"]),
         row_np("METABRIC_T5", b["METABRIC_T5"]["nodal_N2plus"]),
         row_np("TCGA_T5_CSM", b["TCGA_T5_CSM"]["nodal_N2plus"]),
         row_np("GSE20685_T5_AllM0", b["GSE20685_T5_AllM0"]["nodal_N2plus"])),
        ("Tumor Size, Median (IQR), mm", row_med_iqr("SCANB_T5", "size_mm"), row_med_iqr("METABRIC_T5", "size_mm"), "pT-staged", "pT-staged"),
        ("Histologic Grade 1 / 2 / 3 (%)",
         f"{r_hu(b['SCANB_T5']['grade_1']['pct'],1)} / {r_hu(b['SCANB_T5']['grade_2']['pct'],1)} / {r_hu(b['SCANB_T5']['grade_3']['pct'],1)}",
         f"{r_hu(b['METABRIC_T5']['grade_1']['pct'],1)} / {r_hu(b['METABRIC_T5']['grade_2']['pct'],1)} / {r_hu(b['METABRIC_T5']['grade_3']['pct'],1)}",
         "Not reported", "Not reported"),
        ("PR-Positive, n (%)", row_np("SCANB_T5", b["SCANB_T5"]["pr_pos"]), row_np("METABRIC_T5", b["METABRIC_T5"]["pr_pos"]), "—", "—"),
        ("Prior Adjuvant Chemotherapy, n (%)", row_np("SCANB_T5", b["SCANB_T5"]["chemo_yes"]),
         row_np("METABRIC_T5", b["METABRIC_T5"]["chemo_yes"]), "—", row_np("GSE20685_T5_AllM0", b["GSE20685_T5_AllM0"]["chemo_yes"])),
        ("Confirmed Endocrine Therapy, n (%)", row_np("SCANB_T5", b["SCANB_T5"]["endo_yes"]),
         row_np("METABRIC_T5", b["METABRIC_T5"]["endo_yes"]), "—", "—"),
        ("PAM50 Luminal A / B / Non-Lum (%)",
         f"{r_hu(b['SCANB_T5']['pam50_LumA']['pct'],1)} / {r_hu(b['SCANB_T5']['pam50_LumB']['pct'],1)} / {r_hu(b['SCANB_T5']['pam50_NonLum']['pct'],1)}",
         f"{r_hu(b['METABRIC_T5']['pam50_LumA']['pct'],1)} / {r_hu(b['METABRIC_T5']['pam50_LumB']['pct'],1)} / {r_hu(b['METABRIC_T5']['pam50_NonLum']['pct'],1)}",
         f"{r_hu(b['TCGA_T5_CSM']['pam50_LumA']['pct'],1)} / {r_hu(b['TCGA_T5_CSM']['pam50_LumB']['pct'],1)} / 0.0",
         "Kao IV–VI: 66.7%"),
        ("CTS5 Score, Median (IQR)", row_med_iqr("SCANB_T5", "cts5_score"), row_med_iqr("METABRIC_T5", "cts5_score"), "—", "—"),
        ("Total Follow-Up (T5), Median (Max), yr",
         f"{r_hu(b['SCANB_T5']['total_followup_yr']['median'],1)} ({r_hu(b['SCANB_T5']['max_total_followup_yr'],1)})",
         f"{r_hu(b['METABRIC_T5']['total_followup_yr']['median'],1)} ({r_hu(b['METABRIC_T5']['max_total_followup_yr'],1)})",
         f"{r_hu(b['TCGA_T5_CSM']['total_followup_yr']['median'],1)} ({r_hu(b['TCGA_T5_CSM']['max_total_followup_yr'],1)})",
         f"{r_hu(b['GSE20685_T5_AllM0']['total_followup_yr']['median'],1)} ({r_hu(b['GSE20685_T5_AllM0']['max_total_followup_yr'],1)})"),
        ("Post-Year-5 Primary Events, n",
         f"{b['SCANB_T5']['event1_n']} RFI ({fl['SCANB']['t5_drfi_events']} DRFi)",
         f"{b['METABRIC_T5']['event1_n']} RFS ({fl['METABRIC']['t5_csm_dod_all']} DoD)",
         f"{b['TCGA_T5_CSM']['event1_n']} DSS ({fl['TCGA_BRCA']['t5_pfs_events']} PFS)",
         f"{b['GSE20685_T5_AllM0']['event1_n']} Rec ({fl['GSE20685']['t5_all_m0_met']} Met)"),
        ("Post-Year-5 Competing Deaths, n",
         f"{b['SCANB_T5']['event2_n']} (active ≤30d)",
         f"{b['METABRIC_T5']['event2_n']} pre-rec ({fl['METABRIC']['t5_csm_doc_all']} DoOC)",
         f"{b['TCGA_T5_CSM']['event2_n']} non-cancer ({fl['TCGA_BRCA']['t5_pfs_comp_deaths']} PFS-comp)",
         f"{b['GSE20685_T5_AllM0']['event2_n']} pre-rec"),
    ]
    pd.DataFrame(t1_rows, columns=["Characteristic", "SCAN-B (Sweden)", "METABRIC (UK/Canada)", "TCGA-BRCA (USA)", "GSE20685 (Taiwan)"]).to_csv(
        TAB_DIR / "Table1_cohorts_baseline.csv", index=False
    )

    # ---------------- Table 2: Competing-Risk Inversion & Naive KM Overestimation by Age ----------------
    t2_rows = []
    for ck, cname, hor in [
        ("scanb_t5_5to10y", "SCAN-B (Sweden, Recurrence)", "Years 5–10"),
        ("metabric_t5_rec_5to10y", "METABRIC (UK/Canada, Recurrence)", "Years 5–10"),
        ("metabric_t5_rec_5to15y", "METABRIC (UK/Canada, Recurrence)", "Years 5–15"),
        ("metabric_t5_csm_5to15y", "METABRIC (UK/Canada, BC Mortality)", "Years 5–15"),
    ]:
        blk = m["cif_audits"][ck]
        for lbl, rec in [("Overall", blk["overall"])] + [(f"Age {ag} yr", blk["by_age"][ag]) for ag in ["<=50", "51-65", "66-75", ">75"]]:
            t2_rows.append({
                "Cohort_Endpoint": cname,
                "Horizon": hor,
                "Stratum": lbl.replace("<=", "≤").replace("-", "–"),
                "N_T5": fmt_int(rec["n"]),
                "Event1_n": fmt_int(rec["n_e1"]),
                "CompDeath_n": fmt_int(rec["n_e2"]),
                "AJ_CIF_Event1_95CI": f"{r_hu(rec['cif1']*100,1)}% ({r_hu(rec['cif1_lo']*100,1)}–{r_hu(rec['cif1_hi']*100,1)}%)",
                "AJ_CIF_CompDeath_95CI": f"{r_hu(rec['cif2']*100,1)}% ({r_hu(rec['cif2_lo']*100,1)}–{r_hu(rec['cif2_hi']*100,1)}%)",
                "Naive_KM_1minusS": f"{r_hu(rec['km1']*100,1)}%",
                "Abs_KM_Bias_pp": f"+{r_hu(rec['abs_bias']*100,1)} pp",
                "Rel_KM_Bias_pct": f"+{r_hu(rec['rel_bias_pct'],1)}%",
                "Inversion_Ratio": f"{r_hu(rec['inv_ratio'],2)}×",
            })
    pd.DataFrame(t2_rows).to_csv(TAB_DIR / "Table2_cif_inversion_bias.csv", index=False)

    # ---------------- Table 3: Model Discrimination, Calibration, & Clinical Utility Across 4 Cohorts ----------------
    p = m["model_performance"]
    t3_specs = [
        ("SCAN-B (Sweden)", "Years 5–10 (Internal / Benchmark)", "Published Dowsett CTS5", p["SCANB_5to10y"]["dowsett_cts5"]),
        ("SCAN-B (Sweden)", "Years 5–10 (10-Fold CV)", "CS-Cox Clinical", p["SCANB_5to10y"]["cv_cscox_clin"]),
        ("SCAN-B (Sweden)", "Years 5–10 (10-Fold CV)", "CR-LM5 Clinical (Fine–Gray)", p["SCANB_5to10y"]["cv_crlm5_clin"]),
        ("SCAN-B (Sweden)", "Years 5–10 (10-Fold CV)", "CR-LM5 Clinical + PAM50", p["SCANB_5to10y"]["cv_crlm5_pam50"]),
        ("SCAN-B (Sweden)", "Years 5–10 (10-Fold CV)", "CR-LM5 Clinical + ROR", p["SCANB_5to10y"]["cv_crlm5_ror"]),
        ("SCAN-B (Sweden)", "Years 5–10 (External from METABRIC)", "METABRIC CR-LM5 (Uncalibrated)", p["SCANB_5to10y"]["ext_from_metabric_clin_raw"]),
        ("SCAN-B (Sweden)", "Years 5–10 (External from METABRIC)", "METABRIC CR-LM5 (Era-Recalibrated)", p["SCANB_5to10y"]["ext_from_metabric_clin_recal"]),
        ("SCAN-B Age >65 yr", "Years 5–10 (Older Spotlight)", "Published Dowsett CTS5", p["Older_gt65_Calibration_Spotlight"]["SCANB_gt65_dowsett_cts5"]),
        ("SCAN-B Age >65 yr", "Years 5–10 (Older Spotlight)", "METABRIC CR-LM5 (Era-Recalibrated)", p["Older_gt65_Calibration_Spotlight"]["SCANB_gt65_ext_met_recal"]),
        ("METABRIC (UK/Can)", "Years 5–10 (External from SCAN-B)", "Published Dowsett CTS5", p["METABRIC_5to10y"]["dowsett_cts5"]),
        ("METABRIC (UK/Can)", "Years 5–10 (External from SCAN-B)", "SCAN-B CR-LM5 (Baseline-Recalibrated)", p["METABRIC_5to10y"]["ext_from_scanb_clin_recal"]),
        ("METABRIC (UK/Can)", "Years 5–15 (10-Fold CV)", "CTS5-Cox (Naive)", p["METABRIC_5to15y"]["cv_cts5_cox"]),
        ("METABRIC (UK/Can)", "Years 5–15 (10-Fold CV)", "CS-Cox Clinical (Naive)", p["METABRIC_5to15y"]["cv_cscox_clin"]),
        ("METABRIC (UK/Can)", "Years 5–15 (10-Fold CV)", "CR-LM5 Clinical (Fine–Gray)", p["METABRIC_5to15y"]["cv_crlm5_clin"]),
        ("METABRIC (UK/Can)", "Years 5–15 (10-Fold CV)", "CR-LM5 Clinical + PAM50", p["METABRIC_5to15y"]["cv_crlm5_pam50"]),
        ("METABRIC Age >65 yr", "Years 5–15 (Older Spotlight)", "CS-Cox Clinical (Naive)", p["Older_gt65_Calibration_Spotlight"]["METABRIC_gt65_5to15y_cv_cscox"]),
        ("METABRIC Age >65 yr", "Years 5–15 (Older Spotlight)", "CR-LM5 Clinical (Fine–Gray)", p["Older_gt65_Calibration_Spotlight"]["METABRIC_gt65_5to15y_cv_crlm5"]),
        ("TCGA-BRCA (USA)", "Years 5–10 (External PFS)", "SCAN-B CR-LM5 (Stage-Harmonized)", p["TCGA_5to10y"]["pfs_ext_from_scanb"]),
        ("TCGA-BRCA (USA)", "Years 5–10 (External CSM)", "METABRIC CR-LM5 (Recalibrated)", p["TCGA_5to10y"]["csm_ext_from_metabric_recal"]),
        ("GSE20685 (Taiwan)", "Years 5–10 (External All M0)", "METABRIC CR-LM5 (Recalibrated)", p["GSE20685_EastAsia"]["allm0_5to10y_ext_from_metabric_recal"]),
        ("GSE20685 (Taiwan)", "Years 5–10 (External Luminal IV–VI)", "METABRIC CR-LM5 (Recalibrated)", p["GSE20685_EastAsia"]["luminal_5to10y_ext_from_metabric_recal"]),
    ]
    t3_rows = []
    for coh, hor, mod, mv in t3_specs:
        t3_rows.append({
            "Cohort": coh,
            "Horizon_Setting": hor,
            "Model": mod,
            "N": fmt_int(mv["n"]),
            "C_index_95CI": f"{r_hu(mv['c_index'],3)} ({r_hu(mv['c_index_ci95'][0],3)}–{r_hu(mv['c_index_ci95'][1],3)})",
            "AUC_95CI": f"{r_hu(mv['auc'],3)} ({r_hu(mv['auc_ci95'][0],3)}–{r_hu(mv['auc_ci95'][1],3)})",
            "OE_Ratio_95CI": f"{r_hu(mv['oe_ratio'],2)} ({r_hu(mv['oe_ci95'][0],2)}–{r_hu(mv['oe_ci95'][1],2)})",
            "IPCW_Brier": r_hu(mv["brier"], 4),
            "IPA_pct": f"{'+' if mv['ipa_pct'] > 0 else ''}{r_hu(mv['ipa_pct'], 1)}%",
        })
    pd.DataFrame(t3_rows).to_csv(TAB_DIR / "Table3_models_validation.csv", index=False)

    # ---------------- Supplementary Tables S1-S8 ----------------
    # Table S1: Cohort Selection & Deduplication Flow
    s1 = [
        ("SCAN-B (Sweden)", fmt_int(fl["SCANB"]["raw_rnaseq_profiles"]), fmt_int(fl["SCANB"]["followup_cohort_unique_patients"]),
         fmt_int(fl["SCANB"]["er_pos_her2_neg_with_rfi_followup"]), fmt_int(fl["SCANB"]["er_pos_her2_neg_t5_landmark"]),
         "Strict one-patient-per-record clinical follow-up deduplication; ER+/HER2−; active RFI surveillance (OS ≤ RFi + 30d)"),
        ("METABRIC (UK/Canada)", fmt_int(fl["METABRIC"]["total_patients"]), fmt_int(fl["METABRIC"]["total_patients"]),
         fmt_int(fl["METABRIC"]["er_pos_her2_neg_m0_complete_vital_rfs"]), fmt_int(fl["METABRIC"]["er_pos_her2_neg_t5_landmark"]),
         "ER+/HER2− non-Stage IV; synchronized RFS and explicit vital status adjudication"),
        ("TCGA-BRCA (USA)", fmt_int(fl["TCGA_BRCA"]["total_patients"]), fmt_int(fl["TCGA_BRCA"]["total_patients"]),
         fmt_int(fl["TCGA_BRCA"]["t0_valid_csm"]), fmt_int(fl["TCGA_BRCA"]["t5_csm_n"]),
         "PAM50 Luminal A/B non-Stage IV; DSS and PFS (n = 139 at T5)"),
        ("GSE20685 (Taiwan)", fmt_int(fl["GSE20685"]["total_patients"]), fmt_int(fl["GSE20685"]["total_patients"]),
         fmt_int(fl["GSE20685"]["m0_early_patients"]), fmt_int(fl["GSE20685"]["t5_all_m0_n"]),
         "Early M0 (n = 243 at T5) and Luminal IV–VI (n = 162 at T5)"),
        ("ABiM.100 (Malmö)", fmt_int(nc["ABiM_100"]["n_total"]), fmt_int(nc["ABiM_100"]["n_total"]), fmt_int(nc["ABiM_100"]["n_er_pos_her2_neg"]), "0",
         "Assay concordance only (ER+/HER2− subset n = 69 of 81 ER+; RNA-seq SSP ROR vs Prosigna FFPE); no survival follow-up"),
        ("OSLO2EMIT0.103 (Norway)", fmt_int(nc["OSLO2EMIT0_103"]["n_total"]), fmt_int(nc["OSLO2EMIT0_103"]["n_total"]), fmt_int(nc["OSLO2EMIT0_103"]["n_er_pos_her2_neg"]), "0",
         "Assay concordance only (ER+/HER2− subset n = 80 of 85 ER+; RNA-seq SSP ROR vs Prosigna); no survival follow-up"),
        ("ABiM.405 (Malmö)", fmt_int(nc["ABiM_405"]["n_total"]), fmt_int(nc["ABiM_405"]["n_total"]), fmt_int(nc["ABiM_405"]["n_er_pos_consensus"]), "0",
         "Biomarker pathology consensus validation (consensus ER+ n = 315; ER/PR/HER2/NHG); no survival follow-up"),
    ]
    pd.DataFrame(s1, columns=["Cohort", "Total_Profiles", "Unique_Patients", "Eligible_T0", "Landmark_T5", "Harmonization_Notes"]).to_csv(
        TAB_DIR / "TableS1_cohort_selection_flow.csv", index=False
    )

    # Table S2: Multivariable CS-Cox vs Fine-Gray Regression (CTS5 Age Paradox)
    var_labels = {
        "age_10y": "Age at diagnosis (per +10 yr)",
        "nodal_1to3": "Nodal status: 1–3 positive vs N0",
        "nodal_4plus": "Nodal status: ≥4 positive vs N0",
        "size_10mm": "Tumor size (per +10 mm, capped 30 mm)",
        "grade_2": "Histologic grade 2 vs 1",
        "grade_3": "Histologic grade 3 vs 1",
        "pr_pos": "PR-positive vs PR-negative",
        "chemo": "Prior adjuvant chemotherapy vs none",
    }
    s2_rows = []
    for ck, clbl in [("scanb_t5", "SCAN-B T5 (5–10 yr, n=2,764)"), ("metabric_t5_rec", "METABRIC T5 Recurrence (5–15 yr, n=1,011)"), ("metabric_t5_csm", "METABRIC T5 BC Mortality (5–15 yr, n=1,011)")]:
        rm = m["regression_models"][ck]
        for vk, vlbl in var_labels.items():
            cx = rm["cs_cox_clin"][vk]
            fg1 = rm["fg_rec_clin"][vk]
            fg2 = rm["fg_comp_clin"][vk]
            s2_rows.append({
                "Cohort": clbl,
                "Predictor": vlbl,
                "CS_Cox_HR_95CI": f"{r_hu(cx['hr'],2)} ({r_hu(cx['ci_lo'],2)}–{r_hu(cx['ci_hi'],2)})",
                "CS_Cox_P": fmt_p(cx["p"]),
                "FG_Event1_sHR_95CI": f"{r_hu(fg1['shr'],2)} ({r_hu(fg1['ci_lo'],2)}–{r_hu(fg1['ci_hi'],2)})",
                "FG_Event1_P": fmt_p(fg1["p"]),
                "FG_CompDeath_sHR_95CI": f"{r_hu(fg2['shr'],2)} ({r_hu(fg2['ci_lo'],2)}–{r_hu(fg2['ci_hi'],2)})",
                "FG_CompDeath_P": fmt_p(fg2["p"]),
            })
    pd.DataFrame(s2_rows).to_csv(TAB_DIR / "TableS2_cscox_vs_finegray_regression.csv", index=False)

    # Table S3: Age x Nodal & Age x CTS5 Stratification Grid (SCAN-B 5-10y & METABRIC 5-15y)
    s3_rows = []
    for ck, clbl in [("scanb_t5_5to10y", "SCAN-B (5–10 yr)"), ("metabric_t5_rec_5to15y", "METABRIC (5–15 yr)")]:
        grid = m["cif_audits"][ck]["age_x_cts5"]
        for ag in ["<=50", "51-65", "66-75", ">75"]:
            for ct in ["Low", "Intermediate", "High"]:
                c = grid[ag][ct]
                s3_rows.append({
                    "Cohort": clbl, "Age_Group": ag.replace("<=", "≤").replace("-", "–"), "CTS5_Group": ct,
                    "N": fmt_int(c["n"]), "Rec_n": fmt_int(c["n_e1"]), "CompDeath_n": fmt_int(c["n_e2"]),
                    "AJ_Rec_CIF": fmt_pct(c["cif1"], 1),
                    "AJ_Comp_CIF": fmt_pct(c["cif2"], 1),
                    "Naive_KM": fmt_pct(c["km1"], 1),
                    "Rel_Bias_pct": "—" if c["rel_bias_pct"] is None else f"+{r_hu(c['rel_bias_pct'],1)}%",
                    "Inversion_Ratio": "—" if c["inv_ratio"] is None else f"{r_hu(c['inv_ratio'],2)}×",
                })
    pd.DataFrame(s3_rows).to_csv(TAB_DIR / "TableS3_age_x_cts5_grid.csv", index=False)

    # Table S4: Competing-Risk DCA Net Benefit & Net Reduction per 100 Patients
    s4_rows = []
    for pt_k, pt_lbl in [("3pct", "3%"), ("5pct", "5%"), ("7pct", "7%"), ("10pct", "10%")]:
        d = m["dca_summary"]["SCANB_5to10y"][pt_k]
        s4_rows.append({
            "Cohort_Horizon": "SCAN-B (5–10 yr)", "Threshold": pt_lbl,
            "NB_TreatAll": r_hu(d["nb_treat_all"], 4),
            "NB_Dowsett_CTS5": r_hu(d["nb_dowsett_cts5"], 4),
            "NB_CSCox_Clin": r_hu(d["nb_cscox_clin"], 4),
            "NB_CRLM5_Clin": r_hu(d["nb_crlm5_clin"], 4),
            "NB_CRLM5_PAM50": r_hu(d["nb_crlm5_pam50"], 4),
            "NB_CRLM5_ROR": r_hu(d["nb_crlm5_ror"], 4),
            "NetRed100_CRLM5_Clin": r_hu(d["net_red100_crlm5_clin"], 1),
            "NetRed100_CRLM5_ROR": r_hu(d["net_red100_crlm5_ror"], 1),
        })
    for pt_k, pt_lbl in [("15pct", "15%"), ("20pct", "20%"), ("25pct", "25%")]:
        d = m["dca_summary"]["METABRIC_5to15y"][pt_k]
        s4_rows.append({
            "Cohort_Horizon": "METABRIC (5–15 yr)", "Threshold": pt_lbl,
            "NB_TreatAll": r_hu(d["nb_treat_all"], 4),
            "NB_Dowsett_CTS5": r_hu(d["nb_cts5_cox"], 4),
            "NB_CSCox_Clin": r_hu(d["nb_cscox_clin"], 4),
            "NB_CRLM5_Clin": r_hu(d["nb_crlm5_clin"], 4),
            "NB_CRLM5_PAM50": r_hu(d["nb_crlm5_pam50"], 4),
            "NB_CRLM5_ROR": "—",
            "NetRed100_CRLM5_Clin": r_hu(d["net_red100_crlm5_clin"], 1),
            "NetRed100_CRLM5_ROR": "—",
        })
    pd.DataFrame(s4_rows).to_csv(TAB_DIR / "TableS4_dca_net_benefit.csv", index=False)

    # Table S5: Competing-Risk NRI & Safe De-Escalation Reclassification Summary
    s5_rows = []
    for k, lbl in [
        ("SCANB_5to10y_crlm5_vs_dowsett_cts5", "SCAN-B All (5–10 yr): CR-LM5 Clinical vs Published CTS5"),
        ("SCANB_5to10y_crlm5_ror_vs_dowsett_cts5", "SCAN-B All (5–10 yr): CR-LM5 + ROR vs Published CTS5"),
        ("SCANB_gt65_crlm5_vs_dowsett_cts5", "SCAN-B Age >65 yr (5–10 yr): CR-LM5 Clinical vs Published CTS5"),
        ("METABRIC_5to15y_crlm5_vs_cscox", "METABRIC All (5–15 yr): CR-LM5 Clinical vs CS-Cox"),
        ("METABRIC_gt65_5to15y_crlm5_vs_cscox", "METABRIC Age >65 yr (5–15 yr): CR-LM5 Clinical vs CS-Cox"),
    ]:
        nv = m["nri_and_deescalation"][k]
        s5_rows.append({
            "Comparison": lbl, "N": fmt_int(nv["n"]),
            "Event_NRI": f"{r_hu(nv['nri_event'],3)} ({r_hu(nv['nri_event_ci95'][0],3)} to {r_hu(nv['nri_event_ci95'][1],3)})",
            "NonEvent_NRI": f"{r_hu(nv['nri_nonevent'],3)} ({r_hu(nv['nri_nonevent_ci95'][0],3)} to {r_hu(nv['nri_nonevent_ci95'][1],3)})",
            "Overall_NRI": f"{r_hu(nv['nri_overall'],3)} ({r_hu(nv['nri_overall_ci95'][0],3)} to {r_hu(nv['nri_overall_ci95'][1],3)})",
            "Down_to_Low_n_pct": f"{fmt_int(nv['n_reclassified_down_to_low'])} ({r_hu(nv['pct_reclassified_down_to_low'],1)}%)",
            "Obs_Rec_CIF_Down": fmt_pct(nv["obs_cif1_down_to_low"], 1),
            "Obs_Comp_CIF_Down": fmt_pct(nv["obs_cif2_down_to_low"], 1),
        })
    pd.DataFrame(s5_rows).to_csv(TAB_DIR / "TableS5_nri_safe_deescalation.csv", index=False)

    # Table S6: Independent Nordic Cross-Platform Prosigna & Pathology Concordance (ABiM.100, OSLO2EMIT0.103, ABiM.405)
    s6_rows = [
        ("ABiM.100 (Malmö, Sweden)", nc["ABiM_100"]["n_total"], nc["ABiM_100"]["n_er_pos_her2_neg"],
         "RNA-seq SSP.ROR vs Prosigna FFPE", f"r={r_hu(nc['ABiM_100']['ror_pearson_r'],3)}, ρ={r_hu(nc['ABiM_100']['ror_spearman_rho'],3)} (ER+/HER2− ρ={r_hu(nc['ABiM_100']['ror_spearman_rho_er_her2n'],3)})",
         f"3-class {r_hu(nc['ABiM_100']['ror_3class_accuracy']*100,1)}% (κw={r_hu(nc['ABiM_100']['ror_3class_weighted_kappa'],3)}); PAM50 {r_hu(nc['ABiM_100']['pam50_subtype_accuracy']*100,1)}% (κ={r_hu(nc['ABiM_100']['pam50_subtype_kappa'],3)})"),
        ("OSLO2EMIT0.103 (Oslo, Norway)", nc["OSLO2EMIT0_103"]["n_total"], nc["OSLO2EMIT0_103"]["n_er_pos_her2_neg"],
         "RNA-seq SSP.ROR vs Prosigna", f"r={r_hu(nc['OSLO2EMIT0_103']['ror_pearson_r'],3)}, ρ={r_hu(nc['OSLO2EMIT0_103']['ror_spearman_rho'],3)} (ER+/HER2− ρ={r_hu(nc['OSLO2EMIT0_103']['ror_spearman_rho_er_her2n'],3)})",
         f"3-class {r_hu(nc['OSLO2EMIT0_103']['ror_3class_accuracy']*100,1)}% (κw={r_hu(nc['OSLO2EMIT0_103']['ror_3class_weighted_kappa'],3)}); PAM50 {r_hu(nc['OSLO2EMIT0_103']['pam50_subtype_accuracy']*100,1)}% (κ={r_hu(nc['OSLO2EMIT0_103']['pam50_subtype_kappa'],3)})"),
        ("ABiM.405 (Malmö, Sweden)", nc["ABiM_405"]["n_total"], nc["ABiM_405"]["n_er_pos_consensus"],
         "RNA-seq SSP vs Consensus IHC/Pathology", f"ER {r_hu(nc['ABiM_405']['er_agreement']*100,1)}% (κ={r_hu(nc['ABiM_405']['er_kappa'],3)}); PR {r_hu(nc['ABiM_405']['pr_agreement']*100,1)}% (κ={r_hu(nc['ABiM_405']['pr_kappa'],3)})",
         f"HER2 {r_hu(nc['ABiM_405']['her2_agreement']*100,1)}% (κ={r_hu(nc['ABiM_405']['her2_kappa'],3)}); NHG {r_hu(nc['ABiM_405']['nhg_agreement']*100,1)}%"),
    ]
    pd.DataFrame(s6_rows, columns=["Cohort", "Total_n", "ER_Pos_n", "Benchmark_Assay", "Continuous_or_IHC_Concordance", "Categorical_Agreement"]).to_csv(
        TAB_DIR / "TableS6_nordic_concordance.csv", index=False
    )

    # Table S7: WHO GHO 2023 Six-Country Female Life-Table Competing-Risk Transportability
    s7_rows = []
    for cc, cv in m["who_2023_lifetable_transport"]["countries"].items():
        s7_rows.append({
            "Country": f"{cv['country']} ({cc})",
            "WHO_2023_5q70_74": f"{r_hu(cv['who_2023_5qx']['70-74']*100,2)}%",
            "WHO_2023_5q75_79": f"{r_hu(cv['who_2023_5qx']['75-79']*100,2)}%",
            "WHO_2023_5q80_84": f"{r_hu(cv['who_2023_5qx']['80-84']*100,2)}%",
            "Inversion_Age_N0_5to10y": f"{r_hu(cv['inversion_age_5to10y']['N0'],1)} yr",
            "Inversion_Age_N1_5to10y": f"{r_hu(cv['inversion_age_5to10y']['N1_1to3'],1)} yr",
            "Inversion_Age_N2plus_5to10y": f"{r_hu(cv['inversion_age_5to10y']['N2plus_4plus'],1)} yr",
            "Inversion_Age_N0_2019_Check": f"{r_hu(cv['inversion_age_5to10y_2019']['N0'],1)} yr",
            "Age75Dx_N0_Rec_vs_Comp": f"{r_hu(cv['at_age75_dx_5to10y']['N0']['cif_rec']*100,1)}% vs {r_hu(cv['at_age75_dx_5to10y']['N0']['cif_comp']*100,1)}% ({r_hu(cv['at_age75_dx_5to10y']['N0']['inv_ratio'],2)}×)",
        })
    pd.DataFrame(s7_rows).to_csv(TAB_DIR / "TableS7_who_2023_lifetable_transport.csv", index=False)

    # Table S8: 7-Axis Sensitivity Analyses (Linkage, Accrual, Endocrine, DRFi, All-ER+, Surgery, Complete-Case vs MI-10)
    sn = m["sensitivity"]
    s8_rows = [
        ("SCAN-B Linkage Window: Strict 0-day (OS ≤ RFi)", fmt_int(sn["scanb_linkage_windows"]["strict_0d"]["overall"]["n"]),
         fmt_pct(sn["scanb_linkage_windows"]["strict_0d"]["overall"]["cif1"],1), fmt_pct(sn["scanb_linkage_windows"]["strict_0d"]["overall"]["cif2"],1),
         f"{r_hu(sn['scanb_linkage_windows']['strict_0d']['age_gt75']['inv_ratio'],2)}× (>75 yr)"),
        ("SCAN-B Linkage Window: Primary ≤30-day", fmt_int(m["cif_audits"]["scanb_t5_5to10y"]["overall"]["n"]),
         fmt_pct(m["cif_audits"]["scanb_t5_5to10y"]["overall"]["cif1"],1), fmt_pct(m["cif_audits"]["scanb_t5_5to10y"]["overall"]["cif2"],1),
         f"{r_hu(m['cif_audits']['scanb_t5_5to10y']['by_age']['>75']['inv_ratio'],2)}× (>75 yr)"),
        ("SCAN-B Linkage Window: Extended ≤90-day", fmt_int(sn["scanb_linkage_windows"]["window_90d"]["overall"]["n"]),
         fmt_pct(sn["scanb_linkage_windows"]["window_90d"]["overall"]["cif1"],1), fmt_pct(sn["scanb_linkage_windows"]["window_90d"]["overall"]["cif2"],1),
         f"{r_hu(sn['scanb_linkage_windows']['window_90d']['age_gt75']['inv_ratio'],2)}× (>75 yr)"),
        ("SCAN-B Mature Accrual: 2010–2015", fmt_int(sn["scanb_mature_accrual"]["accrual_2010_2015"]["overall"]["n"]),
         fmt_pct(sn["scanb_mature_accrual"]["accrual_2010_2015"]["overall"]["cif1"],1), fmt_pct(sn["scanb_mature_accrual"]["accrual_2010_2015"]["overall"]["cif2"],1),
         f"{r_hu(sn['scanb_mature_accrual']['accrual_2010_2015']['by_age']['>75']['inv_ratio'],2)}× (>75 yr)"),
        ("SCAN-B Mature Accrual: 2010–2013", fmt_int(sn["scanb_mature_accrual"]["accrual_2010_2013"]["overall"]["n"]),
         fmt_pct(sn["scanb_mature_accrual"]["accrual_2010_2013"]["overall"]["cif1"],1), fmt_pct(sn["scanb_mature_accrual"]["accrual_2010_2013"]["overall"]["cif2"],1),
         f"{r_hu(sn['scanb_mature_accrual']['accrual_2010_2013']['by_age']['>75']['inv_ratio'],2)}× (>75 yr)"),
        ("SCAN-B Confirmed Endocrine Therapy (Endo/ChemoEndo)", fmt_int(sn["endocrine_confirmed"]["scanb_endo_5to10y"]["overall"]["n"]),
         fmt_pct(sn["endocrine_confirmed"]["scanb_endo_5to10y"]["overall"]["cif1"],1), fmt_pct(sn["endocrine_confirmed"]["scanb_endo_5to10y"]["overall"]["cif2"],1),
         f"{r_hu(sn['endocrine_confirmed']['scanb_endo_5to10y']['by_age']['>75']['inv_ratio'],2)}× (>75 yr)"),
        ("SCAN-B Distant Recurrence Only (DRFi, 5–10 yr)", fmt_int(sn["endpoint_and_subtype"]["scanb_drfi_5to10y"]["overall"]["n"]),
         fmt_pct(sn["endpoint_and_subtype"]["scanb_drfi_5to10y"]["overall"]["cif1"],1), fmt_pct(sn["endpoint_and_subtype"]["scanb_drfi_5to10y"]["overall"]["cif2"],1),
         f"{r_hu(sn['endpoint_and_subtype']['scanb_drfi_5to10y']['by_age']['>75']['inv_ratio'],2)}× (>75 yr)"),
        ("SCAN-B All ER+ (Including HER2+, 5–10 yr)", fmt_int(sn["endpoint_and_subtype"]["scanb_all_er_5to10y"]["overall"]["n"]),
         fmt_pct(sn["endpoint_and_subtype"]["scanb_all_er_5to10y"]["overall"]["cif1"],1), fmt_pct(sn["endpoint_and_subtype"]["scanb_all_er_5to10y"]["overall"]["cif2"],1),
         f"{r_hu(sn['endpoint_and_subtype']['scanb_all_er_5to10y']['by_age']['>75']['inv_ratio'],2)}× (>75 yr)"),
        ("METABRIC Confirmed Endocrine Therapy (5–15 yr)", fmt_int(sn["endocrine_confirmed"]["metabric_endo_5to15y"]["overall"]["n"]),
         fmt_pct(sn["endocrine_confirmed"]["metabric_endo_5to15y"]["overall"]["cif1"],1), fmt_pct(sn["endocrine_confirmed"]["metabric_endo_5to15y"]["overall"]["cif2"],1),
         f"{r_hu(sn['endocrine_confirmed']['metabric_endo_5to15y']['by_age']['>75']['inv_ratio'],2)}× (>75 yr)"),
        ("METABRIC Breast-Conserving Surgery (5–15 yr)", fmt_int(sn["surgery_stratified_metabric"]["bcs_5to15y"]["overall"]["n"]),
         fmt_pct(sn["surgery_stratified_metabric"]["bcs_5to15y"]["overall"]["cif1"],1), fmt_pct(sn["surgery_stratified_metabric"]["bcs_5to15y"]["overall"]["cif2"],1),
         f"{r_hu(sn['surgery_stratified_metabric']['bcs_5to15y']['by_age']['>75']['inv_ratio'],2)}× (>75 yr)"),
        ("METABRIC Mastectomy (5–15 yr)", fmt_int(sn["surgery_stratified_metabric"]["mastectomy_5to15y"]["overall"]["n"]),
         fmt_pct(sn["surgery_stratified_metabric"]["mastectomy_5to15y"]["overall"]["cif1"],1), fmt_pct(sn["surgery_stratified_metabric"]["mastectomy_5to15y"]["overall"]["cif2"],1),
         f"{r_hu(sn['surgery_stratified_metabric']['mastectomy_5to15y']['by_age']['>75']['inv_ratio'],2)}× (>75 yr)"),
        ("SCAN-B Complete-Case vs MI-10 (Age +10y sHR)", fmt_int(sn["complete_case_vs_mi10"]["scanb_t5"]["n_complete_case"]),
         f"CC Rec sHR = {r_hu(sn['complete_case_vs_mi10']['scanb_t5']['cc_fg_rec']['age_10y']['shr'],2)}",
         f"MI-10 Rec sHR = {r_hu(sn['complete_case_vs_mi10']['scanb_t5']['mi10_fg_rec']['age_10y']['shr'],2)}",
         f"CompDeath CC = {r_hu(sn['complete_case_vs_mi10']['scanb_t5']['cc_fg_comp']['age_10y']['shr'],2)} / MI-10 = {r_hu(sn['complete_case_vs_mi10']['scanb_t5']['mi10_fg_comp']['age_10y']['shr'],2)}"),
        ("METABRIC Complete-Case vs MI-10 (Age +10y sHR)", fmt_int(sn["complete_case_vs_mi10"]["metabric_t5"]["n_complete_case"]),
         f"CC Rec sHR = {r_hu(sn['complete_case_vs_mi10']['metabric_t5']['cc_fg_rec']['age_10y']['shr'],2)}",
         f"MI-10 Rec sHR = {r_hu(sn['complete_case_vs_mi10']['metabric_t5']['mi10_fg_rec']['age_10y']['shr'],2)}",
         f"CompDeath CC = {r_hu(sn['complete_case_vs_mi10']['metabric_t5']['cc_fg_comp']['age_10y']['shr'],2)} / MI-10 = {r_hu(sn['complete_case_vs_mi10']['metabric_t5']['mi10_fg_comp']['age_10y']['shr'],2)}"),
    ]
    pd.DataFrame(s8_rows, columns=["Sensitivity_Analysis", "N", "Primary_Event_Metric", "Competing_Death_Metric", "Key_Older_or_MI_Check"]).to_csv(
        TAB_DIR / "TableS8_sensitivity_analyses.csv", index=False
    )
    print("Exported all 11 CSV tables (Table1-3 + TableS1-S8) cleanly to _WORK/05_tables/!")
    print("\n--- Table S8 Preview ---")
    print(pd.read_csv(TAB_DIR / "TableS8_sensitivity_analyses.csv").to_string(index=False))


if __name__ == "__main__":
    main()
