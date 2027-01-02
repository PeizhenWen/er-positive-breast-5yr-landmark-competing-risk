#!/usr/bin/env python3
"""
Stage 1A — Raw Data Integrity Audit, Patient-Level Deduplication, Harmonized Cohort Assembly,
and Independent Nordic Cross-Platform Prosigna/Pathology Concordance Analysis.

5-Year Landmark Competing-Risk Breast Cancer Study: Competing Non-Cancer Mortality vs Late Recurrence Beyond Year 5 in Early ER+ Breast Cancer.
Strictly deterministic; zero fabricated data; strict patient-level deduplication.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data/raw"
RES_DIR = BASE_DIR / "results"
COHORT_DIR = RES_DIR / "cohorts"
VERIF_DIR = BASE_DIR / "environment"
COHORT_DIR.mkdir(parents=True, exist_ok=True)
VERIF_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_and_freeze_raw_hashes() -> dict:
    manifest = json.loads((RAW_DIR / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
    out = {"manifest_files": [], "auxiliary_files": []}
    for item in manifest["files"]:
        fp = RAW_DIR / item["relative_path"]
        actual = sha256_file(fp)
        assert actual == item["sha256"], f"SHA256 mismatch: {fp}"
        out["manifest_files"].append({
            "relative_path": item["relative_path"],
            "bytes": fp.stat().st_size,
            "sha256": actual,
            "verified": True,
        })
    who_fp = RAW_DIR / "validation/who_gho_female_lifetables_2019_2023.json"
    if who_fp.exists():
        out["auxiliary_files"].append({
            "relative_path": "validation/who_gho_female_lifetables_2019_2023.json",
            "bytes": who_fp.stat().st_size,
            "sha256": sha256_file(who_fp),
            "source": "WHO Global Health Observatory OData API LIFE_0000000030 (nqx, Female, 2019-2023)",
        })
    (VERIF_DIR / "raw_data_sha256.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def compute_cts5(nodes_cat5, size_mm, grade, age):
    """Exact Dowsett et al. JCO 2018 CTS5 formula (size capped at 30 mm per published rule)."""
    sz = np.clip(size_mm, 0.0, 30.0)
    return 0.438 * nodes_cat5 + 0.988 * (0.093 * sz - 0.001 * (sz ** 2) + 0.375 * grade + 0.017 * age)


def cts5_group(score):
    return np.where(
        np.isnan(score), None,
        np.where(score < 3.13, "Low", np.where(score <= 3.86, "Intermediate", "High"))
    )


def map_age_group(age_series):
    return pd.cut(
        age_series,
        bins=[0, 50.0, 65.0, 75.0, 120.0],
        labels=["<=50", "51-65", "66-75", ">75"],
        right=True,
    ).astype(str)


def build_scanb():
    xl_path = RAW_DIR / "primary/scanb_staaf2022_clinical_MOESM2_ESM.xlsx"
    sb = pd.read_excel(xl_path, sheet_name="SCANB.9206")
    age_col = [c for c in sb.columns if c.startswith("Age")][0]

    flow = {
        "raw_rnaseq_profiles": int(len(sb)),
        "unique_patients_all": int(sb["Patient"].nunique()),
        "followup_cohort_unique_patients": int((sb["Follow.up.cohort"] == True).sum()),
        "excluded_non_followup_or_replicate": int((sb["Follow.up.cohort"] != True).sum()),
    }

    fuc = sb[sb["Follow.up.cohort"] == True].copy()
    assert fuc["Patient"].nunique() == len(fuc), "Duplicate patients in Follow.up.cohort!"

    er_pos = fuc[fuc["ER"] == "Positive"].copy()
    flow["er_positive"] = int(len(er_pos))
    flow["er_negative_or_missing"] = int(len(fuc) - len(er_pos))

    er_her2n = er_pos[er_pos["HER2"] == "Negative"].copy()
    flow["er_pos_her2_neg_t0"] = int(len(er_her2n))
    flow["er_pos_her2_pos_or_missing"] = int(len(er_pos) - len(er_her2n))

    def process_scanb_df(df):
        d = df.copy()
        d["patient_id"] = d["Patient"].astype(str)
        # Staaf 2022 Age coding: e.g. 35(31-35) -> upper bound = 35, midpoint = 33.0
        d["age_upper"] = pd.to_numeric(d[age_col], errors="coerce")
        d["age"] = d["age_upper"] - 2.0
        # Exact alignment with 5-year age bins: <=50, 51-65 (55,60,65), 66-75 (70,75), >75 (80+)
        d["age_grp"] = pd.cut(
            d["age_upper"],
            bins=[0, 50, 65, 75, 120],
            labels=["<=50", "51-65", "66-75", ">75"],
            right=True,
        ).astype(str)
        # Harmonized nodal category: 0 = N0/SubMicroMet, 1 = 1to3, 2 = 4toX
        ln_map = {"N0": 0.0, "SubMicroMet": 0.0, "1to3": 1.0, "4toX": 2.0}
        d["nodal_cat"] = d["LN.spec"].map(ln_map)
        # CTS5 5-level nodal proxy: N0/SubMicroMet->0, 1to3->1.5 (midpoint of 1 & 2-3), 4toX->3.2 (weighted 4-9 & >9)
        # Also keep conservative sensitivity proxies (low: 1to3->1, 4toX->3; high: 1to3->2, 4toX->3.5)
        cts5_ln_map = {"N0": 0.0, "SubMicroMet": 0.0, "1to3": 1.5, "4toX": 3.2}
        d["nodes_cts5_proxy"] = d["LN.spec"].map(cts5_ln_map)
        d["nodes_cts5_low"] = d["LN.spec"].map({"N0": 0.0, "SubMicroMet": 0.0, "1to3": 1.0, "4toX": 3.0})
        d["nodes_cts5_high"] = d["LN.spec"].map({"N0": 0.0, "SubMicroMet": 0.0, "1to3": 2.0, "4toX": 3.5})

        d["size_mm"] = pd.to_numeric(d["Size.mm"], errors="coerce")
        d["size_cap30"] = np.clip(d["size_mm"], 0.0, 30.0)
        d["grade"] = pd.to_numeric(d["NHG"], errors="coerce")
        d["pr_pos"] = np.where(d["PR"] == "Positive", 1.0, np.where(d["PR"] == "Negative", 0.0, np.nan))
        d["her2_pos"] = np.where(d["HER2"] == "Positive", 1.0, np.where(d["HER2"] == "Negative", 0.0, np.nan))
        d["chemo"] = np.where(
            d["TreatGroup"].isin(["ChemoEndo", "Chemo", "ImmuChemoEndo", "ImmuChemo"]), 1.0,
            np.where(d["TreatGroup"] == "Endo", 0.0, np.nan)
        )
        d["endo_confirmed"] = d["TreatGroup"].isin(["Endo", "ChemoEndo", "ImmuChemoEndo"]).astype(int)
        d["pam50_raw"] = d["SSP.PAM50"].astype(str)
        d["pam50_grp"] = np.where(d["pam50_raw"] == "LumA", "LumA",
                                  np.where(d["pam50_raw"] == "LumB", "LumB", "Non-Luminal"))
        d["ror_score"] = pd.to_numeric(d["NCN.ROR.asT0"], errors="coerce")
        d["ror_cat"] = d["SSP.ROR.risk.cat"].fillna("Missing").astype(str)
        d["ref_year"] = pd.to_numeric(d["ReferenceYear"], errors="coerce")
        d["mature_2010_2015"] = (d["ref_year"] <= 2015).astype(int)
        d["mature_2010_2013"] = (d["ref_year"] <= 2013).astype(int)

        d["cts5_score"] = compute_cts5(d["nodes_cts5_proxy"], d["size_mm"], d["grade"], d["age"])
        d["cts5_score_low"] = compute_cts5(d["nodes_cts5_low"], d["size_mm"], d["grade"], d["age"])
        d["cts5_score_high"] = compute_cts5(d["nodes_cts5_high"], d["size_mm"], d["grade"], d["age"])
        d["cts5_cat"] = cts5_group(d["cts5_score"])

        # Times in years (365.25 days/year)
        d["rfi_yr"] = pd.to_numeric(d["RFi_days"], errors="coerce") / 365.25
        d["rfi_ev"] = pd.to_numeric(d["RFi_event"], errors="coerce")
        d["drfi_yr"] = pd.to_numeric(d["DRFi_days"], errors="coerce") / 365.25
        d["drfi_ev"] = pd.to_numeric(d["DRFi_event"], errors="coerce")
        d["os_yr"] = pd.to_numeric(d["OS_days"], errors="coerce") / 365.25
        d["os_ev"] = pd.to_numeric(d["OS_event"], errors="coerce")

        # Strict active-surveillance competing-risk encoding for SCAN-B:
        # Swedish Population Register (OS) extends median 249 days beyond clinical RFI lock.
        # Only deaths occurring during active RFI surveillance (OS_days <= RFi_days + 30 days)
        # are coded as confirmed competing deaths (status=2) at min(RFi, OS);
        # deaths >30 days after last RFI ascertainment are strictly right-censored (status=0) at RFi_days.
        os_minus_rfi_days = (d["os_yr"] - d["rfi_yr"]) * 365.25
        os_minus_drfi_days = (d["os_yr"] - d["drfi_yr"]) * 365.25

        d["cr_rfi_status"] = np.where(
            d["rfi_ev"].isna() | d["os_ev"].isna(), np.nan,
            np.where(d["rfi_ev"] == 1, 1,
                     np.where((d["os_ev"] == 1) & (os_minus_rfi_days <= 30.0), 2, 0))
        )
        d["cr_rfi_status_0d"] = np.where(
            d["rfi_ev"].isna() | d["os_ev"].isna(), np.nan,
            np.where(d["rfi_ev"] == 1, 1,
                     np.where((d["os_ev"] == 1) & (os_minus_rfi_days <= 0.0), 2, 0))
        )
        d["cr_rfi_status_90d"] = np.where(
            d["rfi_ev"].isna() | d["os_ev"].isna(), np.nan,
            np.where(d["rfi_ev"] == 1, 1,
                     np.where((d["os_ev"] == 1) & (os_minus_rfi_days <= 90.0), 2, 0))
        )
        d["cr_rfi_time"] = np.where(
            d["cr_rfi_status"] == 1, d["rfi_yr"],
            np.where(d["cr_rfi_status"] == 2, np.minimum(d["rfi_yr"], d["os_yr"]), d["rfi_yr"])
        )
        # Same strict active-surveillance rule for DRFi
        d["cr_drfi_status"] = np.where(
            d["drfi_ev"].isna() | d["os_ev"].isna(), np.nan,
            np.where(d["drfi_ev"] == 1, 1,
                     np.where((d["os_ev"] == 1) & (os_minus_drfi_days <= 30.0), 2, 0))
        )
        d["cr_drfi_time"] = np.where(
            d["cr_drfi_status"] == 1, d["drfi_yr"],
            np.where(d["cr_drfi_status"] == 2, np.minimum(d["drfi_yr"], d["os_yr"]), d["drfi_yr"])
        )

        # Harmonized T-stage (1=T1, 2=T2, 3=T3/T4)
        d["t_stage_num"] = np.where(
            d["size_mm"] <= 20, 1.0,
            np.where(d["size_mm"] <= 50, 2.0,
                     np.where(d["size_mm"] > 50, 3.0, np.nan))
        )
        return d

    df_t0 = process_scanb_df(er_her2n)
    # Audit RFi_days vs OS_days difference for competing deaths
    cd = df_t0[df_t0["cr_rfi_status"] == 2]
    diff_days = (cd["os_yr"] - cd["rfi_yr"]).abs() * 365.25
    print(f"[SCAN-B audit] Competing death (RFi=0, OS=1) n={len(cd)}, median |OS-RFi| days={diff_days.median():.2f}, q95={diff_days.quantile(0.95):.2f}")

    # Patients with valid RFI follow-up
    df_t0_rfi = df_t0[df_t0["cr_rfi_time"].notna() & df_t0["cr_rfi_status"].notna()].copy()
    flow["er_pos_her2_neg_with_rfi_followup"] = int(len(df_t0_rfi))
    flow["excluded_no_rfi_followup_recent_accrual"] = int(len(df_t0) - len(df_t0_rfi))

    # Strict Year-5 Landmark. A patient enters only if follow-up extends beyond
    # year 5. An event recorded at exactly 5.0 years is not a post-landmark event
    # and is not carried forward by adding a small positive time.
    df_t5 = df_t0_rfi[(df_t0_rfi["cr_rfi_time"] > 5.0) & (df_t0_rfi["os_yr"] > 5.0)].copy()
    df_t5["lm_time"] = df_t5["cr_rfi_time"] - 5.0
    df_t5["lm_status"] = df_t5["cr_rfi_status"].astype(int)
    df_t5["lm_status_0d"] = df_t5["cr_rfi_status_0d"].astype(int)
    df_t5["lm_status_90d"] = df_t5["cr_rfi_status_90d"].astype(int)
    df_t5["lm_drfi_time"] = df_t5["cr_drfi_time"] - 5.0
    df_t5["lm_drfi_status"] = df_t5["cr_drfi_status"].fillna(0).astype(int)

    flow["er_pos_her2_neg_t5_landmark"] = int(len(df_t5))
    flow["t5_excluded_event_or_censored_before_5y"] = int(len(df_t0_rfi) - len(df_t5))
    flow["t5_rfi_events"] = int((df_t5["lm_status"] == 1).sum())
    flow["t5_comp_death_events"] = int((df_t5["lm_status"] == 2).sum())
    flow["t5_comp_death_events_0d"] = int((df_t5["lm_status_0d"] == 2).sum())
    flow["t5_comp_death_events_90d"] = int((df_t5["lm_status_90d"] == 2).sum())
    flow["t5_drfi_events"] = int((df_t5["lm_drfi_status"] == 1).sum())
    flow["t5_mature_2010_2015_n"] = int((df_t5["mature_2010_2015"] == 1).sum())
    flow["t5_endo_confirmed_n"] = int((df_t5["endo_confirmed"] == 1).sum())

    # All-ER+ (including HER2+ & HER2 missing) sensitivity cohort
    df_all_er = process_scanb_df(er_pos)
    df_all_er_t5 = df_all_er[
        df_all_er["cr_rfi_time"].notna() & df_all_er["cr_rfi_status"].notna() &
        (df_all_er["cr_rfi_time"] >= 5.0) & (df_all_er["os_yr"] >= 5.0)
    ].copy()
    df_all_er_t5["lm_time"] = np.maximum(df_all_er_t5["cr_rfi_time"] - 5.0, 0.0)
    df_all_er_t5["lm_status"] = df_all_er_t5["cr_rfi_status"].astype(int)
    flow["all_er_pos_t5_landmark"] = int(len(df_all_er_t5))

    keep_cols = [
        "patient_id", "age", "age_upper", "age_grp", "nodal_cat", "nodes_cts5_proxy",
        "nodes_cts5_low", "nodes_cts5_high", "size_mm", "size_cap30", "t_stage_num",
        "grade", "pr_pos", "her2_pos", "chemo", "endo_confirmed", "pam50_raw", "pam50_grp",
        "ror_score", "ror_cat", "ref_year", "mature_2010_2015", "mature_2010_2013",
        "cts5_score", "cts5_score_low", "cts5_score_high", "cts5_cat",
        "cr_rfi_time", "cr_rfi_status", "cr_drfi_time", "cr_drfi_status", "os_yr", "os_ev"
    ]
    df_t0_rfi[keep_cols].to_csv(COHORT_DIR / "scanb_t0.csv", index=False)
    df_t5[keep_cols + ["lm_time", "lm_status", "lm_status_0d", "lm_status_90d", "lm_drfi_time", "lm_drfi_status"]].to_csv(
        COHORT_DIR / "scanb_t5.csv", index=False
    )
    df_all_er_t5[keep_cols + ["lm_time", "lm_status"]].to_csv(
        COHORT_DIR / "scanb_all_er_t5.csv", index=False
    )
    return flow


def build_metabric():
    mp = pd.read_csv(RAW_DIR / "validation/brca_metabric_clinical_patient.tsv", sep="\t", comment="#")
    ms = pd.read_csv(RAW_DIR / "validation/brca_metabric_clinical_sample.tsv", sep="\t", comment="#")
    m = mp.merge(ms, on="PATIENT_ID", how="outer")
    assert m["PATIENT_ID"].nunique() == len(m), "Duplicate METABRIC patients!"

    flow = {
        "total_patients": int(len(m)),
        "er_positive": int((m["ER_STATUS"] == "Positive").sum()),
    }

    er_pos = m[m["ER_STATUS"] == "Positive"].copy()
    er_her2n = er_pos[er_pos["HER2_STATUS"] == "Negative"].copy()
    flow["er_pos_her2_neg_all"] = int(len(er_her2n))
    er_her2n_m0 = er_her2n[er_her2n["TUMOR_STAGE"] != 4.0].copy()
    flow["excluded_stage4"] = int(len(er_her2n) - len(er_her2n_m0))

    def process_metabric_df(df):
        d = df.copy()
        d["patient_id"] = d["PATIENT_ID"].astype(str)
        d["age"] = pd.to_numeric(d["AGE_AT_DIAGNOSIS"], errors="coerce")
        d["age_grp"] = map_age_group(d["age"])
        ln = pd.to_numeric(d["LYMPH_NODES_EXAMINED_POSITIVE"], errors="coerce")
        d["ln_pos_exact"] = ln
        d["nodal_cat"] = np.where(ln.isna(), np.nan, np.where(ln == 0, 0.0, np.where(ln <= 3, 1.0, 2.0)))
        d["nodes_cts5"] = np.where(
            ln.isna(), np.nan,
            np.where(ln == 0, 0.0, np.where(ln == 1, 1.0, np.where(ln <= 3, 2.0, np.where(ln <= 9, 3.0, 4.0))))
        )
        d["size_mm"] = pd.to_numeric(d["TUMOR_SIZE"], errors="coerce")
        d["size_cap30"] = np.clip(d["size_mm"], 0.0, 30.0)
        d["t_stage_num"] = np.where(
            d["size_mm"] <= 20, 1.0,
            np.where(d["size_mm"] <= 50, 2.0,
                     np.where(d["size_mm"] > 50, 3.0, np.nan))
        )
        d["grade"] = pd.to_numeric(d["GRADE"], errors="coerce")
        d["pr_pos"] = np.where(d["PR_STATUS"] == "Positive", 1.0, np.where(d["PR_STATUS"] == "Negative", 0.0, np.nan))
        d["her2_pos"] = np.where(d["HER2_STATUS"] == "Positive", 1.0, np.where(d["HER2_STATUS"] == "Negative", 0.0, np.nan))
        d["chemo"] = np.where(d["CHEMOTHERAPY"] == "YES", 1.0, np.where(d["CHEMOTHERAPY"] == "NO", 0.0, np.nan))
        d["endo_confirmed"] = (d["HORMONE_THERAPY"] == "YES").astype(int)
        d["surgery"] = d["BREAST_SURGERY"].fillna("Missing").astype(str)
        d["pam50_raw"] = d["CLAUDIN_SUBTYPE"].fillna("Missing").astype(str)
        d["pam50_grp"] = np.where(d["pam50_raw"] == "LumA", "LumA",
                                  np.where(d["pam50_raw"] == "LumB", "LumB", "Non-Luminal"))

        d["cts5_score"] = compute_cts5(d["nodes_cts5"], d["size_mm"], d["grade"], d["age"])
        d["cts5_cat"] = cts5_group(d["cts5_score"])

        d["rfs_yr"] = pd.to_numeric(d["RFS_MONTHS"], errors="coerce") / 12.0
        d["rfs_ev"] = np.where(
            d["RFS_STATUS"].astype(str).str.startswith("1"), 1.0,
            np.where(d["RFS_STATUS"].astype(str).str.startswith("0"), 0.0, np.nan)
        )
        d["os_yr"] = pd.to_numeric(d["OS_MONTHS"], errors="coerce") / 12.0
        d["os_ev"] = np.where(
            d["OS_STATUS"].astype(str).str.startswith("1"), 1.0,
            np.where(d["OS_STATUS"].astype(str).str.startswith("0"), 0.0, np.nan)
        )
        d["vital"] = d["VITAL_STATUS"].fillna("Missing").astype(str)

        # Endpoint A: Recurrence (status=1) vs Competing Death without recurrence (status=2)
        d["cr_rec_status"] = np.where(
            d["rfs_ev"].isna() | (d["vital"] == "Missing"), np.nan,
            np.where(d["rfs_ev"] == 1, 1,
                     np.where(d["vital"] == "Died of Other Causes", 2, 0))
        )
        d["cr_rec_time"] = np.where(d["cr_rec_status"] == 1, d["rfs_yr"], np.minimum(d["rfs_yr"], d["os_yr"]))

        # Endpoint B: Breast-Cancer-Specific Death (status=1) vs Non-Cancer Competing Death (status=2)
        d["cr_csm_status"] = np.where(
            d["vital"] == "Missing", np.nan,
            np.where(d["vital"] == "Died of Disease", 1,
                     np.where(d["vital"] == "Died of Other Causes", 2, 0))
        )
        d["cr_csm_time"] = d["os_yr"]
        return d

    df_t0 = process_metabric_df(er_her2n_m0)
    df_t0_valid = df_t0[df_t0["cr_rec_time"].notna() & df_t0["cr_rec_status"].notna() & df_t0["os_yr"].notna()].copy()
    flow["er_pos_her2_neg_m0_complete_vital_rfs"] = int(len(df_t0_valid))

    df_t5 = df_t0_valid[(df_t0_valid["cr_rec_time"] > 5.0) & (df_t0_valid["os_yr"] > 5.0)].copy()
    df_t5["lm_time"] = df_t5["cr_rec_time"] - 5.0
    df_t5["lm_status"] = df_t5["cr_rec_status"].astype(int)
    df_t5["lm_csm_time"] = df_t5["cr_csm_time"] - 5.0
    df_t5["lm_csm_status"] = df_t5["cr_csm_status"].astype(int)

    flow["er_pos_her2_neg_t5_landmark"] = int(len(df_t5))
    flow["t5_rec_events_all"] = int((df_t5["lm_status"] == 1).sum())
    flow["t5_comp_death_no_rec_all"] = int((df_t5["lm_status"] == 2).sum())
    flow["t5_rec_events_5_10y"] = int(((df_t5["lm_status"] == 1) & (df_t5["lm_time"] <= 5.0)).sum())
    flow["t5_comp_death_5_10y"] = int(((df_t5["lm_status"] == 2) & (df_t5["lm_time"] <= 5.0)).sum())
    flow["t5_rec_events_5_15y"] = int(((df_t5["lm_status"] == 1) & (df_t5["lm_time"] <= 10.0)).sum())
    flow["t5_comp_death_5_15y"] = int(((df_t5["lm_status"] == 2) & (df_t5["lm_time"] <= 10.0)).sum())
    flow["t5_csm_dod_all"] = int((df_t5["lm_csm_status"] == 1).sum())
    flow["t5_csm_doc_all"] = int((df_t5["lm_csm_status"] == 2).sum())
    flow["t5_endo_confirmed_n"] = int((df_t5["endo_confirmed"] == 1).sum())

    # All-ER+ non-stage IV sensitivity
    df_all_er = process_metabric_df(er_pos[er_pos["TUMOR_STAGE"] != 4.0])
    df_all_er_t5 = df_all_er[
        df_all_er["cr_rec_time"].notna() & df_all_er["cr_rec_status"].notna() &
        (df_all_er["cr_rec_time"] >= 5.0) & (df_all_er["os_yr"] >= 5.0)
    ].copy()
    df_all_er_t5["lm_time"] = np.maximum(df_all_er_t5["cr_rec_time"] - 5.0, 0.0)
    df_all_er_t5["lm_status"] = df_all_er_t5["cr_rec_status"].astype(int)
    flow["all_er_pos_t5_landmark"] = int(len(df_all_er_t5))

    keep_cols = [
        "patient_id", "age", "age_grp", "ln_pos_exact", "nodal_cat", "nodes_cts5",
        "size_mm", "size_cap30", "t_stage_num", "grade", "pr_pos", "her2_pos",
        "chemo", "endo_confirmed", "surgery", "pam50_raw", "pam50_grp",
        "cts5_score", "cts5_cat", "cr_rec_time", "cr_rec_status", "cr_csm_time", "cr_csm_status",
        "os_yr", "os_ev"
    ]
    df_t0_valid[keep_cols].to_csv(COHORT_DIR / "metabric_t0.csv", index=False)
    df_t5[keep_cols + ["lm_time", "lm_status", "lm_csm_time", "lm_csm_status"]].to_csv(
        COHORT_DIR / "metabric_t5.csv", index=False
    )
    df_all_er_t5[keep_cols + ["lm_time", "lm_status"]].to_csv(
        COHORT_DIR / "metabric_all_er_t5.csv", index=False
    )
    return flow


def build_tcga():
    tp = pd.read_csv(RAW_DIR / "validation/brca_tcga_pan_can_atlas_2018_clinical_patient.tsv", sep="\t", comment="#")
    ts = pd.read_csv(RAW_DIR / "validation/brca_tcga_pan_can_atlas_2018_clinical_sample.tsv", sep="\t", comment="#")
    t = tp.merge(ts, on="PATIENT_ID", how="outer")
    assert t["PATIENT_ID"].nunique() == len(t)

    flow = {"total_patients": int(len(t))}
    lum = t[t["SUBTYPE"].isin(["BRCA_LumA", "BRCA_LumB"])].copy()
    flow["pam50_luminal_ab"] = int(len(lum))
    lum_m0 = lum[(lum["PATH_M_STAGE"] != "M1") & (lum["AJCC_PATHOLOGIC_TUMOR_STAGE"] != "STAGE IV")].copy()
    flow["luminal_ab_m0_t0"] = int(len(lum_m0))

    d = lum_m0.copy()
    d["patient_id"] = d["PATIENT_ID"].astype(str)
    d["age"] = pd.to_numeric(d["AGE"], errors="coerce")
    d["age_grp"] = map_age_group(d["age"])

    def parse_n(x):
        s = str(x).upper()
        if s.startswith("N0"):
            return 0.0
        if s.startswith("N1"):
            return 1.0
        if s.startswith("N2") or s.startswith("N3"):
            return 2.0
        return np.nan

    def parse_t(x):
        s = str(x).upper()
        if s.startswith("T1"):
            return 1.0
        if s.startswith("T2"):
            return 2.0
        if s.startswith("T3") or s.startswith("T4"):
            return 3.0
        return np.nan

    d["nodal_cat"] = d["PATH_N_STAGE"].apply(parse_n)
    d["t_stage_num"] = d["PATH_T_STAGE"].apply(parse_t)
    d["size_cap30"] = d["t_stage_num"].map({1.0: 14.0, 2.0: 30.0, 3.0: 30.0})
    d["pam50_grp"] = np.where(d["SUBTYPE"] == "BRCA_LumA", "LumA", "LumB")
    d["ancestry"] = d["GENETIC_ANCESTRY_LABEL"].fillna("Unknown").str.strip().replace("", "Unknown")

    d["os_yr"] = pd.to_numeric(d["OS_MONTHS"], errors="coerce") / 12.0
    d["os_ev"] = np.where(d["OS_STATUS"] == "1:DECEASED", 1.0, np.where(d["OS_STATUS"] == "0:LIVING", 0.0, np.nan))
    d["dss_yr"] = pd.to_numeric(d["DSS_MONTHS"], errors="coerce") / 12.0
    d["dss_ev"] = np.where(
        d["DSS_STATUS"] == "1:DEAD WITH TUMOR", 1.0,
        np.where(d["DSS_STATUS"] == "0:ALIVE OR DEAD TUMOR FREE", 0.0, np.nan)
    )
    d["pfs_yr"] = pd.to_numeric(d["PFS_MONTHS"], errors="coerce") / 12.0
    d["pfs_ev"] = np.where(
        d["PFS_STATUS"] == "1:PROGRESSION", 1.0,
        np.where(d["PFS_STATUS"] == "0:CENSORED", 0.0, np.nan)
    )

    # Cause-specific death competing risk: 1=cancer death, 2=non-cancer death, 0=alive
    d["cr_csm_status"] = np.where(
        d["dss_ev"].isna() | d["os_ev"].isna(), np.nan,
        np.where(d["dss_ev"] == 1, 1, np.where(d["os_ev"] == 1, 2, 0))
    )
    d["cr_csm_time"] = d["os_yr"]

    # PFS competing risk: 1=progression, 2=death without progression, 0=censored
    d["cr_pfs_status"] = np.where(
        d["pfs_ev"].isna() | d["os_ev"].isna(), np.nan,
        np.where(d["pfs_ev"] == 1, 1, np.where(d["os_ev"] == 1, 2, 0))
    )
    d["cr_pfs_time"] = np.where(d["cr_pfs_status"] == 1, d["pfs_yr"], np.minimum(d["pfs_yr"], d["os_yr"]))

    d_t0 = d[d["cr_csm_time"].notna() & d["cr_csm_status"].notna()].copy()
    # Disease-free landmark: alive at year 5 and free of progression at or before year 5.
    progressed_by_landmark = (d_t0["cr_pfs_status"] == 1) & (d_t0["cr_pfs_time"] <= 5.0)
    d_t5_csm = d_t0[(d_t0["cr_csm_time"] > 5.0) & ~progressed_by_landmark.fillna(False)].copy()
    d_t5_csm["lm_time"] = d_t5_csm["cr_csm_time"] - 5.0
    d_t5_csm["lm_status"] = d_t5_csm["cr_csm_status"].astype(int)
    flow["t5_csm_excluded_prelandmark_progression"] = int(progressed_by_landmark.fillna(False).sum())

    d_t5_pfs = d[d["cr_pfs_time"].notna() & d["cr_pfs_status"].notna() & (d["cr_pfs_time"] >= 5.0) & (d["os_yr"] >= 5.0)].copy()
    d_t5_pfs["lm_time"] = np.maximum(d_t5_pfs["cr_pfs_time"] - 5.0, 1e-4)
    d_t5_pfs["lm_status"] = d_t5_pfs["cr_pfs_status"].astype(int)

    flow["t0_valid_csm"] = int(len(d_t0))
    flow["t0_cancer_deaths"] = int((d_t0["cr_csm_status"] == 1).sum())
    flow["t0_noncancer_deaths"] = int((d_t0["cr_csm_status"] == 2).sum())
    flow["t5_csm_n"] = int(len(d_t5_csm))
    flow["t5_csm_cancer_deaths"] = int((d_t5_csm["lm_status"] == 1).sum())
    flow["t5_csm_noncancer_deaths"] = int((d_t5_csm["lm_status"] == 2).sum())
    flow["t5_pfs_n"] = int(len(d_t5_pfs))
    flow["t5_pfs_events"] = int((d_t5_pfs["lm_status"] == 1).sum())
    flow["t5_pfs_comp_deaths"] = int((d_t5_pfs["lm_status"] == 2).sum())

    cols = ["patient_id", "age", "age_grp", "nodal_cat", "t_stage_num", "size_cap30",
            "pam50_grp", "ancestry", "cr_csm_time", "cr_csm_status", "cr_pfs_time", "cr_pfs_status"]
    d_t0[cols].to_csv(COHORT_DIR / "tcga_t0.csv", index=False)
    d_t5_csm[cols + ["lm_time", "lm_status"]].to_csv(COHORT_DIR / "tcga_t5_csm.csv", index=False)
    d_t5_pfs[cols + ["lm_time", "lm_status"]].to_csv(COHORT_DIR / "tcga_t5_pfs.csv", index=False)
    return flow


def build_gse20685():
    g = pd.read_csv(RAW_DIR / "validation/GSE20685_clinical_metadata_327.csv")
    flow = {"total_patients": int(len(g))}
    g_m0 = g[g["m_stage"] == 0].copy()
    flow["m0_early_patients"] = int(len(g_m0))

    d = g_m0.copy()
    d["patient_id"] = d["geo_accession"].astype(str)
    d["age"] = pd.to_numeric(d["age at diagnosis"], errors="coerce")
    d["age_grp"] = map_age_group(d["age"])
    d["nodal_cat"] = np.where(d["n_stage"] == 0, 0.0, np.where(d["n_stage"] == 1, 1.0, 2.0))
    d["t_stage_num"] = d["t_stage"].astype(str).str[0].astype(float).clip(1.0, 3.0)
    d["size_cap30"] = d["t_stage_num"].map({1.0: 14.0, 2.0: 30.0, 3.0: 30.0})
    d["chemo"] = np.where(d["adjuvant_chemotherapy"] == "yes", 1.0,
                          np.where(d["adjuvant_chemotherapy"] == "no", 0.0, np.nan))
    # Kao et al. BMC Cancer 2011: Subtypes IV, V, VI are ER-positive/Luminal-enriched molecular subtypes
    d["luminal_kao"] = d["subtype"].isin(["type IV", "type V", "type VI"]).astype(int)

    fu = pd.to_numeric(d["follow_up_duration (years)"], errors="coerce")
    t_met = pd.to_numeric(d["time_to_metastasis (years)"], errors="coerce")
    t_rel = pd.to_numeric(d["time_to_relapse (years)"], errors="coerce")
    ev_met = (d["event_metastasis"] == 1)
    ev_any_rec = (d["event_metastasis"] == 1) | (d["regional_relapse"] == 1)
    ev_death = (d["event_death"] == 1)

    # Distant metastasis competing risk (primary for GSE20685 since metastasis time is 100% observed)
    d["cr_met_status"] = np.where(ev_met, 1, np.where(ev_death, 2, 0))
    d["cr_met_time"] = np.where(ev_met, t_met, fu)

    # Any recurrence (metastasis or regional relapse) competing risk
    t_rec = np.where(ev_met & t_rel.notna(), np.minimum(t_met, t_rel),
                     np.where(ev_met, t_met, np.where(t_rel.notna(), t_rel, fu)))
    d["cr_rec_status"] = np.where(ev_any_rec, 1, np.where(ev_death, 2, 0))
    d["cr_rec_time"] = np.where(ev_any_rec, t_rec, fu)

    # Strictly beyond year 5. A metastasis recorded at exactly 5.0 years is excluded
    # rather than shifted into the post-landmark follow-up.
    d_t5 = d[(d["cr_rec_time"] > 5.0) & (fu > 5.0)].copy()
    d_t5["lm_time"] = d_t5["cr_rec_time"] - 5.0
    d_t5["lm_status"] = d_t5["cr_rec_status"].astype(int)
    d_t5["lm_met_time"] = d_t5["cr_met_time"] - 5.0
    d_t5["lm_met_status"] = d_t5["cr_met_status"].astype(int)

    d_t5_lum = d_t5[d_t5["luminal_kao"] == 1].copy()

    flow["t0_luminal_iv_vi"] = int((d["luminal_kao"] == 1).sum())
    flow["t5_all_m0_n"] = int(len(d_t5))
    flow["t5_all_m0_rec"] = int((d_t5["lm_status"] == 1).sum())
    flow["t5_all_m0_met"] = int((d_t5["lm_met_status"] == 1).sum())
    flow["t5_all_m0_comp_death"] = int((d_t5["lm_status"] == 2).sum())
    flow["t5_luminal_n"] = int(len(d_t5_lum))
    flow["t5_luminal_rec"] = int((d_t5_lum["lm_status"] == 1).sum())
    flow["t5_luminal_met"] = int((d_t5_lum["lm_met_status"] == 1).sum())
    flow["t5_luminal_comp_death"] = int((d_t5_lum["lm_status"] == 2).sum())

    cols = ["patient_id", "age", "age_grp", "nodal_cat", "t_stage_num", "size_cap30",
            "chemo", "subtype", "luminal_kao", "cr_rec_time", "cr_rec_status", "cr_met_time", "cr_met_status"]
    d[cols].to_csv(COHORT_DIR / "gse20685_t0.csv", index=False)
    d_t5[cols + ["lm_time", "lm_status", "lm_met_time", "lm_met_status"]].to_csv(
        COHORT_DIR / "gse20685_t5.csv", index=False
    )
    return flow


def analyze_nordic_concordance():
    """
    Independent non-SCAN-B Nordic assay-transportability & concordance sets
    (ABiM.100, OSLO2EMIT0.103, ABiM.405). Transparently have no survival follow-up;
    validate cross-platform ROR/PAM50/pathology concordance against FDA-cleared Prosigna & consensus IHC.
    """
    xl_path = RAW_DIR / "primary/scanb_staaf2022_clinical_MOESM2_ESM.xlsx"
    res = {}

    # 1. ABiM.100 (Malmo, Sweden, n=100)
    a100 = pd.read_excel(xl_path, sheet_name="ABiM.100")
    valid_ffpe = a100[["SSP.ROR.num.Tadj", "ProsignaFFPE.ROR"]].dropna()
    r_p, p_p = stats.pearsonr(valid_ffpe["SSP.ROR.num.Tadj"], valid_ffpe["ProsignaFFPE.ROR"])
    r_s, p_s = stats.spearmanr(valid_ffpe["SSP.ROR.num.Tadj"], valid_ffpe["ProsignaFFPE.ROR"])
    diff_ffpe = valid_ffpe["SSP.ROR.num.Tadj"] - valid_ffpe["ProsignaFFPE.ROR"]

    cat3 = a100[["SSP.ROR.risk.cat", "ProsignaFFPE.ROR.risk.cat"]].dropna()
    ord_map = {"Low": 0, "Intermediate": 1, "High": 2}
    k3_w = cohen_kappa_score(cat3["SSP.ROR.risk.cat"].map(ord_map), cat3["ProsignaFFPE.ROR.risk.cat"].map(ord_map), weights="quadratic")
    acc3 = (cat3["SSP.ROR.risk.cat"] == cat3["ProsignaFFPE.ROR.risk.cat"]).mean()

    cat2 = a100[["SSP.ROR.binary.risk.cat", "ProsignaFFPE.ROR.binary.risk.cat"]].dropna()
    k2 = cohen_kappa_score(cat2["SSP.ROR.binary.risk.cat"], cat2["ProsignaFFPE.ROR.binary.risk.cat"])
    acc2 = (cat2["SSP.ROR.binary.risk.cat"] == cat2["ProsignaFFPE.ROR.binary.risk.cat"]).mean()

    sub_df = a100[["SSP.Subtype", "ProsignaFFPE.Subtype"]].dropna()
    sub_acc = (sub_df["SSP.Subtype"] == sub_df["ProsignaFFPE.Subtype"]).mean()
    sub_k = cohen_kappa_score(sub_df["SSP.Subtype"], sub_df["ProsignaFFPE.Subtype"])

    # ER+/HER2- subset in ABiM.100
    a100_er = a100[(a100["ER"] == "Positive") & (a100["HER2"] == "Negative")][["SSP.ROR.num.Tadj", "ProsignaFFPE.ROR"]].dropna()
    r_er_s, _ = stats.spearmanr(a100_er["SSP.ROR.num.Tadj"], a100_er["ProsignaFFPE.ROR"])

    res["ABiM_100"] = {
        "n_total": int(len(a100)),
        "n_er_pos": int((a100["ER"] == "Positive").sum()),
        "n_er_pos_her2_neg": int(len(a100_er)),
        "ror_pearson_r": round(float(r_p), 4),
        "ror_spearman_rho": round(float(r_s), 4),
        "ror_spearman_rho_er_her2n": round(float(r_er_s), 4),
        "ror_bland_altman_bias": round(float(diff_ffpe.mean()), 2),
        "ror_bland_altman_sd": round(float(diff_ffpe.std(ddof=1)), 2),
        "ror_3class_accuracy": round(float(acc3), 4),
        "ror_3class_weighted_kappa": round(float(k3_w), 4),
        "ror_binary_accuracy": round(float(acc2), 4),
        "ror_binary_kappa": round(float(k2), 4),
        "pam50_subtype_accuracy": round(float(sub_acc), 4),
        "pam50_subtype_kappa": round(float(sub_k), 4),
    }

    # 2. OSLO2EMIT0.103 (Norway, n=103)
    oslo = pd.read_excel(xl_path, sheet_name="OSLO2EMIT0.103")
    v_oslo = oslo[["SSP.ROR.num.Tadj", "Prosigna.ROR"]].dropna()
    r_po, _ = stats.pearsonr(v_oslo["SSP.ROR.num.Tadj"], v_oslo["Prosigna.ROR"])
    r_so, _ = stats.spearmanr(v_oslo["SSP.ROR.num.Tadj"], v_oslo["Prosigna.ROR"])
    diff_o = v_oslo["SSP.ROR.num.Tadj"] - v_oslo["Prosigna.ROR"]
    c3o = oslo[["SSP.ROR.risk.cat", "Prosigna.ROR.risk.cat"]].dropna()
    k3o = cohen_kappa_score(c3o["SSP.ROR.risk.cat"].map(ord_map), c3o["Prosigna.ROR.risk.cat"].map(ord_map), weights="quadratic")
    a3o = (c3o["SSP.ROR.risk.cat"] == c3o["Prosigna.ROR.risk.cat"]).mean()
    c2o = oslo[["SSP.ROR.binary.risk.cat", "Prosigna.ROR.binary.risk.cat"]].dropna()
    k2o = cohen_kappa_score(c2o["SSP.ROR.binary.risk.cat"], c2o["Prosigna.ROR.binary.risk.cat"])
    a2o = (c2o["SSP.ROR.binary.risk.cat"] == c2o["Prosigna.ROR.binary.risk.cat"]).mean()
    so_sub = oslo[["SSP.Subtype", "Prosigna.Subtype"]].dropna()
    oslo_er = oslo[(oslo["ER"] == "Positive") & (oslo["HER2"] == "Negative")][["SSP.ROR.num.Tadj", "Prosigna.ROR"]].dropna()
    r_oslo_er, _ = stats.spearmanr(oslo_er["SSP.ROR.num.Tadj"], oslo_er["Prosigna.ROR"])

    res["OSLO2EMIT0_103"] = {
        "n_total": int(len(oslo)),
        "n_er_pos": int((oslo["ER"] == "Positive").sum()),
        "n_er_pos_her2_neg": int(len(oslo_er)),
        "ror_pearson_r": round(float(r_po), 4),
        "ror_spearman_rho": round(float(r_so), 4),
        "ror_spearman_rho_er_her2n": round(float(r_oslo_er), 4),
        "ror_bland_altman_bias": round(float(diff_o.mean()), 2),
        "ror_bland_altman_sd": round(float(diff_o.std(ddof=1)), 2),
        "ror_3class_accuracy": round(float(a3o), 4),
        "ror_3class_weighted_kappa": round(float(k3o), 4),
        "ror_binary_accuracy": round(float(a2o), 4),
        "ror_binary_kappa": round(float(k2o), 4),
        "pam50_subtype_accuracy": round(float((so_sub["SSP.Subtype"] == so_sub["Prosigna.Subtype"]).mean()), 4),
        "pam50_subtype_kappa": round(float(cohen_kappa_score(so_sub["SSP.Subtype"], so_sub["Prosigna.Subtype"])), 4),
    }

    # 3. ABiM.405 (Malmo pathology consensus validation, n=405)
    a405 = pd.read_excel(xl_path, sheet_name="ABiM.405")
    er_v = a405[["ER.consensus", "SSP.ER"]].dropna()
    pr_v = a405[["PR.consensus", "SSP.PR"]].dropna()
    h2_v = a405[["HER2.consensus", "SSP.HER2byERssp"]].dropna()
    nhg_v = a405[["NHG.consensus", "SSP.NHG"]].dropna()
    res["ABiM_405"] = {
        "n_total": int(len(a405)),
        "n_er_pos_consensus": int((a405["ER.consensus"] == "Positive").sum()),
        "er_agreement": round(float((er_v["ER.consensus"] == er_v["SSP.ER"]).mean()), 4),
        "er_kappa": round(float(cohen_kappa_score(er_v["ER.consensus"], er_v["SSP.ER"])), 4),
        "pr_agreement": round(float((pr_v["PR.consensus"] == pr_v["SSP.PR"]).mean()), 4),
        "pr_kappa": round(float(cohen_kappa_score(pr_v["PR.consensus"], pr_v["SSP.PR"])), 4),
        "her2_agreement": round(float((h2_v["HER2.consensus"] == h2_v["SSP.HER2byERssp"]).mean()), 4),
        "her2_kappa": round(float(cohen_kappa_score(h2_v["HER2.consensus"], h2_v["SSP.HER2byERssp"])), 4),
        "nhg_agreement": round(float((nhg_v["NHG.consensus"] == nhg_v["SSP.NHG"]).mean()), 4),
    }

    (RES_DIR / "nordic_concordance.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main():
    hashes = verify_and_freeze_raw_hashes()
    flows = {
        "SCANB": build_scanb(),
        "METABRIC": build_metabric(),
        "TCGA_BRCA": build_tcga(),
        "GSE20685": build_gse20685(),
    }
    nordic = analyze_nordic_concordance()
    summary = {
        "raw_files_verified": len(hashes["manifest_files"]),
        "auxiliary_files_verified": len(hashes["auxiliary_files"]),
        "total_cohort_patients_screened": (
            flows["SCANB"]["raw_rnaseq_profiles"]
            + flows["METABRIC"]["total_patients"]
            + flows["TCGA_BRCA"]["total_patients"]
            + flows["GSE20685"]["total_patients"]
            + nordic["ABiM_405"]["n_total"]
            + nordic["OSLO2EMIT0_103"]["n_total"]
            + nordic["ABiM_100"]["n_total"]
        ),
        "total_unique_patients_screened": (
            flows["SCANB"]["followup_cohort_unique_patients"]
            + flows["METABRIC"]["total_patients"]
            + flows["TCGA_BRCA"]["total_patients"]
            + flows["GSE20685"]["total_patients"]
            + nordic["ABiM_405"]["n_total"]
            + nordic["OSLO2EMIT0_103"]["n_total"]
            + nordic["ABiM_100"]["n_total"]
        ),
        "flows": flows,
        "nordic_concordance": nordic,
    }
    (RES_DIR / "cohort_prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
