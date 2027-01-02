#!/usr/bin/env python3
"""
Parsimonious 5-Year Landmark Competing-Risk Statistical Pipeline
=========================================================
Reproducible competing-risk modeling, bidirectional calibration, and clinical-boundary analysis:
  1. Strict >5.0-year post-diagnosis landmark cohorts (zero immortal-time bias):
     SCAN-B (n=2,764), METABRIC (n=1,011), TCGA-BRCA strictly disease-free (n=133), GSE20685 Kao luminal IV-VI (n=160; unselected M0 n=240 sensitivity).
  2. Parsimonious unpenalized paired cause-specific Cox models (exact parity with R survival::coxph):
     - Primary CTS5-CR hybrid: 1-df fixed CTS5 LP (cause 1, EPV=53.0 on SCAN-B DRFi)
       + 2-df 3-knot age RCS (cause 2, EPV=41.5).
     - Secondary Parsim-4df benchmark: 4-df clinicopathologic cause 1 (N1, N2+, size/10mm, grade; EPV=13.25)
       + 2-df 3-knot age RCS (cause 2, EPV=41.5).
     - Legacy 8-df ridge diagnostic (EPV=6.5) isolated strictly for supplementary overfitting comparison.
  3. Bidirectional locked external validation & cross-era calibration drift (SCAN-B <-> METABRIC)
     for BOTH recurrence (cause 1) and competing mortality (cause 2), plus 5-fold cross-fitted recalibration.
  4. Strict riskset_cell >= 10 horizon gating in BOTH SCAN-B (5-yr) and METABRIC (5-yr & 10-yr).
  5. Horizon-matched piecewise NSABP B-42 non-proportional hazards (Mamounas et al., JNCI 2023,
     PMID 37184928: HR 1.03 [0-4.0y], 0.28 [4.0-7.4y], 1.05 [>7.4y]) competing-risk clinical-boundary
     analysis quantifying competing-mortality attenuation of delayed extended-letrozole benefit:
     - Mature 10-yr METABRIC window matched to B-42 10-yr osteoporotic fracture (6.6% vs 6.1%, +0.5 pp, HR 1.12, P = 0.40).
     - Supported 5-yr SCAN-B window (riskset_cell >= 10, n=2,126; >75 N0 n=191) matched to
       5-yr competing mortality, B-42 7-yr osteoporotic fractures (+0.6 pp), and MA.17R clinical fractures (+4.6 pp).
  6. IPCW competing-risk Decision Curve Analysis (DCA) in SCAN-B 5-yr DRFi & METABRIC 10-yr RFS
     (overall and older >65 yr survivors), evaluating clinical net benefit of CTS5-CR versus Naive CTS5.
  7. Single-pass ROUND_HALF_UP ledger (stats_ledger.json) + synchronized CSV tables & plotting curves.

Deterministic seed = 20260401. Zero fabricated numbers. Zero mutation of raw data or frozen packs.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import time
import warnings
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
CODE = BASE / "code"
RES = BASE / "results"
COH = RES / "cohorts"
CURVE = RES
PRED = RES / "predictions"
TAB = RES / "tables"
for d in (CURVE, PRED, TAB):
    d.mkdir(parents=True, exist_ok=True)

# Import vetted low-level utilities from 05_csh_validation_analysis.py (read-only reuse)
_spec = importlib.util.spec_from_file_location("u08", CODE / "05_csh_validation_analysis.py")
u08 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(u08)

SEED = 20260401
N_BOOT = 200
N_BOOT_CIF = 400
N_DRAW_PSA = 1000
SUPPORT_AT_RISK = 10
AGE_ORDER = ["<=50", "51-65", "66-75", ">75"]

# Verified published Phase 3 randomized trial parameters (NEVER estimated from observational treatment):
# 1. NRG Oncology/NSABP B-42 10-year update: Mamounas EP et al., J Natl Cancer Inst 2023;115(11):1302-1309 (PMID 37184928)
B42_OVERALL_HR, B42_OVERALL_LO, B42_OVERALL_HI = 0.72, 0.55, 0.92
B42_PW_1 = (4.0, 1.03, 0.72, 1.47)    # [0, 4.0) yr post-randomization (years 5.0-9.0 after diagnosis)
B42_PW_2 = (7.4, 0.28, 0.17, 0.49)    # [4.0, 7.4) yr post-randomization (years 9.0-12.4 after diagnosis)
B42_PW_3 = (999.0, 1.05, 0.58, 1.90)  # >= 7.4 yr post-randomization (>12.4 yr after diagnosis)
B42_10Y_FX_LET = 6.6  # 10-year osteoporotic fracture cumulative incidence (%), 120 events (95% CI 5.4-7.8)
B42_10Y_FX_PBO = 6.1  # 10-year osteoporotic fracture cumulative incidence (%), 109 events (95% CI 5.0-7.4), HR 1.12 (0.86-1.45), P = 0.40
B42_10Y_FX_DIFF = 0.5 # +0.5 percentage points (Mamounas et al., JNCI 2023)
# 1b. NSABP B-42 7-year primary report: Mamounas EP et al., Lancet Oncol 2019;20(1):88-99 (PMID 30509771)
B42_7Y_FX_LET = 5.4   # 7-year osteoporotic fracture cumulative incidence (%)
B42_7Y_FX_PBO = 4.8   # 7-year osteoporotic fracture cumulative incidence (%)
B42_7Y_FX_DIFF = 0.6  # +0.6 percentage points (homologous B-42 shorter-horizon benchmark)
# 2. MA.17R: Goss PE et al., N Engl J Med 2016;375(3):209-219 (PMID 27264120)
MA17_FX_LET_N, MA17_FX_LET_D = 133, 959
MA17_FX_PBO_N, MA17_FX_PBO_D = 88, 954
# 3. ATLAS: Davies C et al., Lancet 2013;381(9869):805-816 (PMID 23219286)
ATLAS_RR, ATLAS_RR_LO, ATLAS_RR_HI = 0.90, 0.79, 1.02


def rhu(val: float | None, decimals: int = 1) -> float | None:
    if val is None or not np.isfinite(val):
        return None
    q = Decimal("1") if decimals == 0 else Decimal("1." + "0" * decimals)
    return float(Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Design matrices for parsimonious models (<=4 df cause 1, 2 df cause 2)
# ---------------------------------------------------------------------------
def X_cts5(df: pd.DataFrame) -> np.ndarray:
    return df["cts5_score"].to_numpy(float).reshape(-1, 1)


def X_parsim4(df: pd.DataFrame) -> np.ndarray:
    nodal = df["nodal_cat"].to_numpy(float)
    return np.column_stack([
        (nodal == 1).astype(float),
        (nodal == 2).astype(float),
        df["size_mm"].to_numpy(float) / 10.0,
        df["grade"].to_numpy(float),
    ])


def X_age_rcs(df: pd.DataFrame, knots: np.ndarray) -> np.ndarray:
    age = df["age"].to_numpy(float)
    return np.column_stack([age, u08.rcs_term(age, knots)])


def X_age_decomp(df: pd.DataFrame, knots: np.ndarray) -> np.ndarray:
    """For Figure 1D age-spline decomposition adjusted for tumor burden (N1, N2+, size/10mm, grade)."""
    age = df["age"].to_numpy(float)
    nodal = df["nodal_cat"].to_numpy(float)
    return np.column_stack([
        age,
        u08.rcs_term(age, knots),
        (nodal == 1).astype(float),
        (nodal == 2).astype(float),
        df["size_mm"].to_numpy(float) / 10.0,
        df["grade"].to_numpy(float),
    ])


def integrate_cif_piecewise(
    lp1: np.ndarray,
    lp2: np.ndarray,
    f1: dict,
    f2: dict,
    horizon: float,
    pw_rules: list[tuple[float, float]],
    scale_h1: float = 1.0,
):
    """
    Joint competing-risk CIF integration with piecewise time-varying HR(t) applied strictly
    to cause-1 (recurrence) hazard while holding cause-2 (competing death) hazard fixed.
    Also returns naive competing-risk-free recurrence cumulative risk 1 - exp(-integral h1_tx).
    """
    lp1 = np.asarray(lp1, float)
    lp2 = np.asarray(lp2, float)
    n = lp1.size
    e1 = np.exp(lp1) * float(scale_h1)
    e2 = np.exp(lp2)
    t1, h1 = f1["jump_t"], f1["jump_h"]
    t2, h2 = f2["jump_t"], f2["jump_h"]
    m1 = t1 <= horizon + 1e-12
    m2 = t2 <= horizon + 1e-12
    times = np.unique(np.concatenate([t1[m1], t2[m2]])) if (m1.any() or m2.any()) else np.array([])
    h1m = {round(float(t), 8): float(h) for t, h in zip(t1, h1)}
    h2m = {round(float(t), 8): float(h) for t, h in zip(t2, h2)}
    cif1 = np.zeros(n)
    cif2 = np.zeros(n)
    surv = np.ones(n)
    cum_h1 = np.zeros(n)
    for t in times:
        hr = pw_rules[-1][1]
        for t_end, val in pw_rules:
            if t <= t_end + 1e-12:
                hr = val
                break
        key = round(float(t), 8)
        dh1 = h1m.get(key, 0.0) * e1 * hr
        dh2 = h2m.get(key, 0.0) * e2
        cum_h1 += dh1
        tot = dh1 + dh2
        one_m = -np.expm1(-tot)
        use = tot > 1e-15
        s1 = np.zeros(n)
        s2 = np.zeros(n)
        s1[use] = dh1[use] / tot[use]
        s2[use] = dh2[use] / tot[use]
        cif1 += surv * one_m * s1
        cif2 += surv * one_m * s2
        surv *= np.exp(-tot)
    naive1 = 1.0 - np.exp(-cum_h1)
    return np.clip(cif1, 0.0, 1.0), np.clip(cif2, 0.0, 1.0), np.clip(naive1, 0.0, 1.0)


def piecewise_psa(
    lp1: np.ndarray,
    lp2: np.ndarray,
    f1: dict,
    f2: dict,
    horizon: float,
    n_draw: int = N_DRAW_PSA,
    seed: int = SEED,
    scale_h1: float = 1.0,
):
    """
    1,000-draw Monte Carlo probabilistic scenario analysis transporting exact published
    NSABP B-42 10-year piecewise NPH HRs, constant 10-year B-42 HR (0.72), and ATLAS RR (0.90).
    """
    rng = np.random.default_rng(seed)
    lp1 = np.asarray(lp1, float)
    lp2 = np.asarray(lp2, float)
    e1 = np.exp(lp1) * float(scale_h1)
    e2 = np.exp(lp2)
    t1, h1 = f1["jump_t"], f1["jump_h"]
    t2, h2 = f2["jump_t"], f2["jump_h"]
    m1 = t1 <= horizon + 1e-12
    m2 = t2 <= horizon + 1e-12
    times = np.unique(np.concatenate([t1[m1], t2[m2]]))
    h1m = {round(float(t), 8): float(h) for t, h in zip(t1, h1)}
    h2m = {round(float(t), 8): float(h) for t, h in zip(t2, h2)}

    # Point estimates
    c1_0, c2_0, n1_0 = integrate_cif_piecewise(lp1, lp2, f1, f2, horizon, [(999.0, 1.0)], scale_h1=scale_h1)
    c1_pw_pt, _, n1_pw_pt = integrate_cif_piecewise(
        lp1, lp2, f1, f2, horizon,
        [(B42_PW_1[0], B42_PW_1[1]), (B42_PW_2[0], B42_PW_2[1]), (B42_PW_3[0], B42_PW_3[1])],
        scale_h1=scale_h1,
    )
    c1_cn_pt, _, n1_cn_pt = integrate_cif_piecewise(
        lp1, lp2, f1, f2, horizon, [(999.0, B42_OVERALL_HR)], scale_h1=scale_h1
    )
    c1_at_pt, _, _ = integrate_cif_piecewise(
        lp1, lp2, f1, f2, horizon, [(999.0, ATLAS_RR)], scale_h1=scale_h1
    )

    # Sample log-HR draws independently across intervals
    def draw_hr(pt, lo, hi):
        se = (np.log(hi) - np.log(lo)) / (2 * 1.96)
        return np.exp(np.log(pt) + rng.normal(0.0, se, size=n_draw))

    hr1_d = draw_hr(B42_PW_1[1], B42_PW_1[2], B42_PW_1[3])
    hr2_d = draw_hr(B42_PW_2[1], B42_PW_2[2], B42_PW_2[3])
    hr3_d = draw_hr(B42_PW_3[1], B42_PW_3[2], B42_PW_3[3])
    hrc_d = draw_hr(B42_OVERALL_HR, B42_OVERALL_LO, B42_OVERALL_HI)
    hra_d = draw_hr(ATLAS_RR, ATLAS_RR_LO, ATLAS_RR_HI)

    def run_draws(mode: str):
        surv = np.ones((n_draw, e1.size))
        cif_tx = np.zeros((n_draw, e1.size))
        for t in times:
            key = round(float(t), 8)
            a = h1m.get(key, 0.0)
            b = h2m.get(key, 0.0)
            if mode == "pw":
                if t <= B42_PW_1[0] + 1e-12:
                    hrv = hr1_d
                elif t <= B42_PW_2[0] + 1e-12:
                    hrv = hr2_d
                else:
                    hrv = hr3_d
            elif mode == "const":
                hrv = hrc_d
            else:
                hrv = hra_d
            dh1 = hrv[:, None] * a * e1[None, :]
            dh2 = b * e2[None, :]
            tot = dh1 + dh2
            one_m = -np.expm1(-tot)
            use = tot > 1e-15
            sh = np.zeros_like(tot)
            sh[use] = dh1[use] / tot[use]
            cif_tx += surv * one_m * sh
            surv *= np.exp(-tot)
        return c1_0[None, :] - cif_tx

    arr_pw_draws = run_draws("pw")
    arr_cn_draws = run_draws("const")
    arr_at_draws = run_draws("atlas")

    # MA.17R clinical fracture excess (horizon-matched ~5-yr treatment window)
    ma17_pt = (MA17_FX_LET_N / MA17_FX_LET_D) - (MA17_FX_PBO_N / MA17_FX_PBO_D)
    p_let = rng.beta(MA17_FX_LET_N + 0.5, MA17_FX_LET_D - MA17_FX_LET_N + 0.5, size=n_draw)
    p_pbo = rng.beta(MA17_FX_PBO_N + 0.5, MA17_FX_PBO_D - MA17_FX_PBO_N + 0.5, size=n_draw)
    ma17_draws = p_let - p_pbo

    return {
        "cif1_base": c1_0,
        "cif2_base": c2_0,
        "naive1_base": n1_0,
        "arr_pw_point": c1_0 - c1_pw_pt,
        "arr_pw_naive_point": n1_0 - n1_pw_pt,
        "arr_pw_mean": arr_pw_draws.mean(axis=0),
        "arr_pw_p025": np.quantile(arr_pw_draws, 0.025, axis=0),
        "arr_pw_p975": np.quantile(arr_pw_draws, 0.975, axis=0),
        "arr_const_point": c1_0 - c1_cn_pt,
        "arr_const_naive_point": n1_0 - n1_cn_pt,
        "arr_const_mean": arr_cn_draws.mean(axis=0),
        "arr_atlas_point": c1_0 - c1_at_pt,
        "arr_atlas_mean": arr_at_draws.mean(axis=0),
        "p_pw_gt_ma17_pt": np.mean(arr_pw_draws > ma17_pt, axis=0),
        "p_pw_gt_ma17_prob": np.mean(arr_pw_draws > ma17_draws[:, None], axis=0),
        "p_const_gt_ma17_pt": np.mean(arr_cn_draws > ma17_pt, axis=0),
        "p_const_gt_ma17_prob": np.mean(arr_cn_draws > ma17_draws[:, None], axis=0),
        "ma17_fx_diff_point": float(ma17_pt),
    }


def age_node_support_grid(df: pd.DataFrame, time_col: str, horizon: float) -> list[dict]:
    rows = []
    for age in AGE_ORDER:
        for nv, nl in [(0.0, "N0"), (1.0, "N1"), (2.0, "N2plus")]:
            sub = df[(df["age_grp"] == age) & (df["nodal_cat"] == nv)]
            tm = sub[time_col].to_numpy(float)
            nr = int(np.sum(tm >= horizon - 1e-9)) if len(sub) else 0
            rows.append({
                "age_grp": age,
                "nodal": nl,
                "n": int(len(sub)),
                "max_followup": float(np.nanmax(tm)) if len(sub) else None,
                "n_risk": nr,
                "supported": bool(len(sub) and nr >= SUPPORT_AT_RISK),
            })
    return rows


def cause2_metrics(time, status, pred2, lp2, horizon):
    st_sw = np.where(status == 2, 1, np.where(status == 1, 2, 0))
    return u08.metric_bundle(time, st_sw, pred2, lp2, horizon)


def run_oof_all(df: pd.DataFrame, horizon: float, n_splits: int = 5, seed: int = SEED):
    """5-fold stratified OOF predictions for CTS5-CR, Parsim-4df, Naive CTS5, and Legacy-8df."""
    rng = np.random.default_rng(seed)
    n = len(df)
    st = df["_status"].to_numpy(int)
    tm = df["_time"].to_numpy(float)
    fold = np.empty(n, dtype=int)
    for s in (0, 1, 2):
        idx = np.flatnonzero(st == s)
        rng.shuffle(idx)
        fold[idx] = np.arange(idx.size) % n_splits

    out = {k: np.full(n, np.nan) for k in [
        "cts5cr_c1", "cts5cr_c2", "cts5cr_lp1", "cts5cr_lp2",
        "parsim4_c1", "parsim4_c2", "parsim4_lp1", "parsim4_lp2",
        "naive_cts5_c1", "cts5_cat_c1",
        "legacy8_c1", "legacy8_c2", "legacy8_lp1",
    ]}
    cat = df["cts5_cat"].astype(str).to_numpy()

    for k in range(n_splits):
        tr = df.loc[fold != k]
        te = df.loc[fold == k]
        tei = np.flatnonzero(fold == k)
        tri = np.flatnonzero(fold != k)
        t_tr, s_tr = tr["_time"].to_numpy(float), tr["_status"].to_numpy(int)
        kn = u08.make_knots(tr["age"])

        # Shared parsimonious cause-2 age-RCS model (2 df, unpenalized)
        f2_age = u08.fit_cox(X_age_rcs(tr, kn), t_tr, (s_tr == 2).astype(int), penalizer=0.0)
        l2_age = u08.linear_predictor(X_age_rcs(te, kn), f2_age)

        # 1. CTS5-CR (1 df cause 1 + 2 df cause 2, unpenalized)
        f1_cts = u08.fit_cox(X_cts5(tr), t_tr, (s_tr == 1).astype(int), penalizer=0.0)
        l1_cts = u08.linear_predictor(X_cts5(te), f1_cts)
        c1_cts, c2_cts = u08.integrate_cif(l1_cts, l2_age, f1_cts, f2_age, horizon)
        out["cts5cr_c1"][tei], out["cts5cr_c2"][tei] = c1_cts, c2_cts
        out["cts5cr_lp1"][tei], out["cts5cr_lp2"][tei] = l1_cts, l2_age

        # Naive CTS5 (ignoring competing mortality: 1 - exp(-H0_1(h) * exp(lp1)))
        h0_1 = float(f1_cts["jump_h"][f1_cts["jump_t"] <= horizon + 1e-12].sum())
        out["naive_cts5_c1"][tei] = 1.0 - np.exp(-h0_1 * np.exp(l1_cts))

        # 3-category CTS5 Aalen-Johansen risk
        out["cts5_cat_c1"][tei] = u08.cts5_category_risk(tm, st, cat, horizon, tri, tei)

        # 2. Parsim-4df (4 df cause 1 + 2 df cause 2, unpenalized)
        f1_p4 = u08.fit_cox(X_parsim4(tr), t_tr, (s_tr == 1).astype(int), penalizer=0.0)
        l1_p4 = u08.linear_predictor(X_parsim4(te), f1_p4)
        c1_p4, c2_p4 = u08.integrate_cif(l1_p4, l2_age, f1_p4, f2_age, horizon)
        out["parsim4_c1"][tei], out["parsim4_c2"][tei] = c1_p4, c2_p4
        out["parsim4_lp1"][tei], out["parsim4_lp2"][tei] = l1_p4, l2_age

        # 3. Legacy 8-df ridge diagnostic (EPV 6.5)
        f1_l8, f2_l8 = u08.fit_pair(u08.design_frame(tr, kn), t_tr, s_tr, penalizer=0.10)
        l1_l8, _, c1_l8, c2_l8 = u08.predict_pair(u08.design_frame(te, kn), f1_l8, f2_l8, horizon)
        out["legacy8_c1"][tei], out["legacy8_c2"][tei], out["legacy8_lp1"][tei] = c1_l8, c2_l8, l1_l8

    return out


def compute_dca_curve(time, status, preds_dict: dict[str, np.ndarray], horizon: float, thresholds: np.ndarray) -> pd.DataFrame:
    rows = []
    n = len(time)
    for pt in thresholds:
        row = {"threshold_pct": round(float(pt * 100.0), 2)}
        row["treat_all_nb_per1000"] = u08.ipcw_net_benefit(time, status, np.ones(n), horizon, float(pt)) * 1000.0
        row["treat_none_nb_per1000"] = 0.0
        for name, p in preds_dict.items():
            row[f"{name}_nb_per1000"] = u08.ipcw_net_benefit(time, status, p, horizon, float(pt)) * 1000.0
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    u08.self_tests()
    prep_sum = json.loads((RES / "cohort_prep_summary.json").read_text(encoding="utf-8"))
    who_sum = json.loads((RES / "who_2023_lifetable_summary.json").read_text(encoding="utf-8"))
    pre_base = {"cohort_flows": prep_sum["flows"], "nordic_concordance": prep_sum["nordic_concordance"], "total_patients_screened_all_profiles": who_sum["total_patients_screened_all_profiles"], "who_2023_lifetable_transport": who_sum["who_2023_lifetable_transport"]}

    # 1. Load harmonized landmark cohorts & verify strict >5.0 yr landmark inclusion
    sb = pd.read_csv(COH / "scanb_t5.csv")
    mb = pd.read_csv(COH / "metabric_t5.csv")
    tc0 = pd.read_csv(COH / "tcga_t0.csv")
    gs0 = pd.read_csv(COH / "gse20685_t0.csv")

    sb = sb[(sb["cr_rfi_time"] > 5.0) & (sb["os_yr"] > 5.0)].copy()
    sb["time_rfi"] = sb["cr_rfi_time"] - 5.0
    sb["status_rfi"] = sb["cr_rfi_status"].astype(int)
    sb["time_drfi"] = sb["cr_drfi_time"] - 5.0
    sb["status_drfi"] = sb["cr_drfi_status"].astype(int)
    sb = sb[(sb["time_drfi"] > 0) & sb["status_drfi"].notna()].copy()

    mb = mb[(mb["cr_rec_time"] > 5.0) & (mb["os_yr"] > 5.0)].copy()
    mb["time_rfs"] = mb["cr_rec_time"] - 5.0
    mb["status_rfs"] = mb["cr_rec_status"].astype(int)
    mb["time_csm"] = mb["cr_csm_time"] - 5.0
    mb["status_csm"] = mb["cr_csm_status"].astype(int)

    tc_gt5 = tc0[tc0["cr_csm_time"] > 5.0].copy()
    tc_gt5["time_csm"] = tc_gt5["cr_csm_time"] - 5.0
    tc_gt5["status_csm"] = tc_gt5["cr_csm_status"].astype(int)
    pre_prog = (tc_gt5["cr_pfs_status"] == 1) & (tc_gt5["cr_pfs_time"] <= 5.0)
    tc = tc_gt5[~pre_prog.fillna(False)].copy()

    gs_ge5_all = gs0[gs0["cr_rec_time"] >= 5.0].copy()
    gs_all = gs0[gs0["cr_rec_time"] > 5.0].copy()
    gs_all["time_rec"] = gs_all["cr_rec_time"] - 5.0
    gs_all["status_rec"] = gs_all["cr_rec_status"].astype(int)
    gse_excl_exact5_all = int(len(gs_ge5_all) - len(gs_all))

    # Primary GSE20685 restricted strictly to Kao et al. ER-positive/Luminal-enriched molecular subtypes (IV, V, VI)
    gs0_lum = gs0[gs0["luminal_kao"] == 1].copy()
    gs_ge5 = gs0_lum[gs0_lum["cr_rec_time"] >= 5.0].copy()
    gs = gs0_lum[gs0_lum["cr_rec_time"] > 5.0].copy()
    gs["time_rec"] = gs["cr_rec_time"] - 5.0
    gs["status_rec"] = gs["cr_rec_status"].astype(int)
    gse_excl_exact5 = int(len(gs_ge5) - len(gs))

    assert len(sb) == 2764 and len(mb) == 1011 and len(tc) == 133 and len(gs) == 160 and len(gs_all) == 240
    assert (len(sb) + len(mb) + len(tc) + len(gs)) == 4068
    assert float(sb["time_rfi"].min()) > 0 and float(mb["time_rfs"].min()) > 0
    print(f"[cohorts] Strict >5.0 yr ER+/luminal landmark verified: SCAN-B={len(sb)}, METABRIC={len(mb)}, TCGA={len(tc)}, GSE20685(Lum IV-VI)={len(gs)} (total=4,068; GSE20685 all-M0 sens={len(gs_all)})")

    # 2. Stratified Aalen-Johansen CIFs + 400-replicate percentile bootstrap CIs
    def by_age(df, tcol, scol, h):
        out = {"overall": u08.aj_at(df[tcol], df[scol], h), "by_age": {}}
        for ag in AGE_ORDER:
            sub = df[df["age_grp"] == ag]
            out["by_age"][ag] = u08.aj_at(sub[tcol], sub[scol], h)
        return out

    cif_audits = {
        "scanb_rfi_5y": by_age(sb, "time_rfi", "status_rfi", 5.0),
        "scanb_drfi_5y": by_age(sb, "time_drfi", "status_drfi", 5.0),
        "scanb_rfi_3y": by_age(sb, "time_rfi", "status_rfi", 3.0),
        "scanb_drfi_3y": by_age(sb, "time_drfi", "status_drfi", 3.0),
        "scanb_rfi_5y_0d_lock": by_age(sb, "time_rfi", "lm_status_0d", 5.0),
        "scanb_rfi_5y_90d_lock": by_age(sb, "time_rfi", "lm_status_90d", 5.0),
        "metabric_rfs_5y": by_age(mb, "time_rfs", "status_rfs", 5.0),
        "metabric_rfs_10y": by_age(mb, "time_rfs", "status_rfs", 10.0),
        "metabric_csm_5y": by_age(mb, "time_csm", "status_csm", 5.0),
        "metabric_csm_10y": by_age(mb, "time_csm", "status_csm", 10.0),
        "tcga_csm_5y_disease_free": u08.aj_at(tc["time_csm"], tc["status_csm"], 5.0),
        "tcga_csm_5y_including_prelandmark_progression": u08.aj_at(tc_gt5["time_csm"], tc_gt5["status_csm"], 5.0),
        "gse_rec_5y": u08.aj_at(gs["time_rec"], gs["status_rec"], 5.0),
        "gse_rec_5y_all_m0": u08.aj_at(gs_all["time_rec"], gs_all["status_rec"], 5.0),
    }

    rng_cif = np.random.default_rng(SEED + 999)
    def add_boot_ci(df, tcol, scol, h, block, n_rep=N_BOOT_CIF):
        def _run(sub_df, entry):
            ta, sa = sub_df[tcol].to_numpy(float), sub_df[scol].to_numpy(int)
            ns = len(ta)
            d1, d2, dk, db = [], [], [], []
            for _ in range(n_rep):
                idx = rng_cif.integers(0, ns, size=ns)
                e = u08.aj_at(ta[idx], sa[idx], h)
                if e["supported"]:
                    d1.append(e["cif1"]); d2.append(e["cif2"]); dk.append(e["km1"]); db.append(e["abs_bias"])
            c1, c2 = u08.percentile_ci(d1), u08.percentile_ci(d2)
            entry["cif1_boot_lo"], entry["cif1_boot_hi"] = c1["lo"], c1["hi"]
            entry["cif2_boot_lo"], entry["cif2_boot_hi"] = c2["lo"], c2["hi"]
        _run(df, block["overall"])
        for ag in AGE_ORDER:
            _run(df[df["age_grp"] == ag], block["by_age"][ag])

    add_boot_ci(sb, "time_rfi", "status_rfi", 5.0, cif_audits["scanb_rfi_5y"])
    add_boot_ci(sb, "time_drfi", "status_drfi", 5.0, cif_audits["scanb_drfi_5y"])
    add_boot_ci(sb, "time_rfi", "status_rfi", 3.0, cif_audits["scanb_rfi_3y"])
    add_boot_ci(sb, "time_drfi", "status_drfi", 3.0, cif_audits["scanb_drfi_3y"])
    add_boot_ci(mb, "time_rfs", "status_rfs", 5.0, cif_audits["metabric_rfs_5y"])
    add_boot_ci(mb, "time_rfs", "status_rfs", 10.0, cif_audits["metabric_rfs_10y"])
    add_boot_ci(mb, "time_csm", "status_csm", 10.0, cif_audits["metabric_csm_10y"])

    # Quantitative bias analysis: unrecorded recurrence prior to death in SCAN-B (no death certificates)
    rng_qba = np.random.default_rng(SEED + 777)
    qba_scanb = {}
    for lbl, sub_df, tcol, scol in [
        ("overall_rfi", sb, "time_rfi", "status_rfi"),
        ("gt75_rfi", sb[sb["age_grp"] == ">75"], "time_rfi", "status_rfi"),
        ("gt75_drfi", sb[sb["age_grp"] == ">75"], "time_drfi", "status_drfi"),
    ]:
        tm_s, st_s = sub_df[tcol].to_numpy(float), sub_df[scol].to_numpy(int)
        d_idx = np.flatnonzero(st_s == 2)
        qba_scanb[lbl] = {}
        for frac in (0.10, 0.20):
            c1s, c2s, rats = [], [], []
            for _ in range(500):
                st_m = st_s.copy()
                flip = rng_qba.random(d_idx.size) < frac
                st_m[d_idx[flip]] = 1
                e = u08.aj_at(tm_s, st_m, 5.0)
                if e["supported"] and np.isfinite(e["inv_ratio"]):
                    c1s.append(e["cif1"] * 100.0)
                    c2s.append(e["cif2"] * 100.0)
                    rats.append(e["inv_ratio"])
            qba_scanb[lbl][f"reclass_{int(frac * 100)}pct"] = {
                "cif1_mean_pct": float(np.mean(c1s)),
                "cif1_p025_pct": float(np.quantile(c1s, 0.025)),
                "cif1_p975_pct": float(np.quantile(c1s, 0.975)),
                "cif2_mean_pct": float(np.mean(c2s)),
                "cif2_p025_pct": float(np.quantile(c2s, 0.025)),
                "cif2_p975_pct": float(np.quantile(c2s, 0.975)),
                "ratio_median": float(np.median(rats)),
                "ratio_p025": float(np.quantile(rats, 0.025)),
                "ratio_p975": float(np.quantile(rats, 0.975)),
            }

    # Mature 2010-2013 SCAN-B subset
    m13 = sb[sb["mature_2010_2013"] == 1].copy()
    m13_all = u08.aj_at(m13["time_rfi"], m13["status_rfi"], 5.0)
    m13_by_age = {}
    for ag in AGE_ORDER:
        sub = m13[m13["age_grp"] == ag]
        e = u08.aj_at(sub["time_rfi"], sub["status_rfi"], 5.0)
        m13_by_age[ag] = e
    sensitivity_mature = {
        "n": int(len(m13)),
        "median_postlandmark_years": float(m13["time_rfi"].median()),
        "n_risk_at_5y": m13_all["n_risk"],
        "overall": m13_all,
        "by_age": m13_by_age,
    }

    # 3. 12-Cell Age x Node Support Grids (SCAN-B 5y, METABRIC 5y & 10y)
    supp_scanb_5y = age_node_support_grid(sb, "time_drfi", 5.0)
    supp_met_5y = age_node_support_grid(mb, "time_rfs", 5.0)
    supp_met_10y = age_node_support_grid(mb, "time_rfs", 10.0)
    support_key_sb = {(r["age_grp"], r["nodal"]): r["supported"] for r in supp_scanb_5y}
    support_key_mb10 = {(r["age_grp"], r["nodal"]): r["supported"] for r in supp_met_10y}

    # Export Aalen-Johansen CIF curves for Figure 1 & Figure S1
    crows = []
    for ag in AGE_ORDER:
        sub = sb[sb["age_grp"] == ag]
        for row in u08.aj_curve(sub["time_rfi"], sub["status_rfi"], np.round(np.arange(0, 5.01, 0.25), 2)):
            row.update({"cohort": "SCANB", "endpoint": "RFI", "group": ag}); crows.append(row)
        for row in u08.aj_curve(sub["time_drfi"], sub["status_drfi"], np.round(np.arange(0, 5.01, 0.25), 2)):
            row.update({"cohort": "SCANB", "endpoint": "DRFI", "group": ag}); crows.append(row)
        subm = mb[mb["age_grp"] == ag]
        for row in u08.aj_curve(subm["time_rfs"], subm["status_rfs"], np.round(np.arange(0, 10.01, 0.5), 2)):
            row.update({"cohort": "METABRIC", "endpoint": "RFS", "group": ag}); crows.append(row)
    pd.DataFrame(crows).to_csv(CURVE / "age_cif_curves.csv", index=False)

    # 4. Complete-case modeling frames
    dev_dr = u08.prepare_model_frame(sb, sb["time_drfi"], sb["status_drfi"])
    dev_rfi = u08.prepare_model_frame(sb, sb["time_rfi"], sb["status_rfi"])
    ext = u08.prepare_model_frame(mb, mb["time_rfs"], mb["status_rfs"])
    assert len(dev_dr) == 2413 and len(dev_rfi) == 2413 and len(ext) == 927

    kn_sb = u08.make_knots(dev_dr["age"])
    kn_mb = u08.make_knots(ext["age"])

    # Fit full-cohort parsimonious models (UNPENALIZED, exact parity with R survival::coxph)
    # SCAN-B DRFi (53 total / 52 5-yr distant events; 83 total / 82 5-yr competing deaths)
    f1_dr_cts = u08.fit_cox(X_cts5(dev_dr), dev_dr["_time"].to_numpy(float), (dev_dr["_status"] == 1).astype(int), penalizer=0.0)
    f1_dr_p4 = u08.fit_cox(X_parsim4(dev_dr), dev_dr["_time"].to_numpy(float), (dev_dr["_status"] == 1).astype(int), penalizer=0.0)
    f2_dr_age = u08.fit_cox(X_age_rcs(dev_dr, kn_sb), dev_dr["_time"].to_numpy(float), (dev_dr["_status"] == 2).astype(int), penalizer=0.0)
    # Age decomposition model (cause-1 adjusted for N1/N2+/size/grade; cause-2 2-df age RCS)
    f1_dr_agedec = u08.fit_cox(X_age_decomp(dev_dr, kn_sb), dev_dr["_time"].to_numpy(float), (dev_dr["_status"] == 1).astype(int), penalizer=0.0)

    # SCAN-B RFI (75 total / 73 5-yr recurrences; 83 total / 82 5-yr competing deaths)
    f1_rfi_cts = u08.fit_cox(X_cts5(dev_rfi), dev_rfi["_time"].to_numpy(float), (dev_rfi["_status"] == 1).astype(int), penalizer=0.0)
    f1_rfi_p4 = u08.fit_cox(X_parsim4(dev_rfi), dev_rfi["_time"].to_numpy(float), (dev_rfi["_status"] == 1).astype(int), penalizer=0.0)
    f2_rfi_age = u08.fit_cox(X_age_rcs(dev_rfi, kn_sb), dev_rfi["_time"].to_numpy(float), (dev_rfi["_status"] == 2).astype(int), penalizer=0.0)
    f1_rfi_l8, f2_rfi_l8 = u08.fit_pair(u08.design_frame(dev_rfi, kn_sb), dev_rfi["_time"].to_numpy(float), dev_rfi["_status"].to_numpy(int), penalizer=0.10)

    # METABRIC RFS (230 total / 136 5-yr / 203 10-yr recurrences; 91 5-yr / 174 10-yr other-cause deaths)
    f1_mb_cts = u08.fit_cox(X_cts5(ext), ext["_time"].to_numpy(float), (ext["_status"] == 1).astype(int), penalizer=0.0)
    f1_mb_p4 = u08.fit_cox(X_parsim4(ext), ext["_time"].to_numpy(float), (ext["_status"] == 1).astype(int), penalizer=0.0)
    f2_mb_age = u08.fit_cox(X_age_rcs(ext, kn_mb), ext["_time"].to_numpy(float), (ext["_status"] == 2).astype(int), penalizer=0.0)

    # Apparent joint CIF coherence checks
    c1_sb_cts, c2_sb_cts = u08.integrate_cif(u08.linear_predictor(X_cts5(dev_dr), f1_dr_cts), u08.linear_predictor(X_age_rcs(dev_dr, kn_sb), f2_dr_age), f1_dr_cts, f2_dr_age, 5.0)
    c1_sb_p4, c2_sb_p4 = u08.integrate_cif(u08.linear_predictor(X_parsim4(dev_dr), f1_dr_p4), u08.linear_predictor(X_age_rcs(dev_dr, kn_sb), f2_dr_age), f1_dr_p4, f2_dr_age, 5.0)
    assert float(np.max(c1_sb_cts + c2_sb_cts)) <= 1.0 and float(np.max(c1_sb_p4 + c2_sb_p4)) <= 1.0

    # 5. Internal 5-fold OOF Validation in SCAN-B DRFi (n=2,413) & METABRIC 10y (n=927)
    oof_sb = run_oof_all(dev_dr, 5.0, n_splits=5, seed=SEED)
    t_dr, s_dr = dev_dr["_time"].to_numpy(float), dev_dr["_status"].to_numpy(int)
    cts_sc_dr = dev_dr["cts5_score"].to_numpy(float)

    scanb_internal = {
        "n": int(len(dev_dr)),
        "events_total": int((s_dr == 1).sum()),
        "events_5y": int(((s_dr == 1) & (t_dr <= 5.0)).sum()),
        "competing_total": int((s_dr == 2).sum()),
        "competing_5y": int(((s_dr == 2) & (t_dr <= 5.0)).sum()),
        "epv_cts5_cr_cause1": round(float((s_dr == 1).sum() / 1.0), 2),
        "epv_parsim4_cause1": round(float((s_dr == 1).sum() / 4.0), 2),
        "epv_age_rcs_cause2": round(float((s_dr == 2).sum() / 2.0), 2),
        "epv_legacy8_cause1": round(float(((s_dr == 1) & (t_dr <= 5.0)).sum() / 8.0), 2),
        "cts5_cr_oof": u08.metric_bundle(t_dr, s_dr, oof_sb["cts5cr_c1"], oof_sb["cts5cr_lp1"], 5.0),
        "cts5_cr_cause2_oof": cause2_metrics(t_dr, s_dr, oof_sb["cts5cr_c2"], oof_sb["cts5cr_lp2"], 5.0),
        "parsim4_oof": u08.metric_bundle(t_dr, s_dr, oof_sb["parsim4_c1"], oof_sb["parsim4_lp1"], 5.0),
        "parsim4_cause2_oof": cause2_metrics(t_dr, s_dr, oof_sb["parsim4_c2"], oof_sb["parsim4_lp2"], 5.0),
        "legacy8_oof": u08.metric_bundle(t_dr, s_dr, oof_sb["legacy8_c1"], oof_sb["legacy8_lp1"], 5.0),
        "cts5_3cat_oof": {
            "c_index": u08.uno_cindex(t_dr, s_dr, oof_sb["cts5_cat_c1"], 5.0),
            "wolbers_c_index": u08.wolbers_cindex(t_dr, s_dr, oof_sb["cts5_cat_c1"], 5.0),
            "brier": u08.ipcw_brier(t_dr, s_dr, oof_sb["cts5_cat_c1"], 5.0),
        },
        "cts5_continuous": {
            "c_index": u08.uno_cindex(t_dr, s_dr, cts_sc_dr, 5.0),
            "wolbers_c_index": u08.wolbers_cindex(t_dr, s_dr, cts_sc_dr, 5.0),
            "auc_on_drfi": u08.uncensored_auc(t_dr, s_dr, cts_sc_dr, 5.0),
            "auc_on_rfi_same_patients": u08.uncensored_auc(dev_dr["time_rfi"].to_numpy(float), dev_dr["status_rfi"].to_numpy(int), cts_sc_dr, 5.0),
            "c_index_proxy_low": u08.uno_cindex(t_dr, s_dr, dev_dr["cts5_score_low"].to_numpy(float), 5.0),
            "c_index_proxy_high": u08.uno_cindex(t_dr, s_dr, dev_dr["cts5_score_high"].to_numpy(float), 5.0),
        },
        "max_cif_sum_cts5cr": float(np.max(c1_sb_cts + c2_sb_cts)),
        "max_cif_sum_parsim4": float(np.max(c1_sb_p4 + c2_sb_p4)),
    }

    # CTS5 strata breakdown in SCAN-B (DRFi) and METABRIC (5y & 10y RFS)
    def cts5_strata_audit(df, t_arr, s_arr, horizon, seed_off=0):
        out = {}
        cat = df["cts5_cat"].astype(str).to_numpy()
        for lvl in ["Low", "Intermediate", "High"]:
            m = cat == lvl
            e = u08.aj_at(t_arr[m], s_arr[m], horizon)
            rg = np.random.default_rng(SEED + 31 + seed_off + len(lvl))
            idx = np.flatnonzero(m)
            d1, d2 = [], []
            for _ in range(N_BOOT_CIF):
                tk = rg.choice(idx, size=idx.size, replace=True)
                eb = u08.aj_at(t_arr[tk], s_arr[tk], horizon)
                if eb["supported"]:
                    d1.append(eb["cif1"]); d2.append(eb["cif2"])
            ci1, ci2 = u08.percentile_ci(d1), u08.percentile_ci(d2)
            e["cif1_boot_lo"], e["cif1_boot_hi"] = ci1["lo"], ci1["hi"]
            e["cif2_boot_lo"], e["cif2_boot_hi"] = ci2["lo"], ci2["hi"]
            out[lvl] = e
        return out

    cts5_groups_scanb = cts5_strata_audit(dev_dr, t_dr, s_dr, 5.0, 0)
    et, es = ext["_time"].to_numpy(float), ext["_status"].to_numpy(int)
    cts5_groups_met_5y = cts5_strata_audit(ext, et, es, 5.0, 100)
    cts5_groups_met_10y = cts5_strata_audit(ext, et, es, 10.0, 200)

    # 6. Bidirectional Locked External Validation & Cross-Fitted Baseline-and-Slope Recalibration
    def crossfit_recal_full(time, status, lp1, lp2, horizon, n_splits=5, seed=SEED):
        """Cross-fitted paired cause-specific baseline-and-slope recalibration returning O/E, C, Brier, and post-recal slope."""
        rng_r = np.random.default_rng(seed)
        n = len(time)
        fold = np.empty(n, dtype=int)
        for s in (0, 1, 2):
            idx = np.flatnonzero(status == s)
            rng_r.shuffle(idx)
            fold[idx] = np.arange(idx.size) % n_splits
        pred = np.full(n, np.nan)
        lp1_recal = np.full(n, np.nan)
        for k in range(n_splits):
            te = np.flatnonzero(fold == k)
            tr = np.flatnonzero(fold != k)
            if te.size == 0 or (status[tr] == 1).sum() < 8 or (status[tr] == 2).sum() < 8:
                continue
            f1 = u08.fit_cox(lp1[tr].reshape(-1, 1), time[tr], (status[tr] == 1).astype(int), penalizer=0.0)
            f2 = u08.fit_cox(lp2[tr].reshape(-1, 1), time[tr], (status[tr] == 2).astype(int), penalizer=0.0)
            l1_te = u08.linear_predictor(lp1[te].reshape(-1, 1), f1)
            l2_te = u08.linear_predictor(lp2[te].reshape(-1, 1), f2)
            cif1, _ = u08.integrate_cif(l1_te, l2_te, f1, f2, horizon)
            pred[te] = cif1
            lp1_recal[te] = l1_te
        ok = np.isfinite(pred)
        oe = u08.observed_expected(time[ok], status[ok], pred[ok], horizon)
        sl = u08.calibration_slope(lp1_recal[ok], time[ok], status[ok], horizon)
        return {
            "n": int(ok.sum()),
            "oe_ratio": oe["oe_ratio"],
            "observed_cif": oe["observed"],
            "mean_predicted": oe["expected"],
            "brier": u08.ipcw_brier(time[ok], status[ok], pred[ok], horizon),
            "c_index": u08.uno_cindex(time[ok], status[ok], pred[ok], horizon),
            "wolbers_c_index": u08.wolbers_cindex(time[ok], status[ok], pred[ok], horizon),
            "post_recal_slope": sl["slope"],
            "post_recal_slope_lo": sl["lo"],
            "post_recal_slope_hi": sl["hi"],
        }

    # Direction 1: Locked SCAN-B RFI -> METABRIC RFS (n=927)
    l1_e_cts = u08.linear_predictor(X_cts5(ext), f1_rfi_cts)
    l1_e_p4 = u08.linear_predictor(X_parsim4(ext), f1_rfi_p4)
    l2_e_age = u08.linear_predictor(X_age_rcs(ext, kn_sb), f2_rfi_age)
    c1_e_cts, c2_e_cts = u08.integrate_cif(l1_e_cts, l2_e_age, f1_rfi_cts, f2_rfi_age, 5.0)
    c1_e_p4, c2_e_p4 = u08.integrate_cif(l1_e_p4, l2_e_age, f1_rfi_p4, f2_rfi_age, 5.0)
    l1_e_l8, l2_e_l8, c1_e_l8, c2_e_l8 = u08.predict_pair(u08.design_frame(ext, kn_sb), f1_rfi_l8, f2_rfi_l8, 5.0)

    # Same-window 5-yr truncated fit sensitivity explaining locked CTS5-CR slopes (1.41 vs 0.83)
    t_rfi_5, s_rfi_5 = u08.admin_outcome(dev_rfi["_time"].to_numpy(float), dev_rfi["_status"].to_numpy(int), 5.0)
    et_5, es_5 = u08.admin_outcome(et, es, 5.0)
    f1_rfi_cts_5y = u08.fit_cox(X_cts5(dev_rfi), t_rfi_5, (s_rfi_5 == 1).astype(int), penalizer=0.0)
    f1_mb_cts_5y = u08.fit_cox(X_cts5(ext), et_5, (es_5 == 1).astype(int), penalizer=0.0)
    slope_window_audit = {
        "beta_cts5_scanb_rfi_full": float(f1_rfi_cts["beta"][0] / f1_rfi_cts["sd"][0]),
        "beta_cts5_scanb_rfi_5y": float(f1_rfi_cts_5y["beta"][0] / f1_rfi_cts_5y["sd"][0]),
        "beta_cts5_scanb_drfi_full": float(f1_dr_cts["beta"][0] / f1_dr_cts["sd"][0]),
        "beta_cts5_metabric_rfs_full_24p6y": float(f1_mb_cts["beta"][0] / f1_mb_cts["sd"][0]),
        "beta_cts5_metabric_rfs_5y": float(f1_mb_cts_5y["beta"][0] / f1_mb_cts_5y["sd"][0]),
        "dir1_same_window_5y_slope": u08.calibration_slope(u08.linear_predictor(X_cts5(ext), f1_rfi_cts_5y), et, es, 5.0),
        "dir2_same_window_5y_rfi_slope": u08.calibration_slope(u08.linear_predictor(X_cts5(dev_rfi), f1_mb_cts_5y), dev_rfi["_time"].to_numpy(float), dev_rfi["_status"].to_numpy(int), 5.0),
        "dir2_same_window_5y_drfi_slope": u08.calibration_slope(u08.linear_predictor(X_cts5(dev_dr), f1_mb_cts_5y), t_dr, s_dr, 5.0),
    }

    dir1_scanb_to_metabric = {
        "n": int(len(ext)),
        "cts5_cr_frozen_5y": u08.metric_bundle(et, es, c1_e_cts, l1_e_cts, 5.0),
        "cts5_cr_cause2_frozen_5y": cause2_metrics(et, es, c2_e_cts, l2_e_age, 5.0),
        "cts5_cr_slope_10y": u08.calibration_slope(l1_e_cts, et, es, 10.0),
        "cts5_cr_crossfit_recal_5y": crossfit_recal_full(et, es, l1_e_cts, l2_e_age, 5.0),
        "cts5_cr_quintiles_frozen": u08.quantile_table(et, es, c1_e_cts, 5.0),
        "parsim4_frozen_5y": u08.metric_bundle(et, es, c1_e_p4, l1_e_p4, 5.0),
        "parsim4_slope_10y": u08.calibration_slope(l1_e_p4, et, es, 10.0),
        "parsim4_crossfit_recal_5y": crossfit_recal_full(et, es, l1_e_p4, l2_e_age, 5.0),
        "parsim4_quintiles_frozen": u08.quantile_table(et, es, c1_e_p4, 5.0),
        "legacy8_frozen_5y": u08.metric_bundle(et, es, c1_e_l8, l1_e_l8, 5.0),
        "legacy8_slope_10y": u08.calibration_slope(l1_e_l8, et, es, 10.0),
        "cts5_continuous": {
            "c_index_5y": u08.uno_cindex(et, es, ext["cts5_score"].to_numpy(float), 5.0),
            "wolbers_c_index_5y": u08.wolbers_cindex(et, es, ext["cts5_score"].to_numpy(float), 5.0),
            "c_index_10y": u08.uno_cindex(et, es, ext["cts5_score"].to_numpy(float), 10.0),
            "wolbers_c_index_10y": u08.wolbers_cindex(et, es, ext["cts5_score"].to_numpy(float), 10.0),
        },
        "max_cif_sum_cts5cr": float(np.max(c1_e_cts + c2_e_cts)),
        "max_cif_sum_parsim4": float(np.max(c1_e_p4 + c2_e_p4)),
    }

    # Direction 2: Locked METABRIC RFS -> SCAN-B RFI & SCAN-B DRFi (n=2,413)
    t_rfi, s_rfi = dev_rfi["_time"].to_numpy(float), dev_rfi["_status"].to_numpy(int)
    l1_s_cts = u08.linear_predictor(X_cts5(dev_rfi), f1_mb_cts)
    l1_s_p4 = u08.linear_predictor(X_parsim4(dev_rfi), f1_mb_p4)
    l2_s_age = u08.linear_predictor(X_age_rcs(dev_rfi, kn_mb), f2_mb_age)
    c1_s_cts, c2_s_cts = u08.integrate_cif(l1_s_cts, l2_s_age, f1_mb_cts, f2_mb_age, 5.0)
    c1_s_p4, c2_s_p4 = u08.integrate_cif(l1_s_p4, l2_s_age, f1_mb_p4, f2_mb_age, 5.0)

    dir2_metabric_to_scanb = {
        "n": int(len(dev_rfi)),
        "cts5_cr_frozen_rfi_5y": u08.metric_bundle(t_rfi, s_rfi, c1_s_cts, l1_s_cts, 5.0),
        "cts5_cr_frozen_drfi_5y": u08.metric_bundle(t_dr, s_dr, c1_s_cts, l1_s_cts, 5.0),
        "cts5_cr_cause2_frozen_5y": cause2_metrics(t_rfi, s_rfi, c2_s_cts, l2_s_age, 5.0),
        "cts5_cr_crossfit_recal_rfi_5y": crossfit_recal_full(t_rfi, s_rfi, l1_s_cts, l2_s_age, 5.0),
        "cts5_cr_crossfit_recal_drfi_5y": crossfit_recal_full(t_dr, s_dr, l1_s_cts, l2_s_age, 5.0),
        "cts5_cr_quintiles_rfi_frozen": u08.quantile_table(t_rfi, s_rfi, c1_s_cts, 5.0),
        "parsim4_frozen_rfi_5y": u08.metric_bundle(t_rfi, s_rfi, c1_s_p4, l1_s_p4, 5.0),
        "parsim4_frozen_drfi_5y": u08.metric_bundle(t_dr, s_dr, c1_s_p4, l1_s_p4, 5.0),
        "parsim4_crossfit_recal_rfi_5y": crossfit_recal_full(t_rfi, s_rfi, l1_s_p4, l2_s_age, 5.0),
        "slope_window_audit": slope_window_audit,
    }

    # 6B. Full CTS5+Age Evaluable SCAN-B Validation (n=2,653; recovering 240 women without chemo/PR),
    #     3-Year Post-Landmark Maturity Window, Mature 2010-2013 OOF, Conditional IPCW & CTS5 Construction Sensitivities
    sb_2653 = sb[sb["age"].notna() & sb["cts5_score"].notna()].copy().reset_index(drop=True)
    sb_2653["_time"] = sb_2653["time_drfi"]; sb_2653["_status"] = sb_2653["status_drfi"]
    t26_dr, s26_dr = sb_2653["time_drfi"].to_numpy(float), sb_2653["status_drfi"].to_numpy(int)
    t26_rfi, s26_rfi = sb_2653["time_rfi"].to_numpy(float), sb_2653["status_rfi"].to_numpy(int)

    def run_oof_parsim_only(df, horizon, n_splits=5, seed=SEED):
        rng_p = np.random.default_rng(seed)
        n = len(df); st = df["_status"].to_numpy(int); fold = np.empty(n, dtype=int)
        for s in (0, 1, 2):
            idx = np.flatnonzero(st == s); rng_p.shuffle(idx); fold[idx] = np.arange(idx.size) % n_splits
        out = {k: np.full(n, np.nan) for k in ["cts5cr_c1", "cts5cr_c2", "cts5cr_lp1", "cts5cr_lp2", "parsim4_c1", "parsim4_c2", "parsim4_lp1"]}
        for k in range(n_splits):
            tr, te = df.loc[fold != k], df.loc[fold == k]; tei = np.flatnonzero(fold == k)
            t_tr, s_tr = tr["_time"].to_numpy(float), tr["_status"].to_numpy(int)
            kn = u08.make_knots(tr["age"])
            f2 = u08.fit_cox(X_age_rcs(tr, kn), t_tr, (s_tr == 2).astype(int), penalizer=0.0)
            l2 = u08.linear_predictor(X_age_rcs(te, kn), f2)
            f1c = u08.fit_cox(X_cts5(tr), t_tr, (s_tr == 1).astype(int), penalizer=0.0)
            l1c = u08.linear_predictor(X_cts5(te), f1c)
            c1c, c2c = u08.integrate_cif(l1c, l2, f1c, f2, horizon)
            out["cts5cr_c1"][tei], out["cts5cr_c2"][tei], out["cts5cr_lp1"][tei], out["cts5cr_lp2"][tei] = c1c, c2c, l1c, l2
            f1p = u08.fit_cox(X_parsim4(tr), t_tr, (s_tr == 1).astype(int), penalizer=0.0)
            l1p = u08.linear_predictor(X_parsim4(te), f1p)
            c1p, c2p = u08.integrate_cif(l1p, l2, f1p, f2, horizon)
            out["parsim4_c1"][tei], out["parsim4_c2"][tei], out["parsim4_lp1"][tei] = c1p, c2p, l1p
        return out

    oof_sb3 = run_oof_all(dev_dr, 3.0, n_splits=5, seed=SEED)
    oof_2653_5y = run_oof_parsim_only(sb_2653, 5.0, n_splits=5, seed=SEED)
    oof_2653_3y = run_oof_parsim_only(sb_2653, 3.0, n_splits=5, seed=SEED)
    l1_26_cts = u08.linear_predictor(X_cts5(sb_2653), f1_mb_cts)
    l2_26_age = u08.linear_predictor(X_age_rcs(sb_2653, kn_mb), f2_mb_age)
    c1_26_cts, c2_26_cts = u08.integrate_cif(l1_26_cts, l2_26_age, f1_mb_cts, f2_mb_age, 5.0)

    # Mature 2010-2013 SCAN-B OOF & DCA (n=1,445)
    m13_dr = dev_dr[dev_dr["mature_2010_2013"] == 1].reset_index(drop=True)
    tm13, sm13 = m13_dr["_time"].to_numpy(float), m13_dr["_status"].to_numpy(int)
    oof_m13 = run_oof_all(m13_dr, 5.0, n_splits=5, seed=SEED)
    G_m13 = u08.km_censoring_left(tm13, sm13)
    dca_m13_df = compute_dca_curve(
        tm13, sm13,
        {"cts5_cr": oof_m13["cts5cr_c1"], "parsim4": oof_m13["parsim4_c1"], "naive_cts5": oof_m13["naive_cts5_c1"]},
        5.0, np.arange(0.01, 0.125, 0.005)
    )

    # Conditional IPCW censoring G(t | age) & G(t | ref_year, age) + weight truncation (cap 10 / cap 5)
    def eval_ipcw_spec(df, time, status, pred, horizon, cols, w_cap=None):
        if cols is None:
            G = u08.km_censoring_left(time, status)
            g_t, g_h = G(time), G(np.full(len(time), horizon))
        else:
            X_c = np.column_stack([df[c].to_numpy(float) for c in cols])
            fc = u08.fit_cox(X_c, time, (status == 0).astype(int), penalizer=0.0)
            lp_c = u08.linear_predictor(X_c, fc)
            jt, jh = fc["jump_t"], fc["jump_h"]
            cum_h0 = np.cumsum(jh)
            def _eval_g(etm):
                pos = np.searchsorted(jt, etm, side="left") - 1
                H0 = np.where(pos >= 0, cum_h0[np.clip(pos, 0, len(cum_h0) - 1)], 0.0)
                return np.maximum(np.exp(-H0 * np.exp(lp_c)), 1e-3)
            g_t, g_h = _eval_g(time), _eval_g(np.full(len(time), horizon))
        y = ((status == 1) & (time <= horizon)).astype(float)
        w = np.zeros(len(time))
        early = (time <= horizon) & (status != 0)
        late = time > horizon
        w[early] = 1.0 / g_t[early]
        w[late] = 1.0 / g_h[late]
        if w_cap is not None:
            w = np.minimum(w, w_cap)
        brier = float(np.sum(w * (y - pred) ** 2) / len(time))
        events = np.flatnonzero((status == 1) & (time <= horizon) & (time > 0))
        num, den = 0.0, 0.0
        for i in events:
            later = np.flatnonzero(time > time[i])
            if later.size == 0:
                continue
            inv_g = 1.0 / g_t[i]
            if w_cap is not None:
                inv_g = min(inv_g, w_cap)
            wt = inv_g ** 2
            num += wt * (np.sum(pred[i] > pred[later]) + 0.5 * np.sum(pred[i] == pred[later]))
            den += wt * later.size
        cidx = float(num / den) if den > 0 else np.nan
        nbs = {}
        for pt in (0.03, 0.05):
            treat = pred >= pt; odds = pt / (1.0 - pt)
            wt_t = np.minimum(1.0 / g_t, w_cap) if w_cap else (1.0 / g_t)
            wt_h = np.minimum(1.0 / g_h, w_cap) if w_cap else (1.0 / g_h)
            e1 = (time <= horizon) & (status == 1)
            e2 = (time <= horizon) & (status == 2)
            nb = (np.sum(treat[e1] * wt_t[e1]) - odds * np.sum(treat[e2] * wt_t[e2]) - odds * np.sum(treat[late] * wt_h[late])) / len(time) * 1000.0
            nbs[f"{int(pt*100)}pct"] = float(nb)
        return {
            "c_index": cidx, "brier": brier,
            "max_weight": float(w.max()), "sum_w_over_n": float(w.sum() / len(time)),
            "nb_per1000": nbs,
        }

    ipcw_sensitivity = {
        "scanb_5y_uncond_km": eval_ipcw_spec(dev_dr, t_dr, s_dr, oof_sb["cts5cr_c1"], 5.0, None, None),
        "scanb_5y_cond_age": eval_ipcw_spec(dev_dr, t_dr, s_dr, oof_sb["cts5cr_c1"], 5.0, ["age"], None),
        "scanb_5y_uncond_cap10": eval_ipcw_spec(dev_dr, t_dr, s_dr, oof_sb["cts5cr_c1"], 5.0, None, 10.0),
        "scanb_5y_uncond_cap5": eval_ipcw_spec(dev_dr, t_dr, s_dr, oof_sb["cts5cr_c1"], 5.0, None, 5.0),
        "scanb_5y_cond_refyear_age": eval_ipcw_spec(dev_dr, t_dr, s_dr, oof_sb["cts5cr_c1"], 5.0, ["ref_year", "age"], None),
        "scanb_5y_cond_refyear_age_cap10": eval_ipcw_spec(dev_dr, t_dr, s_dr, oof_sb["cts5cr_c1"], 5.0, ["ref_year", "age"], 10.0),
        "scanb_3y_uncond_km": eval_ipcw_spec(dev_dr, t_dr, s_dr, oof_sb3["cts5cr_c1"], 3.0, None, None),
        "scanb_3y_cond_refyear_age": eval_ipcw_spec(dev_dr, t_dr, s_dr, oof_sb3["cts5cr_c1"], 3.0, ["ref_year", "age"], None),
        "scanb_3y_cond_refyear_age_cap5": eval_ipcw_spec(dev_dr, t_dr, s_dr, oof_sb3["cts5cr_c1"], 3.0, ["ref_year", "age"], 5.0),
        "scanb_mature_2010_2013_uncond_km": eval_ipcw_spec(m13_dr, tm13, sm13, oof_m13["cts5cr_c1"], 5.0, None, None),
        "scanb_mature_2010_2013_cond_refyear_age": eval_ipcw_spec(m13_dr, tm13, sm13, oof_m13["cts5cr_c1"], 5.0, ["ref_year", "age"], None),
    }

    # CTS5 construction sensitivity (30 mm size cap & SCAN-B age-band midpoint +/- 2 yr)
    def _cts5_raw(nodes, sz, gr, ag):
        return 0.438 * nodes + 0.988 * (0.093 * sz - 0.001 * (sz ** 2) + 0.375 * gr + 0.017 * ag)
    cts5_construction_sens = {
        "scanb_gt30mm_n": int((dev_dr["size_mm"] > 30.0).sum()),
        "scanb_primary_30mm_cap_c": u08.uno_cindex(t_dr, s_dr, cts_sc_dr, 5.0),
        "scanb_uncapped_size_c": u08.uno_cindex(t_dr, s_dr, _cts5_raw(dev_dr["nodes_cts5_proxy"], dev_dr["size_mm"], dev_dr["grade"], dev_dr["age"]), 5.0),
        "scanb_age_lower_edge_c": u08.uno_cindex(t_dr, s_dr, _cts5_raw(dev_dr["nodes_cts5_proxy"], np.clip(dev_dr["size_mm"], 0, 30), dev_dr["grade"], dev_dr["age"] - 2.0), 5.0),
        "scanb_age_upper_edge_c": u08.uno_cindex(t_dr, s_dr, _cts5_raw(dev_dr["nodes_cts5_proxy"], np.clip(dev_dr["size_mm"], 0, 30), dev_dr["grade"], dev_dr["age"] + 2.0), 5.0),
        "metabric_gt30mm_n": int((ext["size_mm"] > 30.0).sum()),
        "metabric_primary_30mm_cap_5y_c": u08.uno_cindex(et, es, ext["cts5_score"].to_numpy(float), 5.0),
        "metabric_uncapped_size_5y_c": u08.uno_cindex(et, es, _cts5_raw(ext["nodes_cts5"], ext["size_mm"], ext["grade"], ext["age"]), 5.0),
    }

    G_sb3 = u08.km_censoring_left(t_dr, s_dr)
    scanb_expanded_and_maturity = {
        "scanb_3y_oof_n2413": {
            "g_3y": float(G_sb3(np.array([3.0]))[0]),
            "cts5_cr_oof": u08.metric_bundle(t_dr, s_dr, oof_sb3["cts5cr_c1"], oof_sb3["cts5cr_lp1"], 3.0),
            "cts5_cr_cause2_oof": cause2_metrics(t_dr, s_dr, oof_sb3["cts5cr_c2"], oof_sb3["cts5cr_lp2"], 3.0),
            "parsim4_oof": u08.metric_bundle(t_dr, s_dr, oof_sb3["parsim4_c1"], oof_sb3["parsim4_lp1"], 3.0),
        },
        "scanb_full_evaluable_n2653": {
            "n": int(len(sb_2653)),
            "recovered_n": int(len(sb_2653) - len(dev_dr)),
            "events_drfi_total": int((s26_dr == 1).sum()),
            "events_drfi_5y": int(((s26_dr == 1) & (t26_dr <= 5.0)).sum()),
            "events_rfi_total": int((s26_rfi == 1).sum()),
            "competing_total": int((s26_dr == 2).sum()),
            "competing_5y": int(((s26_dr == 2) & (t26_dr <= 5.0)).sum()),
            "cts5_cr_oof_5y": u08.metric_bundle(t26_dr, s26_dr, oof_2653_5y["cts5cr_c1"], oof_2653_5y["cts5cr_lp1"], 5.0),
            "cts5_cr_cause2_oof_5y": cause2_metrics(t26_dr, s26_dr, oof_2653_5y["cts5cr_c2"], oof_2653_5y["cts5cr_lp2"], 5.0),
            "parsim4_oof_5y": u08.metric_bundle(t26_dr, s26_dr, oof_2653_5y["parsim4_c1"], oof_2653_5y["parsim4_lp1"], 5.0),
            "cts5_cr_oof_3y": u08.metric_bundle(t26_dr, s26_dr, oof_2653_3y["cts5cr_c1"], oof_2653_3y["cts5cr_lp1"], 3.0),
            "cts5_cr_cause2_oof_3y": cause2_metrics(t26_dr, s26_dr, oof_2653_3y["cts5cr_c2"], oof_2653_3y["cts5cr_lp2"], 3.0),
            "dir2_metabric_to_scanb_rfi_5y": u08.metric_bundle(t26_rfi, s26_rfi, c1_26_cts, l1_26_cts, 5.0),
            "dir2_metabric_to_scanb_drfi_5y": u08.metric_bundle(t26_dr, s26_dr, c1_26_cts, l1_26_cts, 5.0),
        },
        "scanb_mature_2010_2013_oof_n1445": {
            "n": int(len(m13_dr)),
            "g_5y": float(G_m13(np.array([5.0]))[0]),
            "events_5y": int(((sm13 == 1) & (tm13 <= 5.0)).sum()),
            "competing_5y": int(((sm13 == 2) & (tm13 <= 5.0)).sum()),
            "cts5_cr_oof": u08.metric_bundle(tm13, sm13, oof_m13["cts5cr_c1"], oof_m13["cts5cr_lp1"], 5.0),
            "cts5_cr_cause2_oof": cause2_metrics(tm13, sm13, oof_m13["cts5cr_c2"], oof_m13["cts5cr_lp2"], 5.0),
            "dca_anchors": {
                f"{pt:g}pct": {k: float(dca_m13_df[np.isclose(dca_m13_df["threshold_pct"], pt)].iloc[0][k]) for k in dca_m13_df.columns if k != "threshold_pct"}
                for pt in (3.0, 4.0, 5.0, 6.0, 8.0)
            },
        },
        "ipcw_sensitivity": ipcw_sensitivity,
        "cts5_construction_sensitivity": cts5_construction_sens,
    }

    # 7. Horizon-Matched Piecewise NSABP B-42 NPH Clinical-Boundary Analysis (1,000-draw PSA)
    # 7A. Mature 10-year METABRIC window (n=927; all 4 age strata supported >=22 at risk at 10y;
    #     matched to B-42 10-yr osteoporotic fracture 6.6% vs 6.1% [+0.5 pp, HR 1.12, P=0.40])
    l1_m_full = u08.linear_predictor(X_cts5(ext), f1_mb_cts)
    l2_m_full = u08.linear_predictor(X_age_rcs(ext, kn_mb), f2_mb_age)
    psa_mb10 = piecewise_psa(l1_m_full, l2_m_full, f1_mb_cts, f2_mb_age, 10.0, N_DRAW_PSA, SEED)
    # Contemporary-DRFi-scaled (0.35x), RFI-scaled (0.48x), empirical SCAN-B DRFi/RFI distant-share (0.64x), and 0.65x
    scale_contemp_drfi = float(dir2_metabric_to_scanb["cts5_cr_frozen_drfi_5y"]["oe_ratio"])
    scale_contemp_rfi = float(dir2_metabric_to_scanb["cts5_cr_frozen_rfi_5y"]["oe_ratio"])
    scale_drfi_rfi_share = float(cif_audits["scanb_drfi_5y"]["overall"]["cif1"] / cif_audits["scanb_rfi_5y"]["overall"]["cif1"])
    psa_mb10_scaled = piecewise_psa(l1_m_full, l2_m_full, f1_mb_cts, f2_mb_age, 10.0, N_DRAW_PSA, SEED + 7, scale_h1=scale_contemp_drfi)
    psa_mb10_rfi048 = piecewise_psa(l1_m_full, l2_m_full, f1_mb_cts, f2_mb_age, 10.0, N_DRAW_PSA, SEED + 8, scale_h1=scale_contemp_rfi)
    psa_mb10_drfi_share = piecewise_psa(l1_m_full, l2_m_full, f1_mb_cts, f2_mb_age, 10.0, N_DRAW_PSA, SEED + 9, scale_h1=scale_drfi_rfi_share)
    psa_mb10_065 = piecewise_psa(l1_m_full, l2_m_full, f1_mb_cts, f2_mb_age, 10.0, N_DRAW_PSA, SEED + 10, scale_h1=0.65)

    def summarize_psa_stratum(mask, psa, df, t_arr, s_arr, h):
        a_pw = psa["arr_pw_point"][mask] * 100.0
        a_pw_nv = psa["arr_pw_naive_point"][mask] * 100.0
        a_cn = psa["arr_const_point"][mask] * 100.0
        a_at = psa["arr_atlas_point"][mask] * 100.0
        atten = (1.0 - a_pw / np.maximum(a_pw_nv, 1e-9)) * 100.0
        obs = u08.aj_at(t_arr[mask], s_arr[mask], h)
        return {
            "n": int(mask.sum()),
            "n_risk_at_horizon": obs["n_risk"],
            "obs_cif1_pct": obs["cif1"] * 100.0 if np.isfinite(obs["cif1"]) else None,
            "obs_cif2_pct": obs["cif2"] * 100.0 if np.isfinite(obs["cif2"]) else None,
            "pred_cif1_median_pct": float(np.median(psa["cif1_base"][mask]) * 100.0),
            "pred_cif2_median_pct": float(np.median(psa["cif2_base"][mask]) * 100.0),
            "pred_cif2_mean_pct": float(np.mean(psa["cif2_base"][mask]) * 100.0),
            "pw_arr_median_pp": float(np.median(a_pw)),
            "pw_arr_iqr_pp": [float(np.quantile(a_pw, 0.25)), float(np.quantile(a_pw, 0.75))],
            "pw_arr_naive_median_pp": float(np.median(a_pw_nv)),
            "competing_attenuation_median_pct": float(np.median(atten)),
            "competing_attenuation_iqr_pct": [float(np.quantile(atten, 0.25)), float(np.quantile(atten, 0.75))],
            "const072_arr_median_pp": float(np.median(a_cn)),
            "const072_arr_iqr_pp": [float(np.quantile(a_cn, 0.25)), float(np.quantile(a_cn, 0.75))],
            "atlas_arr_median_pp": float(np.median(a_at)),
            "n_pw_lt_1pp": int(np.sum(a_pw < 1.0)),
            "pct_pw_lt_1pp": float(np.mean(a_pw < 1.0) * 100.0),
            "n_pw_p_gt_ma17_lt10pct": int(np.sum(psa["p_pw_gt_ma17_pt"][mask] < 0.10)),
            "pct_pw_p_gt_ma17_lt10pct": float(np.mean(psa["p_pw_gt_ma17_pt"][mask] < 0.10) * 100.0),
            "pct_pw_p_gt_ma17_prob_lt10pct": float(np.mean(psa["p_pw_gt_ma17_prob"][mask] < 0.10) * 100.0),
            "pct_const_p_gt_ma17_lt10pct": float(np.mean(psa["p_const_gt_ma17_pt"][mask] < 0.10) * 100.0),
        }

    mb10_all_mask = np.ones(len(ext), dtype=bool)
    mb10_endo_mask = (ext["endo_confirmed"] == 1).to_numpy()
    mb10_endo_gt75_mask = ((ext["endo_confirmed"] == 1) & (ext["age_grp"] == ">75")).to_numpy()
    mb10_post55_mask = (ext["age"] >= 55.0).to_numpy()
    mb10_supp_cells_mask = np.array([
        bool(support_key_mb10.get((a, {0.0: "N0", 1.0: "N1", 2.0: "N2plus"}.get(nd, ""))))
        for a, nd in zip(ext["age_grp"], ext["nodal_cat"])
    ])
    mb10_gt75_n0_mask = ((ext["age_grp"] == ">75") & (ext["nodal_cat"] == 0.0)).to_numpy()

    # 5-fold OOF verification of piecewise B-42 scenario ARRs
    def oof_piecewise_check(df, horizon, mask_all, mask_gt75, n_splits=5, seed=SEED):
        rng_o = np.random.default_rng(seed)
        n = len(df); st = df["_status"].to_numpy(int); fold = np.empty(n, dtype=int)
        for s in (0, 1, 2):
            idx = np.flatnonzero(st == s); rng_o.shuffle(idx); fold[idx] = np.arange(idx.size) % n_splits
        arr_pw = np.full(n, np.nan); arr_nv = np.full(n, np.nan)
        pw_r = [(B42_PW_1[0], B42_PW_1[1]), (B42_PW_2[0], B42_PW_2[1]), (B42_PW_3[0], B42_PW_3[1])]
        for k in range(n_splits):
            tr, te = df.loc[fold != k], df.loc[fold == k]; tei = np.flatnonzero(fold == k)
            t_tr, s_tr = tr["_time"].to_numpy(float), tr["_status"].to_numpy(int)
            kn = u08.make_knots(tr["age"])
            f1 = u08.fit_cox(X_cts5(tr), t_tr, (s_tr == 1).astype(int), penalizer=0.0)
            f2 = u08.fit_cox(X_age_rcs(tr, kn), t_tr, (s_tr == 2).astype(int), penalizer=0.0)
            l1 = u08.linear_predictor(X_cts5(te), f1); l2 = u08.linear_predictor(X_age_rcs(te, kn), f2)
            c1_0, _, n1_0 = integrate_cif_piecewise(l1, l2, f1, f2, horizon, [(999.0, 1.0)])
            c1_p, _, n1_p = integrate_cif_piecewise(l1, l2, f1, f2, horizon, pw_r)
            arr_pw[tei] = (c1_0 - c1_p) * 100.0
            arr_nv[tei] = (n1_0 - n1_p) * 100.0
        att = (1.0 - arr_pw / np.maximum(arr_nv, 1e-9)) * 100.0
        return {
            "overall_pw_arr_median_pp": float(np.median(arr_pw[mask_all])),
            "overall_attenuation_median_pct": float(np.median(att[mask_all])),
            "gt75_pw_arr_median_pp": float(np.median(arr_pw[mask_gt75])),
            "gt75_attenuation_median_pct": float(np.median(att[mask_gt75])),
        }

    boundary_metabric_10y = {
        "overall": summarize_psa_stratum(mb10_all_mask, psa_mb10, ext, et, es, 10.0),
        "endocrine_confirmed": summarize_psa_stratum(mb10_endo_mask, psa_mb10, ext, et, es, 10.0),
        "endocrine_confirmed_gt75": summarize_psa_stratum(mb10_endo_gt75_mask, psa_mb10, ext, et, es, 10.0),
        "postmenopausal_ge55": summarize_psa_stratum(mb10_post55_mask, psa_mb10, ext, et, es, 10.0),
        "supported_cells_only": summarize_psa_stratum(mb10_supp_cells_mask, psa_mb10, ext, et, es, 10.0),
        "gt75_N0_supported": summarize_psa_stratum(mb10_gt75_n0_mask, psa_mb10, ext, et, es, 10.0),
        "by_age": {ag: summarize_psa_stratum((ext["age_grp"] == ag).to_numpy(), psa_mb10, ext, et, es, 10.0) for ag in AGE_ORDER},
        "contemporary_drfi_scaled_ratio": scale_contemp_drfi,
        "contemporary_rfi_scaled_ratio": scale_contemp_rfi,
        "distant_share_drfi_over_rfi_ratio": scale_drfi_rfi_share,
        "contemporary_scaled_by_age": {ag: summarize_psa_stratum((ext["age_grp"] == ag).to_numpy(), psa_mb10_scaled, ext, et, es, 10.0) for ag in AGE_ORDER},
        "contemporary_scaled_gt75_N0": summarize_psa_stratum(mb10_gt75_n0_mask, psa_mb10_scaled, ext, et, es, 10.0),
        "contemporary_rfi048_gt75_N0": summarize_psa_stratum(mb10_gt75_n0_mask, psa_mb10_rfi048, ext, et, es, 10.0),
        "distant_share_scaled_gt75_N0": summarize_psa_stratum(mb10_gt75_n0_mask, psa_mb10_drfi_share, ext, et, es, 10.0),
        "distant_share_scaled_gt75_all": summarize_psa_stratum((ext["age_grp"] == ">75").to_numpy(), psa_mb10_drfi_share, ext, et, es, 10.0),
        "contemporary_065_gt75_N0": summarize_psa_stratum(mb10_gt75_n0_mask, psa_mb10_065, ext, et, es, 10.0),
        "oof_verification": oof_piecewise_check(ext, 10.0, mb10_all_mask, (ext["age_grp"] == ">75").to_numpy()),
    }

    # 7B. Contemporary 5-year supported SCAN-B DRFi window (CTS5-CR primary + Parsim-4df sensitivity)
    l1_s_dr = u08.linear_predictor(X_cts5(dev_dr), f1_dr_cts)
    l2_s_dr = u08.linear_predictor(X_age_rcs(dev_dr, kn_sb), f2_dr_age)
    psa_sb5 = piecewise_psa(l1_s_dr, l2_s_dr, f1_dr_cts, f2_dr_age, 5.0, N_DRAW_PSA, SEED)
    l1_s_p4 = u08.linear_predictor(X_parsim4(dev_dr), f1_dr_p4)
    psa_sb5_p4 = piecewise_psa(l1_s_p4, l2_s_dr, f1_dr_p4, f2_dr_age, 5.0, N_DRAW_PSA, SEED)

    dev_dr_supp = np.array([
        bool(support_key_sb.get((a, {0.0: "N0", 1.0: "N1", 2.0: "N2plus"}.get(nd, ""))))
        for a, nd in zip(dev_dr["age_grp"], dev_dr["nodal_cat"])
    ])
    elig_sb = (dev_dr["endo_confirmed"].to_numpy() == 1) & dev_dr_supp
    inelig_no_endo = (dev_dr["endo_confirmed"].to_numpy() != 1) & dev_dr_supp

    boundary_scanb_5y = {
        "n_complete_case": int(len(dev_dr)),
        "n_eligible": int(elig_sb.sum()),
        "n_excluded_unsupported_cells": int((~dev_dr_supp).sum()),
        "n_excluded_no_endocrine_record": int(inelig_no_endo.sum()),
        "overall_eligible_cts5cr": summarize_psa_stratum(elig_sb, psa_sb5, dev_dr, t_dr, s_dr, 5.0),
        "overall_eligible_parsim4": summarize_psa_stratum(elig_sb, psa_sb5_p4, dev_dr, t_dr, s_dr, 5.0),
        "postmenopausal_ge55_eligible_cts5cr": summarize_psa_stratum(elig_sb & (dev_dr["age"].to_numpy() >= 55.0), psa_sb5, dev_dr, t_dr, s_dr, 5.0),
        "by_age_eligible_cts5cr": {
            ag: summarize_psa_stratum(elig_sb & (dev_dr["age_grp"].to_numpy() == ag), psa_sb5, dev_dr, t_dr, s_dr, 5.0)
            for ag in AGE_ORDER
        },
        "oof_verification": oof_piecewise_check(dev_dr, 5.0, elig_sb, elig_sb & (dev_dr["age_grp"].to_numpy() == ">75")),
        "ma17_fx_diff_pp": round(float(psa_sb5["ma17_fx_diff_point"] * 100.0), 2),
        "b42_7y_fx_diff_pp": B42_7Y_FX_DIFF,
    }

    # 8. IPCW Competing-Risk Decision Curve Analysis (DCA)
    # 8A. SCAN-B 5-yr DRFi (5-fold OOF, n=2,413)
    dca_sb5_df = compute_dca_curve(
        t_dr, s_dr,
        {"cts5_cr": oof_sb["cts5cr_c1"], "parsim4": oof_sb["parsim4_c1"], "naive_cts5": oof_sb["naive_cts5_c1"]},
        5.0, np.arange(0.01, 0.125, 0.005)
    )
    dca_sb5_df.to_csv(CURVE / "dca_scanb_5y.csv", index=False)

    # 8B. METABRIC 10-yr RFS (5-fold OOF, n=927 overall & age > 65 yr n=413)
    oof_mb10 = run_oof_all(ext, 10.0, n_splits=5, seed=SEED)
    dca_mb10_all_df = compute_dca_curve(
        et, es,
        {"cts5_cr": oof_mb10["cts5cr_c1"], "parsim4": oof_mb10["parsim4_c1"], "naive_cts5": oof_mb10["naive_cts5_c1"]},
        10.0, np.arange(0.05, 0.405, 0.01)
    )
    dca_mb10_all_df.to_csv(CURVE / "dca_metabric_10y_all.csv", index=False)

    m_old65 = (ext["age"] > 65.0).to_numpy()
    dca_mb10_old_df = compute_dca_curve(
        et[m_old65], es[m_old65],
        {
            "cts5_cr": oof_mb10["cts5cr_c1"][m_old65],
            "parsim4": oof_mb10["parsim4_c1"][m_old65],
            "naive_cts5": oof_mb10["naive_cts5_c1"][m_old65],
        },
        10.0, np.arange(0.05, 0.405, 0.01)
    )
    dca_mb10_old_df.to_csv(CURVE / "dca_metabric_10y_gt65.csv", index=False)

    # Extract key DCA anchor points
    def dca_anchors(df_d, pts):
        out = {}
        for pt in pts:
            r = df_d[np.isclose(df_d["threshold_pct"], pt)].iloc[0]
            out[f"{pt:g}pct"] = {k: float(r[k]) for k in df_d.columns if k != "threshold_pct"}
        return out

    # Paired 400-replicate bootstrap CIs for METABRIC >65 DCA delta net benefit (CTS5-CR vs Naive CTS5)
    rng_dca = np.random.default_rng(SEED + 601)
    et_old, es_old = et[m_old65], es[m_old65]
    p_ccr_old = oof_mb10["cts5cr_c1"][m_old65]
    p_nv_old = oof_mb10["naive_cts5_c1"][m_old65]
    n_old = len(et_old)
    dca_old_pts = [0.20, 0.25, 0.30, 0.35]
    dca_boot_d = {pt: [] for pt in dca_old_pts}
    dca_boot_mean = []
    for _ in range(400):
        idx = rng_dca.integers(0, n_old, size=n_old)
        ds = []
        for pt in dca_old_pts:
            nb_c = u08.ipcw_net_benefit(et_old[idx], es_old[idx], p_ccr_old[idx], 10.0, pt) * 1000.0
            nb_n = u08.ipcw_net_benefit(et_old[idx], es_old[idx], p_nv_old[idx], 10.0, pt) * 1000.0
            dval = nb_c - nb_n
            dca_boot_d[pt].append(dval)
            ds.append(dval)
        dca_boot_mean.append(float(np.mean(ds)))
    dca_old_boot = {}
    for pt in dca_old_pts:
        k_s = f"{int(pt*100)}pct"
        pt_diff = float(dca_mb10_old_df[np.isclose(dca_mb10_old_df["threshold_pct"], pt*100)].iloc[0]["cts5_cr_nb_per1000"]
                        - dca_mb10_old_df[np.isclose(dca_mb10_old_df["threshold_pct"], pt*100)].iloc[0]["naive_cts5_nb_per1000"])
        ci = u08.percentile_ci(dca_boot_d[pt])
        dca_old_boot[k_s] = {"delta": pt_diff, "lo": ci["lo"], "hi": ci["hi"], "pct_pos": float(np.mean(np.array(dca_boot_d[pt]) > 0) * 100.0)}
    mean_pt_diff = float(np.mean([dca_old_boot[f"{int(pt*100)}pct"]["delta"] for pt in dca_old_pts]))
    ci_m = u08.percentile_ci(dca_boot_mean)
    dca_old_boot["mean_20_35pct"] = {
        "delta": mean_pt_diff, "lo": ci_m["lo"], "hi": ci_m["hi"],
        "pct_pos": float(np.mean(np.array(dca_boot_mean) > 0) * 100.0),
    }

    dca_summary = {
        "scanb_5y_oof_n": int(len(dev_dr)),
        "scanb_5y_anchors": dca_anchors(dca_sb5_df, [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]),
        "metabric_10y_all_oof_n": int(len(ext)),
        "metabric_10y_all_anchors": dca_anchors(dca_mb10_all_df, [15.0, 20.0, 25.0, 30.0, 35.0]),
        "metabric_10y_gt65_oof_n": int(m_old65.sum()),
        "metabric_10y_gt65_anchors": dca_anchors(dca_mb10_old_df, [15.0, 20.0, 25.0, 30.0, 35.0]),
        "metabric_10y_gt65_delta_boot400": dca_old_boot,
        "metabric_10y_oof_cts5cr_cindex": u08.uno_cindex(et, es, oof_mb10["cts5cr_c1"], 10.0),
        "metabric_10y_oof_cts5cr_wolbers": u08.wolbers_cindex(et, es, oof_mb10["cts5cr_c1"], 10.0),
        "metabric_10y_cont_cts5_cindex": u08.uno_cindex(et, es, ext["cts5_score"].to_numpy(float), 10.0),
        "metabric_10y_cont_cts5_wolbers": u08.wolbers_cindex(et, es, ext["cts5_score"].to_numpy(float), 10.0),
        "metabric_10y_oof_cts5cr_brier": u08.ipcw_brier(et, es, oof_mb10["cts5cr_c1"], 10.0),
        "metabric_10y_oof_naive_cts5_brier": u08.ipcw_brier(et, es, oof_mb10["naive_cts5_c1"], 10.0),
        "metabric_10y_gt65_oof_cts5cr_cindex": u08.uno_cindex(et_old, es_old, p_ccr_old, 10.0),
        "metabric_10y_gt65_oof_cts5cr_brier": u08.ipcw_brier(et_old, es_old, p_ccr_old, 10.0),
        "metabric_10y_gt65_oof_naive_cts5_brier": u08.ipcw_brier(et_old, es_old, p_nv_old, 10.0),
    }

    # 9. Full-Pipeline 200-Replicate Bootstrap for CIs (Age Splines, Parsimonious HRs, Bidirectional O/E & Delta-C)
    print(f"[bootstrap] Running {N_BOOT} full-pipeline paired refits...")
    ref_base = dev_dr.iloc[[0]].copy()
    ref_base["nodal_cat"] = 0.0
    ref_base["size_mm"] = float(dev_dr["size_mm"].median())
    ref_base["grade"] = 2.0
    age_grid = np.arange(40.0, 86.0, 2.5)

    def age_curve_hrs(f_obj, knots_obj, design_fn):
        gdf = pd.concat([ref_base] * len(age_grid), ignore_index=True)
        gdf["age"] = age_grid
        r60 = ref_base.copy(); r60["age"] = 60.0
        return np.exp(u08.linear_predictor(design_fn(gdf, knots_obj), f_obj) - u08.linear_predictor(design_fn(r60, knots_obj), f_obj)[0])

    def hr_at_age(age_a, age_b, f_obj, knots_obj, design_fn):
        a = ref_base.copy(); b = ref_base.copy()
        a["age"] = age_a; b["age"] = age_b
        return float(np.exp(u08.linear_predictor(design_fn(a, knots_obj), f_obj)[0] - u08.linear_predictor(design_fn(b, knots_obj), f_obj)[0]))

    pt_hr75_dr = hr_at_age(75.0, 60.0, f1_dr_agedec, kn_sb, X_age_decomp)
    pt_hr75_dth = hr_at_age(75.0, 60.0, f2_dr_age, kn_sb, X_age_rcs)
    pt_curve_dr = age_curve_hrs(f1_dr_agedec, kn_sb, X_age_decomp)
    pt_curve_dth = age_curve_hrs(f2_dr_age, kn_sb, X_age_rcs)

    # Exact parsimonious point HRs (unpenalized)
    p4_names = ["N1_1to3", "N2plus_4plus", "size_per_10mm", "grade"]
    pt_p4_hr = {nm: float(np.exp(f1_dr_p4["beta"][i] / f1_dr_p4["sd"][i])) for i, nm in enumerate(p4_names)}
    pt_cts5_hr_dr = float(np.exp(f1_dr_cts["beta"][0] / f1_dr_cts["sd"][0]))
    pt_cts5_hr_mb = float(np.exp(f1_mb_cts["beta"][0] / f1_mb_cts["sd"][0]))

    rng_b = np.random.default_rng(SEED + 21)
    b_hr75_dr, b_hr75_dth = [], []
    b_curve_dr, b_curve_dth = [], []
    b_p4_hr = {nm: [] for nm in p4_names}
    b_cts5_hr_dr = []
    b_int_dc_cts5cr, b_int_dc_p4, b_int_dc_l8 = [], [], []
    b_ext_oe1_cts5cr, b_ext_oe2_cts5cr, b_ext_oe1_p4 = [], [], []
    b_ext_dc_cts5cr, b_ext_dc_p4 = [], []
    b_ext_sl5_cts5cr, b_ext_sl10_cts5cr, b_ext_sl5_p4, b_ext_sl10_p4 = [], [], [], []
    b_rev_oe1_rfi, b_rev_oe1_drfi, b_rev_oe2 = [], [], []

    n_dr, n_rfi, n_ext = len(dev_dr), len(dev_rfi), len(ext)
    # Standard 400-replicate paired bootstrap on 5-fold OOF predictions for internal Delta-C
    # (replaces noisy small-OOB high-weight IPCW resampling that distorted Parsim-4df Delta-C)
    rng_oof_dc = np.random.default_rng(SEED + 501)
    for _ in range(400):
        idx_d = rng_oof_dc.integers(0, n_dr, size=n_dr)
        c_cts = u08.uno_cindex(t_dr[idx_d], s_dr[idx_d], cts_sc_dr[idx_d], 5.0)
        c_ccr = u08.uno_cindex(t_dr[idx_d], s_dr[idx_d], oof_sb["cts5cr_c1"][idx_d], 5.0)
        c_p4 = u08.uno_cindex(t_dr[idx_d], s_dr[idx_d], oof_sb["parsim4_c1"][idx_d], 5.0)
        c_l8 = u08.uno_cindex(t_dr[idx_d], s_dr[idx_d], oof_sb["legacy8_c1"][idx_d], 5.0)
        if np.isfinite(c_cts):
            if np.isfinite(c_ccr): b_int_dc_cts5cr.append(c_ccr - c_cts)
            if np.isfinite(c_p4): b_int_dc_p4.append(c_p4 - c_cts)
            if np.isfinite(c_l8): b_int_dc_l8.append(c_l8 - c_cts)

    for bi in range(N_BOOT):
        tk = rng_b.choice(n_dr, size=n_dr, replace=True)
        smp = dev_dr.iloc[tk]
        if (smp["_status"] == 1).sum() < 12:
            continue
        try:
            kn_b = u08.make_knots(smp["age"])
            ts, ss = smp["_time"].to_numpy(float), smp["_status"].to_numpy(int)
            f1c_b = u08.fit_cox(X_cts5(smp), ts, (ss == 1).astype(int), penalizer=0.0)
            f1p_b = u08.fit_cox(X_parsim4(smp), ts, (ss == 1).astype(int), penalizer=0.0)
            f2a_b = u08.fit_cox(X_age_rcs(smp, kn_b), ts, (ss == 2).astype(int), penalizer=0.0)
            f1ad_b = u08.fit_cox(X_age_decomp(smp, kn_b), ts, (ss == 1).astype(int), penalizer=0.0)

            b_hr75_dr.append(hr_at_age(75.0, 60.0, f1ad_b, kn_b, X_age_decomp))
            b_hr75_dth.append(hr_at_age(75.0, 60.0, f2a_b, kn_b, X_age_rcs))
            b_curve_dr.append(age_curve_hrs(f1ad_b, kn_b, X_age_decomp))
            b_curve_dth.append(age_curve_hrs(f2a_b, kn_b, X_age_rcs))
            b_cts5_hr_dr.append(float(np.exp(f1c_b["beta"][0] / f1c_b["sd"][0])))
            for i, nm in enumerate(p4_names):
                b_p4_hr[nm].append(float(np.exp(f1p_b["beta"][i] / f1p_b["sd"][i])))
        except Exception:
            pass

        # Bidirectional external bootstrap
        try:
            tkr = rng_b.choice(n_rfi, size=n_rfi, replace=True)
            tke = rng_b.choice(n_ext, size=n_ext, replace=True)
            sr_df = dev_rfi.iloc[tkr]
            se_df = ext.iloc[tke]
            kn_r = u08.make_knots(sr_df["age"])
            tr_r, sr_r = sr_df["_time"].to_numpy(float), sr_df["_status"].to_numpy(int)
            te_e, se_e = se_df["_time"].to_numpy(float), se_df["_status"].to_numpy(int)

            # Dir 1: SCAN-B -> METABRIC
            f1rc = u08.fit_cox(X_cts5(sr_df), tr_r, (sr_r == 1).astype(int), penalizer=0.0)
            f1rp = u08.fit_cox(X_parsim4(sr_df), tr_r, (sr_r == 1).astype(int), penalizer=0.0)
            f2ra = u08.fit_cox(X_age_rcs(sr_df, kn_r), tr_r, (sr_r == 2).astype(int), penalizer=0.0)
            l1ec = u08.linear_predictor(X_cts5(se_df), f1rc)
            l1ep = u08.linear_predictor(X_parsim4(se_df), f1rp)
            l2ea = u08.linear_predictor(X_age_rcs(se_df, kn_r), f2ra)
            c1ec, c2ec = u08.integrate_cif(l1ec, l2ea, f1rc, f2ra, 5.0)
            c1ep, _ = u08.integrate_cif(l1ep, l2ea, f1rp, f2ra, 5.0)
            b_ext_oe1_cts5cr.append(u08.observed_expected(te_e, se_e, c1ec, 5.0)["oe_ratio"])
            se_sw = np.where(se_e == 2, 1, np.where(se_e == 1, 2, 0))
            b_ext_oe2_cts5cr.append(u08.observed_expected(te_e, se_sw, c2ec, 5.0)["oe_ratio"])
            b_ext_oe1_p4.append(u08.observed_expected(te_e, se_e, c1ep, 5.0)["oe_ratio"])
            b_ext_sl5_cts5cr.append(u08.calibration_slope(l1ec, te_e, se_e, 5.0)["slope"])
            b_ext_sl10_cts5cr.append(u08.calibration_slope(l1ec, te_e, se_e, 10.0)["slope"])
            b_ext_sl5_p4.append(u08.calibration_slope(l1ep, te_e, se_e, 5.0)["slope"])
            b_ext_sl10_p4.append(u08.calibration_slope(l1ep, te_e, se_e, 10.0)["slope"])
            ce_cts = u08.uno_cindex(te_e, se_e, se_df["cts5_score"].to_numpy(float), 5.0)
            ce_ccr = u08.uno_cindex(te_e, se_e, c1ec, 5.0)
            ce_p4 = u08.uno_cindex(te_e, se_e, c1ep, 5.0)
            if np.isfinite(ce_cts):
                if np.isfinite(ce_ccr): b_ext_dc_cts5cr.append(ce_ccr - ce_cts)
                if np.isfinite(ce_p4): b_ext_dc_p4.append(ce_p4 - ce_cts)

            # Dir 2: METABRIC -> SCAN-B
            kn_m_b = u08.make_knots(se_df["age"])
            f1mc = u08.fit_cox(X_cts5(se_df), te_e, (se_e == 1).astype(int), penalizer=0.0)
            f2ma = u08.fit_cox(X_age_rcs(se_df, kn_m_b), te_e, (se_e == 2).astype(int), penalizer=0.0)
            c1sr, c2sr = u08.integrate_cif(u08.linear_predictor(X_cts5(sr_df), f1mc), u08.linear_predictor(X_age_rcs(sr_df, kn_m_b), f2ma), f1mc, f2ma, 5.0)
            b_rev_oe1_rfi.append(u08.observed_expected(tr_r, sr_r, c1sr, 5.0)["oe_ratio"])
            sr_sw = np.where(sr_r == 2, 1, np.where(sr_r == 1, 2, 0))
            b_rev_oe2.append(u08.observed_expected(tr_r, sr_sw, c2sr, 5.0)["oe_ratio"])
            s_dr_b = dev_dr.iloc[tkr]
            c1sd, _ = u08.integrate_cif(u08.linear_predictor(X_cts5(s_dr_b), f1mc), u08.linear_predictor(X_age_rcs(s_dr_b, kn_m_b), f2ma), f1mc, f2ma, 5.0)
            b_rev_oe1_drfi.append(u08.observed_expected(s_dr_b["_time"].to_numpy(float), s_dr_b["_status"].to_numpy(int), c1sd, 5.0)["oe_ratio"])
        except Exception:
            pass
        if (bi + 1) % 50 == 0:
            print(f"  bootstrap {bi + 1}/{N_BOOT} ({time.time() - t0:.1f}s)")

    # Export age-spline cause-specific HR curve CSV for Figure 1D
    arr_dr_c = np.vstack(b_curve_dr)
    arr_dth_c = np.vstack(b_curve_dth)
    srows = []
    for i, av in enumerate(age_grid):
        srows.append({
            "age": float(av),
            "drfi_hr": float(pt_curve_dr[i]),
            "drfi_lo": float(np.quantile(arr_dr_c[:, i], 0.025)),
            "drfi_hi": float(np.quantile(arr_dr_c[:, i], 0.975)),
            "death_hr": float(pt_curve_dth[i]),
            "death_lo": float(np.quantile(arr_dth_c[:, i], 0.025)),
            "death_hi": float(np.quantile(arr_dth_c[:, i], 0.975)),
        })
    pd.DataFrame(srows).to_csv(CURVE / "age_spline_hr.csv", index=False)

    # Multivariable parsimonious regression summary
    parsim_table = [
        {
            "model": "CTS5-CR (Cause 1: 1 df)",
            "predictor": "Continuous CTS5 score (per 1-unit increase)",
            "hr": pt_cts5_hr_dr,
            "boot_lo": u08.percentile_ci(b_cts5_hr_dr)["lo"],
            "boot_hi": u08.percentile_ci(b_cts5_hr_dr)["hi"],
        },
        {
            "model": "Age-RCS (Cause 2: 2 df)",
            "predictor": "Age at diagnosis (75 vs 60 years, 3-knot RCS)",
            "hr": pt_hr75_dth,
            "boot_lo": u08.percentile_ci(b_hr75_dth)["lo"],
            "boot_hi": u08.percentile_ci(b_hr75_dth)["hi"],
        },
        {
            "model": "Age-Decomp (Cause 1 adj. tumor burden)",
            "predictor": "Age at diagnosis (75 vs 60 years, 3-knot RCS)",
            "hr": pt_hr75_dr,
            "boot_lo": u08.percentile_ci(b_hr75_dr)["lo"],
            "boot_hi": u08.percentile_ci(b_hr75_dr)["hi"],
        },
    ]
    lbl_map = {
        "N1_1to3": "Nodal status N1 (1–3 positive vs N0)",
        "N2plus_4plus": "Nodal status N2+ (≥4 positive vs N0)",
        "size_per_10mm": "Tumor size (per 10 mm increase)",
        "grade": "Histologic grade (per grade unit)",
    }
    for nm in p4_names:
        ci = u08.percentile_ci(b_p4_hr[nm])
        parsim_table.append({
            "model": "Parsim-4df (Cause 1: 4 df)",
            "predictor": lbl_map[nm],
            "hr": pt_p4_hr[nm],
            "boot_lo": ci["lo"],
            "boot_hi": ci["hi"],
        })

    # Baseline blocks
    basel = {
        "SCANB_T5": u08.baseline_block(sb, sb["time_rfi"], sb["status_rfi"], "pam50_grp"),
        "METABRIC_T5": u08.baseline_block(mb, mb["time_rfs"], mb["status_rfs"], "pam50_grp"),
        "TCGA_T5_CSM": u08.baseline_block(tc, tc["time_csm"], tc["status_csm"], "pam50_grp"),
        "GSE20685_T5_Luminal": u08.baseline_block(gs, gs["time_rec"], gs["status_rec"]),
        "GSE20685_T5_AllM0": u08.baseline_block(gs_all, gs_all["time_rec"], gs_all["status_rec"]),
    }

    # Assemble master results JSON
    fl_pre = pre_base["cohort_flows"]
    nord_pre = pre_base["nordic_concordance"]
    nord_n = int(nord_pre["ABiM_405"]["n_total"] + nord_pre["OSLO2EMIT0_103"]["n_total"] + nord_pre["ABiM_100"]["n_total"])
    total_long_screened = int(fl_pre["SCANB"]["unique_patients_all"] + fl_pre["METABRIC"]["total_patients"] + fl_pre["TCGA_BRCA"]["total_patients"] + fl_pre["GSE20685"]["total_patients"])
    total_unique_screened = total_long_screened + nord_n
    total_long_fu = int(fl_pre["SCANB"]["followup_cohort_unique_patients"] + fl_pre["METABRIC"]["total_patients"] + fl_pre["TCGA_BRCA"]["total_patients"] + fl_pre["GSE20685"]["total_patients"])
    total_fu_plus_nord = total_long_fu + nord_n
    total_elig_m0_er_lum = int(fl_pre["SCANB"]["er_pos_her2_neg_with_rfi_followup"] + fl_pre["METABRIC"]["er_pos_her2_neg_m0_complete_vital_rfs"] + fl_pre["TCGA_BRCA"]["t0_valid_csm"] + fl_pre["GSE20685"]["t0_luminal_iv_vi"])
    total_elig_m0_incl_all_gse = int(fl_pre["SCANB"]["er_pos_her2_neg_with_rfi_followup"] + fl_pre["METABRIC"]["er_pos_her2_neg_m0_complete_vital_rfs"] + fl_pre["TCGA_BRCA"]["t0_valid_csm"] + fl_pre["GSE20685"]["m0_early_patients"])

    master_results = {
        "meta": {
            "version": "2.0",
            "seed": SEED,
            "n_bootstrap_pipeline": N_BOOT,
            "n_bootstrap_cif": N_BOOT_CIF,
            "n_psa_draws": N_DRAW_PSA,
            "support_at_risk_min": SUPPORT_AT_RISK,
            "knots_scanb_age": [float(k) for k in kn_sb],
            "knots_metabric_age": [float(k) for k in kn_mb],
            "total_profiles_screened": pre_base["total_patients_screened_all_profiles"],
            "total_unique_patients_screened": total_unique_screened,
            "total_longitudinal_screened": total_long_screened,
            "total_repository_screened_longitudinal": total_long_fu,
            "total_followup_eligible_longitudinal": total_long_fu,
            "total_followup_eligible_plus_nordic": total_fu_plus_nord,
            "total_eligible_baseline_m0_er_luminal": total_elig_m0_er_lum,
            "total_eligible_baseline_m0_incl_unselected_gse": total_elig_m0_incl_all_gse,
            "total_landmark_survivors": 4068,
            "total_landmark_survivors_incl_unselected_gse": 4148,
            "gse_excluded_exact5": gse_excl_exact5,
            "gse_excluded_exact5_all_m0": gse_excl_exact5_all,
            "tcga_excluded_prelandmark_progression": int(pre_prog.fillna(False).sum()),
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "baseline_summary": basel,
        "cif_audits": cif_audits,
        "qba_scanb_unrecorded_recurrence": qba_scanb,
        "sensitivity_mature_2010_2013": sensitivity_mature,
        "followup_support": {
            "scanb_5y_drfi": supp_scanb_5y,
            "metabric_5y_rfs": supp_met_5y,
            "metabric_10y_rfs": supp_met_10y,
        },
        "models_internal_scanb": scanb_internal,
        "scanb_expanded_and_maturity": scanb_expanded_and_maturity,
        "parsimonious_regression": parsim_table,
        "cts5_groups": {
            "scanb_5y_drfi": cts5_groups_scanb,
            "metabric_5y_rfs": cts5_groups_met_5y,
            "metabric_10y_rfs": cts5_groups_met_10y,
        },
        "external_validation": {
            "scanb_to_metabric": dir1_scanb_to_metabric,
            "metabric_to_scanb": dir2_metabric_to_scanb,
            "bootstrap_cis": {
                "int_delta_c_cts5cr_vs_cts5": u08.percentile_ci(b_int_dc_cts5cr),
                "int_delta_c_parsim4_vs_cts5": u08.percentile_ci(b_int_dc_p4),
                "int_delta_c_legacy8_vs_cts5": u08.percentile_ci(b_int_dc_l8),
                "ext_dir1_oe1_cts5cr": u08.percentile_ci(b_ext_oe1_cts5cr),
                "ext_dir1_oe2_cts5cr": u08.percentile_ci(b_ext_oe2_cts5cr),
                "ext_dir1_oe1_parsim4": u08.percentile_ci(b_ext_oe1_p4),
                "ext_dir1_delta_c_cts5cr_vs_cts5": u08.percentile_ci(b_ext_dc_cts5cr),
                "ext_dir1_delta_c_parsim4_vs_cts5": u08.percentile_ci(b_ext_dc_p4),
                "ext_dir1_slope5_cts5cr": u08.percentile_ci(b_ext_sl5_cts5cr),
                "ext_dir1_slope10_cts5cr": u08.percentile_ci(b_ext_sl10_cts5cr),
                "ext_dir1_slope5_parsim4": u08.percentile_ci(b_ext_sl5_p4),
                "ext_dir1_slope10_parsim4": u08.percentile_ci(b_ext_sl10_p4),
                "ext_dir2_oe1_rfi_cts5cr": u08.percentile_ci(b_rev_oe1_rfi),
                "ext_dir2_oe1_drfi_cts5cr": u08.percentile_ci(b_rev_oe1_drfi),
                "ext_dir2_oe2_cts5cr": u08.percentile_ci(b_rev_oe2),
            },
        },
        "clinical_boundary_nph": {
            "trial_parameters": {
                "b42_10y_overall_hr": [B42_OVERALL_HR, B42_OVERALL_LO, B42_OVERALL_HI],
                "b42_piecewise_0_4y": list(B42_PW_1),
                "b42_piecewise_4_7p4y": list(B42_PW_2),
                "b42_piecewise_gt7p4y": list(B42_PW_3),
                "b42_10y_osteoporotic_fracture_pct": [B42_10Y_FX_LET, B42_10Y_FX_PBO, B42_10Y_FX_DIFF],
                "b42_10y_osteoporotic_fracture_detail": {"letrozole_n": 120, "placebo_n": 109, "hr": 1.12, "ci_lo": 0.86, "ci_hi": 1.45, "p": 0.40},
                "b42_7y_osteoporotic_fracture_pct": [B42_7Y_FX_LET, B42_7Y_FX_PBO, B42_7Y_FX_DIFF],
                "ma17r_clinical_fracture": [MA17_FX_LET_N, MA17_FX_LET_D, MA17_FX_PBO_N, MA17_FX_PBO_D],
                "atlas_years5_9_rr": [ATLAS_RR, ATLAS_RR_LO, ATLAS_RR_HI],
            },
            "metabric_10y_mature": boundary_metabric_10y,
            "scanb_5y_supported": boundary_scanb_5y,
        },
        "dca": dca_summary,
        "who_2023_lifetable_transport": pre_base["who_2023_lifetable_transport"],
        "nordic_concordance": nord_pre,
        "cohort_flows": fl_pre,
    }

    cleaned = u08.clean(master_results)
    out_json = RES / "master_results.json"
    out_json.write_text(json.dumps(cleaned, indent=2), encoding="utf-8")

    # Save exact single-pass ROUND_HALF_UP manuscript stats_ledger.json
    ledger = {
        "generated_from": "results/master_results.json",
        "rounding_rule": "Single-pass ROUND_HALF_UP directly from unrounded floats",
        "cohorts": {
            "screened_profiles": 13734,
            "unique_patients_screened": total_unique_screened,
            "repository_screened_longitudinal": total_long_fu,
            "eligible_baseline_m0_er_luminal": total_elig_m0_er_lum,
            "eligible_baseline_m0_incl_all_gse": total_elig_m0_incl_all_gse,
            "landmark_total": 4068,
            "scanb_n": 2764, "metabric_n": 1011, "tcga_n": 133, "gse20685_luminal_n": 160, "gse20685_all_m0_n": 240,
            "scanb_complete_case_n": 2413, "scanb_cts5_evaluable_n": 2653, "metabric_complete_case_n": 927,
            "scanb_supported_eligible_n": boundary_scanb_5y["n_eligible"],
        },
        "headline_cif_pct": {
            "scanb_5y_rfi_overall": [rhu(cif_audits["scanb_rfi_5y"]["overall"]["cif1"] * 100, 1), rhu(cif_audits["scanb_rfi_5y"]["overall"]["cif2"] * 100, 1)],
            "scanb_5y_rfi_gt75": [rhu(cif_audits["scanb_rfi_5y"]["by_age"][">75"]["cif1"] * 100, 1), rhu(cif_audits["scanb_rfi_5y"]["by_age"][">75"]["cif2"] * 100, 1), rhu(cif_audits["scanb_rfi_5y"]["by_age"][">75"]["inv_ratio"], 2)],
            "scanb_5y_drfi_gt75": [rhu(cif_audits["scanb_drfi_5y"]["by_age"][">75"]["cif1"] * 100, 1), rhu(cif_audits["scanb_drfi_5y"]["by_age"][">75"]["cif2"] * 100, 1), rhu(cif_audits["scanb_drfi_5y"]["by_age"][">75"]["inv_ratio"], 2)],
            "metabric_10y_overall": [rhu(cif_audits["metabric_rfs_10y"]["overall"]["cif1"] * 100, 1), rhu(cif_audits["metabric_rfs_10y"]["overall"]["cif2"] * 100, 1)],
            "metabric_10y_gt75": [rhu(cif_audits["metabric_rfs_10y"]["by_age"][">75"]["cif1"] * 100, 1), rhu(cif_audits["metabric_rfs_10y"]["by_age"][">75"]["cif2"] * 100, 1), rhu(cif_audits["metabric_rfs_10y"]["by_age"][">75"]["inv_ratio"], 2)],
            "metabric_10y_gt75_km_bias_pp_rel": [rhu(cif_audits["metabric_rfs_10y"]["by_age"][">75"]["abs_bias"] * 100, 1), rhu(cif_audits["metabric_rfs_10y"]["by_age"][">75"]["rel_bias_pct"], 1)],
        },
        "models_rounded": {
            "scanb_oof_cts5cr_c": rhu(scanb_internal["cts5_cr_oof"]["c_index"], 3),
            "scanb_oof_cts5cr_wolbers": rhu(scanb_internal["cts5_cr_oof"]["wolbers_c_index"], 3),
            "scanb_oof_cts5cr_brier": rhu(scanb_internal["cts5_cr_oof"]["brier"], 4),
            "scanb_oof_cts5cr_slope": rhu(scanb_internal["cts5_cr_oof"]["calibration_slope"], 2),
            "scanb_oof_cts5cr_c2": rhu(scanb_internal["cts5_cr_cause2_oof"]["c_index"], 3),
            "scanb_oof_parsim4_c": rhu(scanb_internal["parsim4_oof"]["c_index"], 3),
            "scanb_oof_parsim4_brier": rhu(scanb_internal["parsim4_oof"]["brier"], 4),
            "scanb_oof_parsim4_slope": rhu(scanb_internal["parsim4_oof"]["calibration_slope"], 2),
            "scanb_oof_legacy8_c": rhu(scanb_internal["legacy8_oof"]["c_index"], 3),
            "scanb_cts5_cont_c": rhu(scanb_internal["cts5_continuous"]["c_index"], 3),
            "ext_dir1_cts5cr_c": rhu(dir1_scanb_to_metabric["cts5_cr_frozen_5y"]["c_index"], 3),
            "ext_dir1_cts5cr_oe1": rhu(dir1_scanb_to_metabric["cts5_cr_frozen_5y"]["oe_ratio"], 2),
            "ext_dir1_cts5cr_oe2": rhu(dir1_scanb_to_metabric["cts5_cr_cause2_frozen_5y"]["oe_ratio"], 2),
            "ext_dir1_cts5cr_c2": rhu(dir1_scanb_to_metabric["cts5_cr_cause2_frozen_5y"]["c_index"], 3),
            "ext_dir1_cts5cr_recal_oe": rhu(dir1_scanb_to_metabric["cts5_cr_crossfit_recal_5y"]["oe_ratio"], 2),
            "ext_dir1_parsim4_c": rhu(dir1_scanb_to_metabric["parsim4_frozen_5y"]["c_index"], 3),
            "ext_dir1_parsim4_oe1": rhu(dir1_scanb_to_metabric["parsim4_frozen_5y"]["oe_ratio"], 2),
            "ext_dir1_parsim4_slope5": rhu(dir1_scanb_to_metabric["parsim4_frozen_5y"]["calibration_slope"], 2),
            "ext_dir1_parsim4_slope10": rhu(dir1_scanb_to_metabric["parsim4_slope_10y"]["slope"], 2),
            "ext_dir2_cts5cr_rfi_oe1": rhu(dir2_metabric_to_scanb["cts5_cr_frozen_rfi_5y"]["oe_ratio"], 2),
            "ext_dir2_cts5cr_drfi_oe1": rhu(dir2_metabric_to_scanb["cts5_cr_frozen_drfi_5y"]["oe_ratio"], 2),
            "ext_dir2_cts5cr_oe2": rhu(dir2_metabric_to_scanb["cts5_cr_cause2_frozen_5y"]["oe_ratio"], 2),
            "ext_dir2_cts5cr_recal_rfi_oe": rhu(dir2_metabric_to_scanb["cts5_cr_crossfit_recal_rfi_5y"]["oe_ratio"], 2),
        },
    }
    (RES / "stats_ledger.json").write_text(json.dumps(u08.clean(ledger), indent=2), encoding="utf-8")
    print(f"[DONE] master_results.json & stats_ledger.json written in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
