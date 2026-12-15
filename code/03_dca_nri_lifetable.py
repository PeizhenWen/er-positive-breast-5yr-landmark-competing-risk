#!/usr/bin/env python3
"""
Stage 1C — IPCW Competing-Risk Discrimination (Wolbers C-index, Time-Dependent AUC),
Calibration (O/E, IPCW Brier, IPA, Quintile AJ Calibration), Vickers-Elkin Competing-Risk DCA,
Competing-Risk NRI & Safe De-Escalation Yield, WHO GHO 2023 Six-Country Female Life-Table
Transportability, and Master Results Freezing.

Study — Strictly deterministic (seed = 20260401), zero fabricated numbers.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK/01_raw_data"
RES_DIR = BASE_DIR / "_WORK/03_results"
COHORT_DIR = RES_DIR / "cohorts"
PRED_DIR = RES_DIR / "predictions"
CURVE_DIR = RES_DIR / "curves"
TAB_DIR = BASE_DIR / "_WORK/05_tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------------------------------
# Exact Non-Parametric Aalen-Johansen CIF & Kaplan-Meier Censoring Weighting
# -------------------------------------------------------------------------
def km_censoring_surv(times: np.ndarray, statuses: np.ndarray):
    """Kaplan-Meier estimator G(t) = P(C > t) where censoring (status==0) is the event."""
    order = np.argsort(times, kind="mergesort")
    t_sorted = times[order]
    s_sorted = statuses[order]
    uniq_t = np.unique(t_sorted)
    n = len(t_sorted)
    surv = 1.0
    g_times = [0.0]
    g_vals = [1.0]
    at_risk = n
    idx = 0
    for ut in uniq_t:
        # Advance through all ties at ut
        n_ev = 0
        n_cens = 0
        while idx < n and t_sorted[idx] == ut:
            if s_sorted[idx] == 0:
                n_cens += 1
            else:
                n_ev += 1
            idx += 1
        # Standard convention: events happen just before censoring at tied time points
        at_risk_for_cens = at_risk - n_ev
        if n_cens > 0 and at_risk_for_cens > 0:
            surv *= (1.0 - n_cens / at_risk_for_cens)
        g_times.append(ut)
        g_vals.append(max(surv, 1e-6))
        at_risk -= (n_ev + n_cens)
    return np.array(g_times), np.array(g_vals)


def eval_step_left(g_times, g_vals, query_t):
    """Left-continuous G(t-) evaluation for IPCW."""
    pos = np.searchsorted(g_times, query_t, side="left") - 1
    pos = np.clip(pos, 0, len(g_vals) - 1)
    return g_vals[pos]


def eval_step_right(g_times, g_vals, query_t):
    """Right-continuous G(t) evaluation."""
    pos = np.searchsorted(g_times, query_t, side="right") - 1
    pos = np.clip(pos, 0, len(g_vals) - 1)
    return g_vals[pos]


def aalen_johansen_cif(times: np.ndarray, statuses: np.ndarray, tau: float):
    """Exact Aalen-Johansen CIF for Event 1 and Event 2 at horizon tau."""
    ok = (~np.isnan(times)) & (~np.isnan(statuses)) & (times >= 0)
    t = times[ok]
    s = statuses[ok]
    if len(t) == 0:
        return np.nan, np.nan
    order = np.argsort(t, kind="mergesort")
    t = t[order]
    s = s[order]
    uniq_t = np.unique(t[t <= tau])
    S_prev = 1.0
    cif1 = 0.0
    cif2 = 0.0
    n = len(t)
    for ut in uniq_t:
        at_risk = np.sum(t >= ut)
        if at_risk == 0:
            break
        d1 = np.sum((t == ut) & (s == 1))
        d2 = np.sum((t == ut) & (s == 2))
        d_all = d1 + d2
        if d_all > 0:
            cif1 += S_prev * (d1 / at_risk)
            cif2 += S_prev * (d2 / at_risk)
            S_prev *= (1.0 - d_all / at_risk)
    return float(cif1), float(cif2)


def ipcw_weights_at_tau(times: np.ndarray, statuses: np.ndarray, tau: float):
    """
    Exact Blanche/Gerds competing-risk IPCW indicator Y(tau) and weights w(tau):
      - status==1 & time<=tau -> Y=1, w=1/G(T-)
      - status==2 & time<=tau -> Y=0, w=1/G(T-)   [competing event = known non-event for cause 1]
      - time > tau            -> Y=0, w=1/G(tau)  [event-free survivor beyond tau]
      - status==0 & time<=tau -> censored, w=0
    """
    g_t, g_v = km_censoring_surv(times, statuses)
    n = len(times)
    y = np.zeros(n, dtype=float)
    w = np.zeros(n, dtype=float)
    g_tau = eval_step_right(g_t, g_v, tau)
    g_left = eval_step_left(g_t, g_v, times)

    is_case = (statuses == 1) & (times <= tau)
    is_comp = (statuses == 2) & (times <= tau)
    is_surv = (times > tau)

    y[is_case] = 1.0
    w[is_case] = 1.0 / np.maximum(g_left[is_case], 0.05)
    w[is_comp] = 1.0 / np.maximum(g_left[is_comp], 0.05)
    w[is_surv] = 1.0 / max(g_tau, 0.05)
    return y, w, g_t, g_v


def competing_risk_metrics(times: np.ndarray, statuses: np.ndarray, preds: np.ndarray, tau: float):
    """
    Computes exact IPCW Competing-Risk Time-Dependent AUC(tau), Wolbers Competing-Risk C-index(tau),
    IPCW Brier Score(tau), IPA (Index of Prediction Accuracy), Observed AJ CIF, Mean Pred, and O/E Ratio.
    """
    ok = (~np.isnan(times)) & (~np.isnan(statuses)) & (~np.isnan(preds))
    t = times[ok].astype(float)
    s = statuses[ok].astype(int)
    p = np.clip(preds[ok].astype(float), 1e-6, 1.0 - 1e-6)
    n = len(t)
    if n < 20 or np.sum((s == 1) & (t <= tau)) < 3:
        return None

    y, w, g_t, g_v = ipcw_weights_at_tau(t, s, tau)
    cif1_obs, cif2_obs = aalen_johansen_cif(t, s, tau)

    # 1. Time-Dependent Competing-Risk AUC (Blanche et al. 2013)
    case_idx = np.where((y == 1) & (w > 0))[0]
    ctrl_idx = np.where((y == 0) & (w > 0))[0]
    if len(case_idx) == 0 or len(ctrl_idx) == 0:
        auc = np.nan
    else:
        p_c = p[case_idx][:, None]
        p_0 = p[ctrl_idx][None, :]
        w_mat = w[case_idx][:, None] * w[ctrl_idx][None, :]
        conc = (p_c > p_0).astype(float) + 0.5 * (p_c == p_0).astype(float)
        auc = float(np.sum(w_mat * conc) / np.sum(w_mat))

    # 2. Wolbers Competing-Risk C-index(tau) (Wolbers et al. 2014 Biostatistics)
    # Comparable pairs (i, j): i has event 1 at T_i <= tau, and EITHER T_j > T_i OR (status_j == 2 & T_j <= T_i)
    g_left = eval_step_left(g_t, g_v, t)
    g_right = eval_step_right(g_t, g_v, t)
    num_c = 0.0
    den_c = 0.0
    for i in case_idx:
        ti = t[i]
        wi_1 = 1.0 / max(g_left[i], 0.05)
        # Group A: j still event-free beyond ti (T_j > ti) -> weight 1 / G(ti)^2
        mask_a = t > ti
        if np.any(mask_a):
            wa = wi_1 / max(g_right[i], 0.05)
            ca = (p[i] > p[mask_a]).astype(float) + 0.5 * (p[i] == p[mask_a]).astype(float)
            num_c += wa * np.sum(ca)
            den_c += wa * np.sum(mask_a)
        # Group B: j had competing event 2 before/at ti -> weight 1 / (G(ti-) * G(tj-))
        mask_b = (s == 2) & (t <= ti)
        if np.any(mask_b):
            wb = wi_1 / np.maximum(g_left[mask_b], 0.05)
            cb = (p[i] > p[mask_b]).astype(float) + 0.5 * (p[i] == p[mask_b]).astype(float)
            num_c += np.sum(wb * cb)
            den_c += np.sum(wb)
    c_index = float(num_c / den_c) if den_c > 0 else np.nan

    # 3. IPCW Competing-Risk Brier Score & IPA (Index of Prediction Accuracy)
    bs = float(np.sum(w * ((y - p) ** 2)) / n)
    bs_null = float(np.sum(w * ((y - cif1_obs) ** 2)) / n)
    ipa = float(1.0 - bs / bs_null) if bs_null > 0 else np.nan

    # 4. Calibration-in-the-Large: Mean Predicted vs Observed AJ CIF & O/E Ratio
    mean_pred = float(np.mean(p))
    oe_ratio = float(cif1_obs / mean_pred) if mean_pred > 1e-6 else np.nan
    citl_diff = float(cif1_obs - mean_pred)

    return {
        "n": int(n),
        "n_cases_tau": int(len(case_idx)),
        "obs_cif1": round(cif1_obs, 5),
        "obs_cif2": round(cif2_obs, 5),
        "mean_pred": round(mean_pred, 5),
        "oe_ratio": round(oe_ratio, 4),
        "citl_diff": round(citl_diff, 5),
        "auc": round(auc, 4),
        "c_index": round(c_index, 4),
        "brier": round(bs, 5),
        "brier_null": round(bs_null, 5),
        "ipa_pct": round(ipa * 100, 2),
    }


def bootstrap_metrics(times, statuses, preds, tau, n_boot=500, seed=20260401):
    base = competing_risk_metrics(times, statuses, preds, tau)
    if base is None:
        return None
    ok = (~np.isnan(times)) & (~np.isnan(statuses)) & (~np.isnan(preds))
    t = times[ok].astype(float)
    s = statuses[ok].astype(int)
    p = preds[ok].astype(float)
    rng = np.random.default_rng(seed)

    # Stratified bootstrap by status to ensure stable event counts in smaller external sets
    idx_by_s = {st: np.where(s == st)[0] for st in np.unique(s)}
    aucs, cidxs, briers, oes = [], [], [], []
    for _ in range(n_boot):
        b_idx = np.concatenate([rng.choice(arr, size=len(arr), replace=True) for arr in idx_by_s.values()])
        m = competing_risk_metrics(t[b_idx], s[b_idx], p[b_idx], tau)
        if m is not None and not np.isnan(m["auc"]) and not np.isnan(m["c_index"]):
            aucs.append(m["auc"])
            cidxs.append(m["c_index"])
            briers.append(m["brier"])
            oes.append(m["oe_ratio"])

    def ci95(arr, digits=4):
        if len(arr) < 20:
            return [None, None]
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), digits), round(float(hi), digits)]

    base["auc_ci95"] = ci95(aucs, 4)
    base["c_index_ci95"] = ci95(cidxs, 4)
    base["brier_ci95"] = ci95(briers, 5)
    base["oe_ci95"] = ci95(oes, 4)
    return base


# -------------------------------------------------------------------------
# Quintile Calibration Curve Data (Aalen-Johansen Observed vs Predicted)
# -------------------------------------------------------------------------
def calibration_bins(times, statuses, preds, tau, n_bins=5):
    ok = (~np.isnan(times)) & (~np.isnan(statuses)) & (~np.isnan(preds))
    t, s, p = times[ok].astype(float), statuses[ok].astype(int), preds[ok].astype(float)
    qs = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    qs[0] -= 1e-9
    qs[-1] += 1e-9
    rows = []
    for b in range(n_bins):
        mask = (p > qs[b]) & (p <= qs[b + 1])
        if np.sum(mask) < 5:
            continue
        tb, sb, pb = t[mask], s[mask], p[mask]
        c1, c2 = aalen_johansen_cif(tb, sb, tau)
        # Bootstrap SE for AJ CIF inside bin
        rng = np.random.default_rng(20260401 + b)
        bc1 = []
        for _ in range(200):
            bi = rng.integers(0, len(tb), size=len(tb))
            v1, _ = aalen_johansen_cif(tb[bi], sb[bi], tau)
            bc1.append(v1)
        se = float(np.std(bc1, ddof=1))
        rows.append({
            "bin": b + 1,
            "n": int(np.sum(mask)),
            "mean_pred": round(float(np.mean(pb)), 5),
            "obs_cif1": round(c1, 5),
            "obs_cif1_se": round(se, 5),
            "obs_cif1_lo": round(max(0.0, c1 - 1.96 * se), 5),
            "obs_cif1_hi": round(min(1.0, c1 + 1.96 * se), 5),
            "obs_cif2": round(c2, 5),
        })
    return rows


# -------------------------------------------------------------------------
# Vickers-Elkin Competing-Risk Decision Curve Analysis (DCA)
# -------------------------------------------------------------------------
def competing_risk_dca(times, statuses, model_preds_dict, tau, thresholds):
    """
    Exact competing-risk Net Benefit (Vickers et al., BMC Med Inform Decis Mak 2008):
      NB(pt) = P(Treat) * CIF_1(tau | Treat) - P(Treat) * (1 - CIF_1(tau | Treat)) * pt / (1 - pt)
    Also computes Net Reduction in Unnecessary Extended Therapy per 100 patients vs Treat All.
    """
    # Filter to rows non-missing across all models for fair apples-to-apples DCA
    ok = (~np.isnan(times)) & (~np.isnan(statuses))
    for p in model_preds_dict.values():
        ok &= (~np.isnan(p))
    t = times[ok].astype(float)
    s = statuses[ok].astype(int)
    cif_all, _ = aalen_johansen_cif(t, s, tau)

    rows = []
    for pt in thresholds:
        odds = pt / (1.0 - pt)
        nb_all = cif_all - (1.0 - cif_all) * odds
        row = {
            "threshold": round(float(pt), 4),
            "nb_treat_all": round(float(nb_all), 6),
            "nb_treat_none": 0.0,
        }
        for mname, p_full in model_preds_dict.items():
            p = p_full[ok].astype(float)
            treat = p >= pt
            p_treat = float(np.mean(treat))
            if p_treat <= 0:
                nb = 0.0
                tp = 0.0
                fp = 0.0
            else:
                cif_tr, _ = aalen_johansen_cif(t[treat], s[treat], tau)
                tp = p_treat * cif_tr
                fp = p_treat * (1.0 - cif_tr)
                nb = tp - fp * odds
            net_red = ((nb - nb_all) / odds) * 100.0 if odds > 0 else 0.0
            row[f"nb_{mname}"] = round(float(nb), 6)
            row[f"ptreat_{mname}"] = round(p_treat, 4)
            row[f"net_red100_{mname}"] = round(float(net_red), 2)
        rows.append(row)
    return pd.DataFrame(rows)


# -------------------------------------------------------------------------
# Competing-Risk Net Reclassification Improvement (NRI) & Safe De-Escalation
# -------------------------------------------------------------------------
def competing_risk_nri(times, statuses, p_old, p_new, tau, cutoffs=(0.05, 0.10), n_boot=500, seed=20260401):
    """
    IPCW competing-risk categorical NRI (Pencina/Kerr competing-risk extension)
    comparing new model (CR-LM5) against benchmark (Published CTS5 or CS-Cox).
    """
    ok = (~np.isnan(times)) & (~np.isnan(statuses)) & (~np.isnan(p_old)) & (~np.isnan(p_new))
    t, s, po, pn = times[ok].astype(float), statuses[ok].astype(int), p_old[ok].astype(float), p_new[ok].astype(float)

    def cat_assign(p):
        return np.digitize(p, cutoffs)  # 0=<c1, 1=c1-c2, 2>=c2

    def calc_once(ti, si, poi, pni):
        co = cat_assign(poi)
        cn = cat_assign(pni)
        up = (cn > co).astype(float)
        dn = (cn < co).astype(float)
        y, w, _, _ = ipcw_weights_at_tau(ti, si, tau)
        w_e = w * y
        w_ne = w * (1.0 - y)
        if np.sum(w_e) <= 0 or np.sum(w_ne) <= 0:
            return np.nan, np.nan, np.nan
        nri_e = float(np.sum(w_e * (up - dn)) / np.sum(w_e))
        nri_ne = float(np.sum(w_ne * (dn - up)) / np.sum(w_ne))
        return nri_e, nri_ne, nri_e + nri_ne

    nri_e, nri_ne, nri_tot = calc_once(t, s, po, pn)

    # Bootstrap 95% CI
    rng = np.random.default_rng(seed)
    idx_by_s = {st: np.where(s == st)[0] for st in np.unique(s)}
    be, bne, btot = [], [], []
    for _ in range(n_boot):
        bi = np.concatenate([rng.choice(arr, size=len(arr), replace=True) for arr in idx_by_s.values()])
        e_v, ne_v, tot_v = calc_once(t[bi], s[bi], po[bi], pn[bi])
        if not np.isnan(tot_v):
            be.append(e_v); bne.append(ne_v); btot.append(tot_v)

    def ci95(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    # Safe De-Escalation Audit: patients predicted >= cutoffs[0] by old model, reclassified < cutoffs[0] by new model!
    co = cat_assign(po)
    cn = cat_assign(pn)
    down_to_low = (co >= 1) & (cn == 0)
    up_from_low = (co == 0) & (cn >= 1)
    low_new_all = (cn == 0)
    low_old_all = (co == 0)

    c1_down, c2_down = aalen_johansen_cif(t[down_to_low], s[down_to_low], tau) if np.sum(down_to_low) >= 5 else (np.nan, np.nan)
    c1_low_new, c2_low_new = aalen_johansen_cif(t[low_new_all], s[low_new_all], tau) if np.sum(low_new_all) >= 5 else (np.nan, np.nan)
    c1_low_old, c2_low_old = aalen_johansen_cif(t[low_old_all], s[low_old_all], tau) if np.sum(low_old_all) >= 5 else (np.nan, np.nan)
    c1_up, c2_up = aalen_johansen_cif(t[up_from_low], s[up_from_low], tau) if np.sum(up_from_low) >= 5 else (np.nan, np.nan)

    # Reclassification matrix (3x3)
    mat = np.zeros((3, 3), dtype=int)
    for r in range(3):
        for c in range(3):
            mat[r, c] = int(np.sum((co == r) & (cn == c)))

    return {
        "n": int(len(t)),
        "cutoffs": list(cutoffs),
        "nri_event": round(nri_e, 4),
        "nri_event_ci95": ci95(be),
        "nri_nonevent": round(nri_ne, 4),
        "nri_nonevent_ci95": ci95(bne),
        "nri_overall": round(nri_tot, 4),
        "nri_overall_ci95": ci95(btot),
        "pct_low_old": round(float(np.mean(low_old_all) * 100), 1),
        "pct_low_new": round(float(np.mean(low_new_all) * 100), 1),
        "n_reclassified_down_to_low": int(np.sum(down_to_low)),
        "pct_reclassified_down_to_low": round(float(np.mean(down_to_low) * 100), 1),
        "obs_cif1_down_to_low": None if np.isnan(c1_down) else round(c1_down, 4),
        "obs_cif2_down_to_low": None if np.isnan(c2_down) else round(c2_down, 4),
        "n_reclassified_up_from_low": int(np.sum(up_from_low)),
        "obs_cif1_up_from_low": None if np.isnan(c1_up) else round(c1_up, 4),
        "obs_cif1_all_low_new": None if np.isnan(c1_low_new) else round(c1_low_new, 4),
        "obs_cif2_all_low_new": None if np.isnan(c2_low_new) else round(c2_low_new, 4),
        "obs_cif1_all_low_old": None if np.isnan(c1_low_old) else round(c1_low_old, 4),
        "reclass_matrix_3x3": mat.tolist(),
    }


# -------------------------------------------------------------------------
# WHO GHO 2023 Six-Country Female Life-Table Competing-Risk Transportability
# -------------------------------------------------------------------------
def run_who_lifetable_transport(r_res):
    who_raw = json.loads((RAW_DIR / "validation/who_gho_female_lifetables_2019_2023.json").read_text(encoding="utf-8"))
    rows = who_raw.get("value", [])

    # Parse 5-year age-specific female mortality probabilities (5qx) for 2023 (and 2019 pre-COVID check)
    age_bins_order = [
        ("AGEGROUP_YEARS40-44", 40, 45),
        ("AGEGROUP_YEARS45-49", 45, 50),
        ("AGEGROUP_YEARS50-54", 50, 55),
        ("AGEGROUP_YEARS55-59", 55, 60),
        ("AGEGROUP_YEARS60-64", 60, 65),
        ("AGEGROUP_YEARS65-69", 65, 70),
        ("AGEGROUP_YEARS70-74", 70, 75),
        ("AGEGROUP_YEARS75-79", 75, 80),
        ("AGEGROUP_YEARS80-84", 80, 85),
    ]
    countries = [
        ("JPN", "Japan"),
        ("SWE", "Sweden"),
        ("CAN", "Canada"),
        ("GBR", "United Kingdom"),
        ("USA", "United States"),
        ("CHN", "China"),
    ]

    def build_hazard_fn(country_code, year=2023):
        lut = {}
        for r in rows:
            if r["SpatialDim"] == country_code and r["TimeDim"] == year:
                lut[r["Dim2"]] = float(r["NumericValue"])
        # Convert 5qx to constant annual hazard within each 5-year age band: h = -ln(1 - 5qx)/5
        # For age >= 85, extrapolate via Gompertz slope from 75-79 -> 80-84
        h_bands = []
        for code, a0, a1 in age_bins_order:
            q5 = lut[code]
            h = -math.log(max(1.0 - q5, 1e-6)) / 5.0
            h_bands.append((a0, a1, h, q5))
        h_75 = h_bands[-2][2]
        h_80 = h_bands[-1][2]
        gompertz_r = math.log(h_80 / h_75) / 5.0

        def annual_mort_hazard(attained_age):
            for a0, a1, h, _ in h_bands:
                if a0 <= attained_age < a1:
                    return h
            if attained_age < 40:
                return h_bands[0][2]
            return h_80 * math.exp(gompertz_r * (attained_age - 82.5))

        return annual_mort_hazard, {f"{a0}-{a1-1}": round(q5, 4) for _, a0, a1, _, q5 in [(c, a0, a1, h, q) for (c, a0, a1), (_, _, h, q) in zip(age_bins_order, h_bands)]}

    # Empirical contemporary 5-to-10y cause-specific annual recurrence hazards by nodal stage from SCAN-B T5
    sb_nod = r_res["cif_audits"]["scanb_t5_5to10y"]["by_nodal"]
    # Cause-specific constant annual hazard lambda_rec = -ln(1 - km1_5y) / 5
    stage_hazards = {}
    for st_k, lbl in [("N0", "N0 (Node-Negative)"), ("N1_1to3", "N1 (1-3 Positive Nodes)"), ("N2plus_4plus", "N2+ (>=4 Positive Nodes)")]:
        km5 = float(sb_nod[st_k]["km1"])
        stage_hazards[st_k] = {
            "label": lbl,
            "scanb_km_5to10y": round(km5, 5),
            "annual_cs_hazard": round(-math.log(1.0 - km5) / 5.0, 6),
        }
    # Also add East Asian GSE20685 empirical Luminal IV-VI overall 5-10y annual recurrence hazard
    gse_km5 = float(r_res["cif_audits"]["gse_t5_luminal_5to10y"]["km1"])
    stage_hazards["GSE20685_Luminal"] = {
        "label": "East Asian GSE20685 Luminal IV-VI",
        "scanb_km_5to10y": round(gse_km5, 5),
        "annual_cs_hazard": round(-math.log(1.0 - gse_km5) / 5.0, 6),
    }

    # Integrate exact 5-year post-landmark (Years 5->10) & 10-year post-landmark (Years 5->15) competing risks
    def integrate_cif(age_dx, lam_rec, mort_fn, horizon=5.0, steps=200):
        dt = horizon / steps
        S_all = 1.0
        cif_rec = 0.0
        cif_comp = 0.0
        for k in range(steps):
            u_mid = (k + 0.5) * dt
            att_age = age_dx + 5.0 + u_mid  # attained age at landmark + u
            lam_c = mort_fn(att_age)
            lam_tot = lam_rec + lam_c
            # Exact step integration over [u, u+dt]
            step_surv = math.exp(-lam_tot * dt)
            step_fail = S_all * (1.0 - step_surv)
            cif_rec += step_fail * (lam_rec / lam_tot)
            cif_comp += step_fail * (lam_c / lam_tot)
            S_all *= step_surv
        km_naive = 1.0 - math.exp(-lam_rec * horizon)
        rel_bias = (km_naive - cif_rec) / cif_rec * 100.0 if cif_rec > 0 else 0.0
        return cif_rec, cif_comp, km_naive, rel_bias

    ages_grid = np.arange(45.0, 85.5, 0.5)
    grid_rows = []
    country_summary = {}

    for code, cname in countries:
        mort_fn_2023, q5_2023 = build_hazard_fn(code, 2023)
        mort_fn_2019, q5_2019 = build_hazard_fn(code, 2019)
        cs_entry = {
            "country": cname,
            "who_2023_5qx": q5_2023,
            "who_2019_5qx": q5_2019,
            "inversion_age_5to10y": {},
            "inversion_age_5to15y": {},
            "inversion_age_5to10y_2019": {},
            "at_age70_dx_5to10y": {},
            "at_age75_dx_5to10y": {},
        }
        for st_k in ["N0", "N1_1to3", "N2plus_4plus", "GSE20685_Luminal"]:
            lam = stage_hazards[st_k]["annual_cs_hazard"]
            # Find exact inversion age for 5->10y (2023), 5->15y (2023), and 5->10y (2019)
            for hor, mfn, target_key in [
                (5.0, mort_fn_2023, "inversion_age_5to10y"),
                (10.0, mort_fn_2023, "inversion_age_5to15y"),
                (5.0, mort_fn_2019, "inversion_age_5to10y_2019"),
            ]:
                diffs = []
                for a in ages_grid:
                    cr, cc, kmn, rb = integrate_cif(a, lam, mfn, horizon=hor)
                    diffs.append(cc - cr)
                    if hor == 5.0 and mfn is mort_fn_2023 and st_k in ("N0", "N1_1to3", "N2plus_4plus"):
                        grid_rows.append({
                            "country_code": code, "country": cname, "stage": st_k,
                            "age_dx": a, "attained_age_t5": a + 5.0,
                            "cif_rec_5y": round(cr, 5), "cif_comp_5y": round(cc, 5),
                            "km_naive_5y": round(kmn, 5), "rel_bias_pct": round(rb, 2),
                        })
                diffs = np.array(diffs)
                idx_pos = np.where(diffs >= 0)[0]
                if len(idx_pos) > 0 and idx_pos[0] > 0:
                    i = idx_pos[0]
                    inv_a = ages_grid[i - 1] + (0 - diffs[i - 1]) / (diffs[i] - diffs[i - 1]) * (ages_grid[i] - ages_grid[i - 1])
                    cs_entry[target_key][st_k] = round(float(inv_a), 1)
                elif len(idx_pos) > 0:
                    cs_entry[target_key][st_k] = float(ages_grid[0])
                else:
                    cs_entry[target_key][st_k] = None

            # Point snapshots at dx age 70 (attained 75) & dx age 75 (attained 80)
            for age_pt, key_pt in [(70.0, "at_age70_dx_5to10y"), (75.0, "at_age75_dx_5to10y")]:
                cr, cc, kmn, rb = integrate_cif(age_pt, lam, mort_fn_2023, horizon=5.0)
                cs_entry[key_pt][st_k] = {
                    "cif_rec": round(cr, 4), "cif_comp": round(cc, 4),
                    "km_naive": round(kmn, 4), "rel_bias_pct": round(rb, 1),
                    "inv_ratio": round(cc / cr, 2) if cr > 0 else None,
                }
        country_summary[code] = cs_entry

    pd.DataFrame(grid_rows).to_csv(CURVE_DIR / "who_2023_lifetable_transport.csv", index=False)
    return {"stage_empirical_hazards": stage_hazards, "countries": country_summary}


# -------------------------------------------------------------------------
# Baseline Table 1 Summary Statistics Across All 6 Cohorts
# -------------------------------------------------------------------------
def build_baseline_summary(prep):
    sb = pd.read_csv(COHORT_DIR / "scanb_t5.csv")
    mt = pd.read_csv(COHORT_DIR / "metabric_t5.csv")
    tc = pd.read_csv(COHORT_DIR / "tcga_t5_csm.csv")
    gs = pd.read_csv(COHORT_DIR / "gse20685_t5.csv")

    def q_med_iqr(s):
        s = pd.to_numeric(s, errors="coerce").dropna()
        if len(s) == 0:
            return None
        return {
            "median": round(float(s.median()), 1),
            "q25": round(float(s.quantile(0.25)), 1),
            "q75": round(float(s.quantile(0.75)), 1),
            "mean": round(float(s.mean()), 1),
            "sd": round(float(s.std(ddof=1)), 1),
        }

    def pct_cnt(cond, denom):
        c = int(cond.sum())
        return {"n": c, "pct": round(c / denom * 100, 1) if denom > 0 else 0.0}

    def summarize_lm(df, time_col, status_col, has_grade=True, has_pr=True, has_chemo=True, has_pam50=True, has_cts5=True):
        n = len(df)
        out = {
            "n_t5": int(n),
            "age": q_med_iqr(df["age"]),
            "age_grp": {ag: pct_cnt(df["age_grp"] == ag, n) for ag in ["<=50", "51-65", "66-75", ">75"]},
            "nodal_N0": pct_cnt(df["nodal_cat"] == 0, df["nodal_cat"].notna().sum()),
            "nodal_N1": pct_cnt(df["nodal_cat"] == 1, df["nodal_cat"].notna().sum()),
            "nodal_N2plus": pct_cnt(df["nodal_cat"] == 2, df["nodal_cat"].notna().sum()),
            "nodal_missing": int(df["nodal_cat"].isna().sum()),
            "post5y_followup_yr": q_med_iqr(df[time_col]),
            "total_followup_yr": q_med_iqr(df[time_col] + 5.0),
            "max_total_followup_yr": round(float((df[time_col] + 5.0).max()), 1),
            "event1_n": int((df[status_col] == 1).sum()),
            "event2_n": int((df[status_col] == 2).sum()),
        }
        if "size_mm" in df.columns:
            out["size_mm"] = q_med_iqr(df["size_mm"])
            out["size_missing"] = int(df["size_mm"].isna().sum())
        if has_grade and "grade" in df.columns:
            gn = df["grade"].notna().sum()
            out["grade_1"] = pct_cnt(df["grade"] == 1, gn)
            out["grade_2"] = pct_cnt(df["grade"] == 2, gn)
            out["grade_3"] = pct_cnt(df["grade"] == 3, gn)
            out["grade_missing"] = int(df["grade"].isna().sum())
        if has_pr and "pr_pos" in df.columns:
            pn = df["pr_pos"].notna().sum()
            out["pr_pos"] = pct_cnt(df["pr_pos"] == 1, pn)
            out["pr_missing"] = int(df["pr_pos"].isna().sum())
        if has_chemo and "chemo" in df.columns:
            cn = df["chemo"].notna().sum()
            out["chemo_yes"] = pct_cnt(df["chemo"] == 1, cn)
            out["chemo_missing"] = int(df["chemo"].isna().sum())
        if "endo_confirmed" in df.columns:
            out["endo_yes"] = pct_cnt(df["endo_confirmed"] == 1, n)
        if has_pam50 and "pam50_grp" in df.columns:
            out["pam50_LumA"] = pct_cnt(df["pam50_grp"] == "LumA", n)
            out["pam50_LumB"] = pct_cnt(df["pam50_grp"] == "LumB", n)
            out["pam50_NonLum"] = pct_cnt(df["pam50_grp"] == "Non-Luminal", n)
        if has_cts5 and "cts5_cat" in df.columns:
            ctn = df["cts5_cat"].notna().sum()
            out["cts5_score"] = q_med_iqr(df["cts5_score"])
            out["cts5_Low"] = pct_cnt(df["cts5_cat"] == "Low", ctn)
            out["cts5_Intermediate"] = pct_cnt(df["cts5_cat"] == "Intermediate", ctn)
            out["cts5_High"] = pct_cnt(df["cts5_cat"] == "High", ctn)
        return out

    return {
        "SCANB_T5": summarize_lm(sb, "lm_time", "lm_status"),
        "METABRIC_T5": summarize_lm(mt, "lm_time", "lm_status"),
        "TCGA_T5_CSM": summarize_lm(tc, "lm_time", "lm_status", has_grade=False, has_pr=False, has_chemo=False, has_pam50=True, has_cts5=False),
        "GSE20685_T5_AllM0": summarize_lm(gs, "lm_time", "lm_status", has_grade=False, has_pr=False, has_chemo=True, has_pam50=False, has_cts5=False),
        "GSE20685_T5_Luminal": summarize_lm(gs[gs["luminal_kao"] == 1], "lm_time", "lm_status", has_grade=False, has_pr=False, has_chemo=True, has_pam50=False, has_cts5=False),
    }


def main():
    prep = json.loads((RES_DIR / "cohort_prep_summary.json").read_text(encoding="utf-8"))
    r_res = json.loads((RES_DIR / "r_competing_risk_results.json").read_text(encoding="utf-8"))

    sb = pd.read_csv(PRED_DIR / "scanb_t5_predictions.csv")
    mt = pd.read_csv(PRED_DIR / "metabric_t5_predictions.csv")
    tc_csm = pd.read_csv(PRED_DIR / "tcga_t5_csm_predictions.csv")
    tc_pfs = pd.read_csv(PRED_DIR / "tcga_t5_pfs_predictions.csv")
    gs = pd.read_csv(PRED_DIR / "gse20685_t5_predictions.csv")

    print("1. Computing IPCW competing-risk discrimination, calibration & Brier (500 bootstraps)...")
    perf = {}

    # SCAN-B T5 (5 -> 10y, tau = 5.0)
    perf["SCANB_5to10y"] = {
        "dowsett_cts5": bootstrap_metrics(sb["lm_time"].values, sb["lm_status"].values, sb["dowsett_cts5_5y"].values, 5.0),
        "cv_cts5_cox": bootstrap_metrics(sb["lm_time"].values, sb["lm_status"].values, sb["cv_cts5_cox_5y"].values, 5.0),
        "cv_cscox_clin": bootstrap_metrics(sb["lm_time"].values, sb["lm_status"].values, sb["cv_cscox_clin_5y"].values, 5.0),
        "cv_crlm5_clin": bootstrap_metrics(sb["lm_time"].values, sb["lm_status"].values, sb["cv_crlm5_clin_5y"].values, 5.0),
        "cv_crlm5_pam50": bootstrap_metrics(sb["lm_time"].values, sb["lm_status"].values, sb["cv_crlm5_pam50_5y"].values, 5.0),
        "cv_crlm5_ror": bootstrap_metrics(sb["lm_time"].values, sb["lm_status"].values, sb["cv_crlm5_ror_5y"].values, 5.0),
        "ext_from_metabric_clin_raw": bootstrap_metrics(sb["lm_time"].values, sb["lm_status"].values, sb["ext_met_clin_raw_5y"].values, 5.0),
        "ext_from_metabric_clin_recal": bootstrap_metrics(sb["lm_time"].values, sb["lm_status"].values, sb["ext_met_clin_recal_5y"].values, 5.0),
        "ext_from_metabric_pam50_raw": bootstrap_metrics(sb["lm_time"].values, sb["lm_status"].values, sb["ext_met_pam50_raw_5y"].values, 5.0),
        "ext_from_metabric_pam50_recal": bootstrap_metrics(sb["lm_time"].values, sb["lm_status"].values, sb["ext_met_pam50_recal_5y"].values, 5.0),
    }

    # Older subgroup (>65 yr at dx) calibration spotlight in SCAN-B & METABRIC!
    sb_old = sb[sb["age_grp"].isin(["66-75", ">75"])]
    mt_old = mt[mt["age_grp"].isin(["66-75", ">75"])]
    perf["Older_gt65_Calibration_Spotlight"] = {
        "SCANB_gt65_dowsett_cts5": bootstrap_metrics(sb_old["lm_time"].values, sb_old["lm_status"].values, sb_old["dowsett_cts5_5y"].values, 5.0),
        "SCANB_gt65_cv_cscox": bootstrap_metrics(sb_old["lm_time"].values, sb_old["lm_status"].values, sb_old["cv_cscox_clin_5y"].values, 5.0),
        "SCANB_gt65_cv_crlm5": bootstrap_metrics(sb_old["lm_time"].values, sb_old["lm_status"].values, sb_old["cv_crlm5_clin_5y"].values, 5.0),
        "SCANB_gt65_ext_met_recal": bootstrap_metrics(sb_old["lm_time"].values, sb_old["lm_status"].values, sb_old["ext_met_clin_recal_5y"].values, 5.0),
        "METABRIC_gt65_5to10y_dowsett_cts5": bootstrap_metrics(mt_old["lm_time"].values, mt_old["lm_status"].values, mt_old["dowsett_cts5_5y"].values, 5.0),
        "METABRIC_gt65_5to10y_cv_cscox": bootstrap_metrics(mt_old["lm_time"].values, mt_old["lm_status"].values, mt_old["cv_cscox_clin_5y"].values, 5.0),
        "METABRIC_gt65_5to10y_cv_crlm5": bootstrap_metrics(mt_old["lm_time"].values, mt_old["lm_status"].values, mt_old["cv_crlm5_clin_5y"].values, 5.0),
        "METABRIC_gt65_5to15y_cv_cscox": bootstrap_metrics(mt_old["lm_time"].values, mt_old["lm_status"].values, mt_old["cv_cscox_clin_10y"].values, 10.0),
        "METABRIC_gt65_5to15y_cv_crlm5": bootstrap_metrics(mt_old["lm_time"].values, mt_old["lm_status"].values, mt_old["cv_crlm5_clin_10y"].values, 10.0),
        "METABRIC_gt65_5to15y_ext_sb_recal": bootstrap_metrics(mt_old["lm_time"].values, mt_old["lm_status"].values, mt_old["ext_sb_clin_recal_10y"].values, 10.0),
    }

    # METABRIC T5 (5 -> 10y, tau = 5.0)
    perf["METABRIC_5to10y"] = {
        "dowsett_cts5": bootstrap_metrics(mt["lm_time"].values, mt["lm_status"].values, mt["dowsett_cts5_5y"].values, 5.0),
        "cv_cts5_cox": bootstrap_metrics(mt["lm_time"].values, mt["lm_status"].values, mt["cv_cts5_cox_5y"].values, 5.0),
        "cv_cscox_clin": bootstrap_metrics(mt["lm_time"].values, mt["lm_status"].values, mt["cv_cscox_clin_5y"].values, 5.0),
        "cv_crlm5_clin": bootstrap_metrics(mt["lm_time"].values, mt["lm_status"].values, mt["cv_crlm5_clin_5y"].values, 5.0),
        "cv_crlm5_pam50": bootstrap_metrics(mt["lm_time"].values, mt["lm_status"].values, mt["cv_crlm5_pam50_5y"].values, 5.0),
        "ext_from_scanb_clin_raw": bootstrap_metrics(mt["lm_time"].values, mt["lm_status"].values, mt["ext_sb_clin_raw_5y"].values, 5.0),
        "ext_from_scanb_clin_recal": bootstrap_metrics(mt["lm_time"].values, mt["lm_status"].values, mt["ext_sb_clin_recal_5y"].values, 5.0),
        "ext_from_scanb_pam50_recal": bootstrap_metrics(mt["lm_time"].values, mt["lm_status"].values, mt["ext_sb_pam50_recal_5y"].values, 5.0),
    }

    # METABRIC T5 (5 -> 15y, tau = 10.0)
    perf["METABRIC_5to15y"] = {
        "cv_cts5_cox": bootstrap_metrics(mt["lm_time"].values, mt["lm_status"].values, mt["cv_cts5_cox_10y"].values, 10.0),
        "cv_cscox_clin": bootstrap_metrics(mt["lm_time"].values, mt["lm_status"].values, mt["cv_cscox_clin_10y"].values, 10.0),
        "cv_crlm5_clin": bootstrap_metrics(mt["lm_time"].values, mt["lm_status"].values, mt["cv_crlm5_clin_10y"].values, 10.0),
        "cv_crlm5_pam50": bootstrap_metrics(mt["lm_time"].values, mt["lm_status"].values, mt["cv_crlm5_pam50_10y"].values, 10.0),
        "ext_from_scanb_clin_recal": bootstrap_metrics(mt["lm_time"].values, mt["lm_status"].values, mt["ext_sb_clin_recal_10y"].values, 10.0),
        "ext_from_scanb_pam50_recal": bootstrap_metrics(mt["lm_time"].values, mt["lm_status"].values, mt["ext_sb_pam50_recal_10y"].values, 10.0),
    }

    # External TCGA-BRCA (5 -> 10y CSM & PFS) & Taiwan GSE20685 (5 -> 10y & 5 -> 12y)
    perf["TCGA_5to10y"] = {
        "csm_ext_from_metabric_raw": bootstrap_metrics(tc_csm["lm_time"].values, tc_csm["lm_status"].values, tc_csm["ext_met_csm_5y"].values, 5.0),
        "csm_ext_from_metabric_recal": bootstrap_metrics(tc_csm["lm_time"].values, tc_csm["lm_status"].values, tc_csm["ext_met_csm_recal_5y"].values, 5.0),
        "pfs_ext_from_scanb": bootstrap_metrics(tc_pfs["lm_time"].values, tc_pfs["lm_status"].values, tc_pfs["ext_sb_stage_5y"].values, 5.0),
    }

    gs_lum = gs[gs["luminal_kao"] == 1]
    perf["GSE20685_EastAsia"] = {
        "allm0_5to10y_ext_from_scanb": bootstrap_metrics(gs["lm_time"].values, gs["lm_status"].values, gs["ext_sb_stage_5y"].values, 5.0),
        "allm0_5to10y_ext_from_metabric_raw": bootstrap_metrics(gs["lm_time"].values, gs["lm_status"].values, gs["ext_met_stage_5y"].values, 5.0),
        "allm0_5to10y_ext_from_metabric_recal": bootstrap_metrics(gs["lm_time"].values, gs["lm_status"].values, gs["ext_met_stage_recal_5y"].values, 5.0),
        "allm0_5to12y_ext_from_metabric": bootstrap_metrics(gs["lm_time"].values, gs["lm_status"].values, gs["ext_met_stage_7y"].values, 7.0),
        "luminal_5to10y_ext_from_scanb": bootstrap_metrics(gs_lum["lm_time"].values, gs_lum["lm_status"].values, gs_lum["ext_sb_stage_5y"].values, 5.0),
        "luminal_5to10y_ext_from_metabric_recal": bootstrap_metrics(gs_lum["lm_time"].values, gs_lum["lm_status"].values, gs_lum["ext_met_stage_recal_5y"].values, 5.0),
    }

    # Quintile Calibration Bins for Figure 3
    cal_curves = {
        "SCANB_5to10y_dowsett_cts5": calibration_bins(sb["lm_time"].values, sb["lm_status"].values, sb["dowsett_cts5_5y"].values, 5.0, 5),
        "SCANB_5to10y_cv_crlm5_clin": calibration_bins(sb["lm_time"].values, sb["lm_status"].values, sb["cv_crlm5_clin_5y"].values, 5.0, 5),
        "SCANB_5to10y_ext_met_raw": calibration_bins(sb["lm_time"].values, sb["lm_status"].values, sb["ext_met_clin_raw_5y"].values, 5.0, 5),
        "SCANB_5to10y_ext_met_recal": calibration_bins(sb["lm_time"].values, sb["lm_status"].values, sb["ext_met_clin_recal_5y"].values, 5.0, 5),
        "METABRIC_5to10y_dowsett_cts5": calibration_bins(mt["lm_time"].values, mt["lm_status"].values, mt["dowsett_cts5_5y"].values, 5.0, 5),
        "METABRIC_5to10y_ext_sb_raw": calibration_bins(mt["lm_time"].values, mt["lm_status"].values, mt["ext_sb_clin_raw_5y"].values, 5.0, 5),
        "METABRIC_5to10y_ext_sb_recal": calibration_bins(mt["lm_time"].values, mt["lm_status"].values, mt["ext_sb_clin_recal_5y"].values, 5.0, 5),
        "METABRIC_5to15y_cv_cscox": calibration_bins(mt["lm_time"].values, mt["lm_status"].values, mt["cv_cscox_clin_10y"].values, 10.0, 5),
        "METABRIC_5to15y_cv_crlm5_clin": calibration_bins(mt["lm_time"].values, mt["lm_status"].values, mt["cv_crlm5_clin_10y"].values, 10.0, 5),
        "METABRIC_5to15y_ext_sb_recal": calibration_bins(mt["lm_time"].values, mt["lm_status"].values, mt["ext_sb_clin_recal_10y"].values, 10.0, 5),
        "GSE20685_5to10y_ext_met_recal": calibration_bins(gs["lm_time"].values, gs["lm_status"].values, gs["ext_met_stage_recal_5y"].values, 5.0, 4),
    }

    print("2. Computing Vickers-Elkin Competing-Risk Decision Curve Analysis (DCA)...")
    pts_5y = np.round(np.arange(0.01, 0.205, 0.005), 4)
    pts_10y = np.round(np.arange(0.02, 0.355, 0.01), 4)

    dca_sb = competing_risk_dca(
        sb["lm_time"].values, sb["lm_status"].values,
        {
            "dowsett_cts5": sb["dowsett_cts5_5y"].values,
            "cscox_clin": sb["cv_cscox_clin_5y"].values,
            "crlm5_clin": sb["cv_crlm5_clin_5y"].values,
            "crlm5_pam50": sb["cv_crlm5_pam50_5y"].values,
            "crlm5_ror": sb["cv_crlm5_ror_5y"].values,
            "ext_met_recal": sb["ext_met_clin_recal_5y"].values,
        },
        tau=5.0, thresholds=pts_5y,
    )
    dca_sb.to_csv(CURVE_DIR / "dca_scanb_5to10y.csv", index=False)

    dca_mt_5y = competing_risk_dca(
        mt["lm_time"].values, mt["lm_status"].values,
        {
            "dowsett_cts5": mt["dowsett_cts5_5y"].values,
            "cscox_clin": mt["cv_cscox_clin_5y"].values,
            "crlm5_clin": mt["cv_crlm5_clin_5y"].values,
            "crlm5_pam50": mt["cv_crlm5_pam50_5y"].values,
            "ext_sb_recal": mt["ext_sb_clin_recal_5y"].values,
        },
        tau=5.0, thresholds=pts_5y,
    )
    dca_mt_5y.to_csv(CURVE_DIR / "dca_metabric_5to10y.csv", index=False)

    dca_mt_10y = competing_risk_dca(
        mt["lm_time"].values, mt["lm_status"].values,
        {
            "cts5_cox": mt["cv_cts5_cox_10y"].values,
            "cscox_clin": mt["cv_cscox_clin_10y"].values,
            "crlm5_clin": mt["cv_crlm5_clin_10y"].values,
            "crlm5_pam50": mt["cv_crlm5_pam50_10y"].values,
            "ext_sb_recal": mt["ext_sb_clin_recal_10y"].values,
        },
        tau=10.0, thresholds=pts_10y,
    )
    dca_mt_10y.to_csv(CURVE_DIR / "dca_metabric_5to15y.csv", index=False)

    def extract_dca_highlights(df_dca, pts_list):
        out = {}
        for pt in pts_list:
            sub = df_dca[np.isclose(df_dca["threshold"], pt)]
            if len(sub) > 0:
                out[f"{int(round(pt*100))}pct"] = sub.iloc[0].to_dict()
        return out

    dca_summary = {
        "SCANB_5to10y": extract_dca_highlights(dca_sb, [0.03, 0.05, 0.07, 0.10]),
        "METABRIC_5to10y": extract_dca_highlights(dca_mt_5y, [0.05, 0.08, 0.10, 0.15]),
        "METABRIC_5to15y": extract_dca_highlights(dca_mt_10y, [0.10, 0.15, 0.20, 0.25]),
    }

    print("3. Computing Competing-Risk NRI & Safe De-Escalation Quadrant Audit...")
    nri_res = {
        "SCANB_5to10y_crlm5_vs_dowsett_cts5": competing_risk_nri(
            sb["lm_time"].values, sb["lm_status"].values,
            sb["dowsett_cts5_5y"].values, sb["cv_crlm5_clin_5y"].values, tau=5.0, cutoffs=(0.05, 0.10)
        ),
        "SCANB_5to10y_crlm5_ror_vs_dowsett_cts5": competing_risk_nri(
            sb["lm_time"].values, sb["lm_status"].values,
            sb["dowsett_cts5_5y"].values, sb["cv_crlm5_ror_5y"].values, tau=5.0, cutoffs=(0.05, 0.10)
        ),
        "SCANB_5to10y_ext_met_recal_vs_dowsett_cts5": competing_risk_nri(
            sb["lm_time"].values, sb["lm_status"].values,
            sb["dowsett_cts5_5y"].values, sb["ext_met_clin_recal_5y"].values, tau=5.0, cutoffs=(0.05, 0.10)
        ),
        "SCANB_gt65_crlm5_vs_dowsett_cts5": competing_risk_nri(
            sb_old["lm_time"].values, sb_old["lm_status"].values,
            sb_old["dowsett_cts5_5y"].values, sb_old["cv_crlm5_clin_5y"].values, tau=5.0, cutoffs=(0.05, 0.10)
        ),
        "METABRIC_5to10y_crlm5_vs_dowsett_cts5": competing_risk_nri(
            mt["lm_time"].values, mt["lm_status"].values,
            mt["dowsett_cts5_5y"].values, mt["cv_crlm5_clin_5y"].values, tau=5.0, cutoffs=(0.05, 0.10)
        ),
        "METABRIC_5to15y_crlm5_vs_cscox": competing_risk_nri(
            mt["lm_time"].values, mt["lm_status"].values,
            mt["cv_cscox_clin_10y"].values, mt["cv_crlm5_clin_10y"].values, tau=10.0, cutoffs=(0.10, 0.20)
        ),
        "METABRIC_gt65_5to15y_crlm5_vs_cscox": competing_risk_nri(
            mt_old["lm_time"].values, mt_old["lm_status"].values,
            mt_old["cv_cscox_clin_10y"].values, mt_old["cv_crlm5_clin_10y"].values, tau=10.0, cutoffs=(0.10, 0.20)
        ),
    }

    # Safe De-Escalation Decision Quadrant Summary (SCAN-B 5->10y: Low late rec <5% vs Competing Death > Recurrence)
    quad_sb = sb.dropna(subset=["cv_crlm5_clin_5y", "cv_comp_death_5y"]).copy()
    quad_sb["safe_deesc_5pct"] = quad_sb["cv_crlm5_clin_5y"] < 0.05
    quad_sb["comp_exceeds_rec"] = quad_sb["cv_comp_death_5y"] > quad_sb["cv_crlm5_clin_5y"]
    quad_sb["strong_deesc"] = quad_sb["safe_deesc_5pct"] & quad_sb["comp_exceeds_rec"]
    quad_sb["escalate_10pct"] = quad_sb["cv_crlm5_clin_5y"] >= 0.10

    def summarize_quad(df_q, mask, tau):
        sub = df_q[mask]
        c1, c2 = aalen_johansen_cif(sub["lm_time"].values, sub["lm_status"].values, tau)
        return {
            "n": int(len(sub)),
            "pct_cohort": round(len(sub) / len(df_q) * 100, 1),
            "obs_cif_rec": round(c1, 4),
            "obs_cif_comp": round(c2, 4),
            "mean_pred_rec": round(float(sub["cv_crlm5_clin_5y"].mean()), 4) if tau == 5.0 else round(float(sub["cv_crlm5_clin_10y"].mean()), 4),
            "mean_pred_comp": round(float(sub["cv_comp_death_5y"].mean()), 4) if tau == 5.0 else round(float(sub["cv_comp_death_10y"].mean()), 4),
        }

    deesc_quadrants = {
        "SCANB_5to10y": {
            "total_n": int(len(quad_sb)),
            "safe_deesc_pred_lt5pct": summarize_quad(quad_sb, quad_sb["safe_deesc_5pct"], 5.0),
            "strong_deesc_lt5pct_and_comp_gt_rec": summarize_quad(quad_sb, quad_sb["strong_deesc"], 5.0),
            "intermediate_5_to_10pct": summarize_quad(quad_sb, (quad_sb["cv_crlm5_clin_5y"] >= 0.05) & (quad_sb["cv_crlm5_clin_5y"] < 0.10), 5.0),
            "high_risk_ge10pct": summarize_quad(quad_sb, quad_sb["escalate_10pct"], 5.0),
        }
    }

    print("4. Running WHO GHO 2023 Six-Country Female Life-Table Transportability...")
    who_transport = run_who_lifetable_transport(r_res)

    print("5. Building Baseline Table 1 & Freezing Master Results JSON...")
    baseline = build_baseline_summary(prep)

    master = {
        "meta": {
            "topic_id": "study",
            "title": "Competing Non-Cancer Mortality versus Late Recurrence Beyond Year 5 in Early ER-Positive Breast Cancer: Cross-Continental Calibration and Net-Benefit Decision Modeling for Extended Endocrine Therapy De-Escalation",
            "seed": 20260401,
            "target_journal": "International Journal of Cancer",
        },
        "cohort_flows": prep["flows"],
        "total_patients_screened_all_profiles": prep["total_cohort_patients_screened"],
        "total_unique_patients_screened": prep["total_unique_patients_screened"],
        "baseline_summary": baseline,
        "nordic_concordance": prep["nordic_concordance"],
        "cif_audits": r_res["cif_audits"],
        "regression_models": r_res["regression_models"],
        "inversion_ages": r_res["inversion_ages"],
        "recalibration_slopes": r_res["recalibration_slopes"],
        "model_performance": perf,
        "calibration_curves": cal_curves,
        "dca_summary": dca_summary,
        "nri_and_deescalation": nri_res,
        "deescalation_quadrants": deesc_quadrants,
        "who_2023_lifetable_transport": who_transport,
        "sensitivity": r_res["sensitivity"],
    }

    (RES_DIR / "master_results.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    print("SUCCESS! Froze _WORK/03_results/master_results.json")

    # Quick console executive summary of key clinical discoveries
    print("\n=== EXECUTIVE CLINICAL DISCOVERY SUMMARY ===")
    for cohort_k, label in [
        ("scanb_t5_5to10y", "SCAN-B T5 (5->10y)"),
        ("metabric_t5_rec_5to10y", "METABRIC T5 Rec (5->10y)"),
        ("metabric_t5_rec_5to15y", "METABRIC T5 Rec (5->15y)"),
        ("metabric_t5_csm_5to15y", "METABRIC T5 CSM (5->15y)"),
    ]:
        print(f"\n[{label}]")
        blk = r_res["cif_audits"][cohort_k]
        ov = blk["overall"]
        print(f"  Overall (n={ov['n']}): CIF_rec={ov['cif1']*100:.1f}%, CIF_comp={ov['cif2']*100:.1f}%, KM={ov['km1']*100:.1f}%, RelBias={ov['rel_bias_pct']}%, InvRatio={ov['inv_ratio']}")
        for ag in ["<=50", "51-65", "66-75", ">75"]:
            x = blk["by_age"][ag]
            print(f"    Age {ag:5s} (n={x['n']:4d}): CIF1={x['cif1']*100:5.1f}%, CIF2={x['cif2']*100:5.1f}%, KM1={x['km1']*100:5.1f}%, RelBias={x['rel_bias_pct']}%, Ratio={x['inv_ratio']}")

    print("\n[CTS5 AGE PARADOX: Age per 10y]")
    for mk in ["scanb_t5", "metabric_t5_rec"]:
        rm = r_res["regression_models"][mk]
        print(f"  {mk}: CS-Cox HR={rm['cs_cox_clin']['age_10y']['hr']} (p={rm['cs_cox_clin']['age_10y']['p']:.4g}) | "
              f"FG Rec sHR={rm['fg_rec_clin']['age_10y']['shr']} (p={rm['fg_rec_clin']['age_10y']['p']:.4g}) | "
              f"FG CompDeath sHR={rm['fg_comp_clin']['age_10y']['shr']} (p={rm['fg_comp_clin']['age_10y']['p']:.4g})")

    print("\n[MODEL DISCRIMINATION & CALIBRATION]")
    for sec in ["SCANB_5to10y", "METABRIC_5to10y", "METABRIC_5to15y", "Older_gt65_Calibration_Spotlight", "TCGA_5to10y", "GSE20685_EastAsia"]:
        print(f"  -- {sec}:")
        for mname, mv in perf[sec].items():
            if mv:
                print(f"     {mname:34s}: C={mv['c_index']} {mv['c_index_ci95']}, AUC={mv['auc']} {mv['auc_ci95']}, O/E={mv['oe_ratio']}, Brier={mv['brier']}, IPA={mv['ipa_pct']}%")

    print("\n[NRI & SAFE DE-ESCALATION]")
    for nk, nv in nri_res.items():
        print(f"  {nk:44s}: NRI={nv['nri_overall']} {nv['nri_overall_ci95']} (Ev={nv['nri_event']}, NonEv={nv['nri_nonevent']}), DownToLow={nv['pct_reclassified_down_to_low']}% (obs rec={nv['obs_cif1_down_to_low']}, comp={nv['obs_cif2_down_to_low']})")

    print("\n[WHO 2023 CROSS-COUNTRY INVERSION AGES (5->10y, N0 / N1 / N2+)]")
    for cc, cv in who_transport["countries"].items():
        ia = cv["inversion_age_5to10y"]
        print(f"  {cc} ({cv['country']:14s}): N0={ia['N0']}, N1={ia['N1_1to3']}, N2+={ia['N2plus_4plus']}, GSE_Lum={ia['GSE20685_Luminal']}")


if __name__ == "__main__":
    main()
