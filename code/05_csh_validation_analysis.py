#!/usr/bin/env python3
"""
Upgraded statistical core for 5-Year Landmark Competing-Risk Breast Cancer Study: 5-year landmark competing-risk
analysis of late breast-cancer recurrence versus non-cancer mortality.

Key methodological guarantees (protocol v1.1):
1. Strict post-landmark inclusion (>5.0 years follow-up; exact year-5 events/censoring excluded;
   TCGA cancer-mortality landmark strictly excludes pre-landmark progression <=5.0 years).
2. Paired ridge-penalized cause-specific Cox models (Event 1: recurrence; Event 2: non-cancer death)
   with restricted cubic spline of age and jointly integrated cumulative incidence functions (CIF1 + CIF2 <= 1).
3. Direct apples-to-apples CTS5 benchmarking on identical complete-case patients and distant-recurrence
   endpoint (DRFi in SCAN-B; RFS in METABRIC), plus a CTS5-anchored competing-risk pairing (CTS5-CR)
   combining CTS5 cause-1 ranking with the age-spline cause-2 competing-mortality hazard.
4. Honest frozen external validation in METABRIC (no refitting of baseline to evaluation outcomes),
   horizon-specific event counts and calibration slopes (5-year and 10-year separately), and properly
   paired cause-specific cross-fitted recalibration as a secondary diagnostic only.
5. Explicit 5-year follow-up support gating (>=10 patients at risk at 5 years per age-by-node stratum)
   and recorded-endocrine-therapy eligibility gating for trial-informed benefit-harm analysis
   (NSABP B-42, MA.17R, and ATLAS published trial estimates; zero observational causal inference).
"""
from __future__ import annotations

import json
import shutil
import time
import warnings
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
COH = RES / "cohorts"
CURVE = RES
PRED = RES / "predictions"
TAB = RES / "tables"
for d in (CURVE, PRED, TAB):
    d.mkdir(parents=True, exist_ok=True)

SEED = 20260401
N_BOOT = 200
PENALTY = 0.10
HORIZON = 5.0
SUPPORT_AT_RISK = 10
AGE_ORDER = ["<=50", "51-65", "66-75", ">75"]
COV_NAMES = ["age_lin", "age_rcs", "N1_1to3", "N2plus_4plus", "size_per_10mm", "grade", "pr_pos", "chemo"]

# Published randomized trial inputs (never estimated from observational cohorts).
# NSABP B-42 distant-recurrence HR and 7-year osteoporotic fracture CIFs:
# Mamounas et al., Lancet Oncol 2019 (PMID 30509771).
B42_HR, B42_HR_LO, B42_HR_HI = 0.72, 0.53, 0.97
B42_FX_LET, B42_FX_LET_LO, B42_FX_LET_HI = 5.4, 4.3, 6.6
B42_FX_PBO, B42_FX_PBO_LO, B42_FX_PBO_HI = 4.8, 3.8, 6.0
# MA.17R clinical fractures during extended letrozole, Table 3:
# Goss et al., N Engl J Med 2016 (PMID 27264120).
MA17_FX_LET_N, MA17_FX_LET_D = 133, 959
MA17_FX_PBO_N, MA17_FX_PBO_D = 88, 954
# ATLAS recurrence rate ratio during years 5-9 in ER-positive disease:
# Davies et al., Lancet 2013 (PMID 23219286).
ATLAS_RR, ATLAS_RR_LO, ATLAS_RR_HI = 0.90, 0.79, 1.02


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        if not np.isfinite(obj):
            return None
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    return obj


def rcs_term(age, knots):
    t1, t2, t3 = [float(k) for k in knots]
    scale = (t3 - t1) ** 2
    if scale <= 0:
        return np.zeros_like(age, dtype=float)

    def pos(x, t):
        return np.maximum(x - t, 0.0) ** 3

    term = pos(age, t1) - pos(age, t2) * (t3 - t1) / (t3 - t2) + pos(age, t3) * (t2 - t1) / (t3 - t2)
    return term / scale


def make_knots(age):
    k = np.quantile(np.asarray(age, float), [0.10, 0.50, 0.90])
    if not (k[0] < k[1] < k[2]):
        k = np.array([np.min(age), np.median(age), np.max(age)], float)
    return k


def design_frame(df, knots):
    age = df["age"].to_numpy(float)
    nodal = df["nodal_cat"].to_numpy(float)
    return np.column_stack([
        age,
        rcs_term(age, knots),
        (nodal == 1).astype(float),
        (nodal == 2).astype(float),
        df["size_mm"].to_numpy(float) / 10.0,
        df["grade"].to_numpy(float),
        df["pr_pos"].to_numpy(float),
        df["chemo"].to_numpy(float),
    ])


def standardize_fit(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (X - mu) / sd, mu, sd


def apply_standard(X, mu, sd):
    return (X - mu) / sd


def cox_parts(Xs, time, event, beta, penalizer):
    """Breslow partial likelihood, gradient, and Hessian. Data must be time-sorted."""
    lp = np.clip(Xs @ beta, -20, 20)
    elp = np.exp(lp)
    rev0 = np.cumsum(elp[::-1])[::-1]
    wX = elp[:, None] * Xs
    rev1 = np.cumsum(wX[::-1], axis=0)[::-1]
    outer = Xs[:, :, None] * Xs[:, None, :]
    rev2 = np.cumsum((elp[:, None, None] * outer)[::-1], axis=0)[::-1]
    n, p = Xs.shape
    grad = np.zeros(p)
    hess = np.zeros((p, p))
    ll = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and time[j] == time[i]:
            j += 1
        ev = np.flatnonzero(event[i:j] == 1) + i
        d = ev.size
        s0 = rev0[i]
        if d and s0 > 0:
            s1 = rev1[i]
            s2 = rev2[i]
            xbar = s1 / s0
            ll += float(lp[ev].sum() - d * np.log(s0))
            grad += Xs[ev].sum(axis=0) - d * xbar
            hess += d * (np.outer(xbar, xbar) - s2 / s0)
        i = j
    ll -= 0.5 * penalizer * float(beta @ beta)
    grad -= penalizer * beta
    hess -= penalizer * np.eye(p)
    return ll, grad, hess


def fit_cox(X, time, event, penalizer=PENALTY, max_iter=40):
    X = np.asarray(X, float)
    time = np.asarray(time, float)
    event = np.asarray(event, int)
    order = np.argsort(time, kind="mergesort")
    Xs, mu, sd = standardize_fit(X)
    Xs = Xs[order]
    time_s = time[order]
    event_s = event[order]
    beta = np.zeros(X.shape[1])
    ll, grad, hess = cox_parts(Xs, time_s, event_s, beta, penalizer)
    for _ in range(max_iter):
        try:
            delta = np.linalg.solve(-hess, grad)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(-hess, grad, rcond=None)[0]
        if not np.all(np.isfinite(delta)):
            break
        delta = np.clip(delta, -2.0, 2.0)
        step = 1.0
        accepted = False
        for _ls in range(12):
            trial = beta + step * delta
            ll_t, grad_t, hess_t = cox_parts(Xs, time_s, event_s, trial, penalizer)
            if np.isfinite(ll_t) and ll_t >= ll - 1e-8:
                beta, ll, grad, hess = trial, ll_t, grad_t, hess_t
                accepted = True
                break
            step *= 0.5
        if not accepted or np.max(np.abs(delta)) * step < 1e-8:
            break
    lp_sorted = np.clip(Xs @ beta, -20, 20)
    elp = np.exp(lp_sorted)
    rev0 = np.cumsum(elp[::-1])[::-1]
    jump_t = []
    jump_h = []
    n = len(time_s)
    i = 0
    while i < n:
        j = i + 1
        while j < n and time_s[j] == time_s[i]:
            j += 1
        d = int(np.sum(event_s[i:j] == 1))
        s0 = rev0[i]
        if d and s0 > 0 and time_s[i] > 0:
            jump_t.append(float(time_s[i]))
            jump_h.append(float(d / s0))
        i = j
    return {
        "beta": beta,
        "mu": mu,
        "sd": sd,
        "jump_t": np.asarray(jump_t, float),
        "jump_h": np.asarray(jump_h, float),
        "ll": float(ll),
        "order": order,
    }


def linear_predictor(X, fit):
    Xs = apply_standard(np.asarray(X, float), fit["mu"], fit["sd"])
    return np.clip(Xs @ fit["beta"], -20, 20)


def integrate_cif(lp1, lp2, fit1, fit2, horizon, hr1=1.0):
    """Joint CIF integration guaranteeing CIF1(t) + CIF2(t) <= 1."""
    lp1 = np.asarray(lp1, float)
    lp2 = np.asarray(lp2, float)
    n = lp1.size
    e1 = np.exp(lp1) * float(hr1)
    e2 = np.exp(lp2)
    t1, h1 = fit1["jump_t"], fit1["jump_h"]
    t2, h2 = fit2["jump_t"], fit2["jump_h"]
    mask1 = t1 <= horizon + 1e-12
    mask2 = t2 <= horizon + 1e-12
    times = np.unique(np.concatenate([t1[mask1], t2[mask2]])) if (mask1.any() or mask2.any()) else np.array([])
    cif1 = np.zeros(n)
    cif2 = np.zeros(n)
    surv = np.ones(n)
    h1_map = {round(t, 8): h for t, h in zip(t1, h1)}
    h2_map = {round(t, 8): h for t, h in zip(t2, h2)}
    for t in times:
        key = round(float(t), 8)
        dh1 = h1_map.get(key, 0.0) * e1
        dh2 = h2_map.get(key, 0.0) * e2
        tot = dh1 + dh2
        one_m = -np.expm1(-tot)
        use = tot > 1e-15
        share1 = np.zeros(n)
        share2 = np.zeros(n)
        share1[use] = dh1[use] / tot[use]
        share2[use] = dh2[use] / tot[use]
        cif1 += surv * one_m * share1
        cif2 += surv * one_m * share2
        surv *= np.exp(-tot)
    return np.clip(cif1, 0, 1), np.clip(cif2, 0, 1)


def fit_pair(X, time, status, penalizer=PENALTY):
    f1 = fit_cox(X, time, (status == 1).astype(int), penalizer)
    f2 = fit_cox(X, time, (status == 2).astype(int), penalizer)
    return f1, f2


def predict_pair(X, f1, f2, horizon, hr1=1.0):
    lp1 = linear_predictor(X, f1)
    lp2 = linear_predictor(X, f2)
    cif1, cif2 = integrate_cif(lp1, lp2, f1, f2, horizon, hr1=hr1)
    return lp1, lp2, cif1, cif2


def admin_outcome(time, status, horizon):
    time = np.asarray(time, float)
    status = np.asarray(status, int)
    st = np.where(time <= horizon, status, 0)
    tm = np.minimum(time, horizon)
    return tm, st


def aj_at(time, status, horizon):
    time = np.asarray(time, float)
    status = np.asarray(status, int)
    ok = np.isfinite(time) & np.isfinite(status) & (time > 0)
    time, status = time[ok], status[ok]
    n = int(time.size)
    empty = {
        "n": n, "n_event": 0, "n_competing": 0, "cif1": np.nan, "cif2": np.nan,
        "km1": np.nan, "n_risk": 0, "max_time": np.nan, "supported": False,
        "abs_bias": np.nan, "rel_bias_pct": np.nan, "inv_ratio": np.nan,
    }
    if n == 0:
        return empty
    n_event = int(((status == 1) & (time <= horizon)).sum())
    n_comp = int(((status == 2) & (time <= horizon)).sum())
    supported = bool(np.any(time >= horizon - 1e-9))
    order = np.argsort(time, kind="mergesort")
    time, status = time[order], status[order]
    at = n
    surv = 1.0
    km = 1.0
    c1 = 0.0
    c2 = 0.0
    i = 0
    while i < n and time[i] <= horizon + 1e-12:
        j = i + 1
        while j < n and time[j] == time[i]:
            j += 1
        d1 = int(np.sum(status[i:j] == 1))
        d2 = int(np.sum(status[i:j] == 2))
        if at > 0:
            c1 += surv * (d1 / at)
            c2 += surv * (d2 / at)
            surv *= 1 - (d1 + d2) / at
            km *= 1 - d1 / at
        at -= (j - i)
        i = j
    km1 = 1 - km
    rel = (km1 - c1) / c1 * 100 if c1 > 1e-8 else np.nan
    inv = c2 / c1 if c1 > 1e-8 else np.nan
    return {
        "n": n,
        "n_event": n_event,
        "n_competing": n_comp,
        "cif1": float(c1) if supported else np.nan,
        "cif2": float(c2) if supported else np.nan,
        "km1": float(km1) if supported else np.nan,
        "n_risk": int(np.sum(time >= horizon - 1e-9)),
        "max_time": float(time.max()),
        "supported": supported,
        "abs_bias": float(km1 - c1) if supported else np.nan,
        "rel_bias_pct": float(rel) if supported and np.isfinite(rel) else np.nan,
        "inv_ratio": float(inv) if supported and np.isfinite(inv) else np.nan,
    }


def aj_curve(time, status, grid):
    rows = []
    time = np.asarray(time, float)
    status = np.asarray(status, int)
    for t in grid:
        if t == 0:
            rows.append({"time": 0.0, "n_risk": int(time.size), "cif1": 0.0, "cif2": 0.0, "km1": 0.0})
            continue
        est = aj_at(time, status, t)
        if not est["supported"]:
            break
        rows.append({
            "time": float(t), "n_risk": est["n_risk"],
            "cif1": est["cif1"], "cif2": est["cif2"], "km1": est["km1"],
        })
    return rows


def km_censoring_left(time, status):
    """Left-limit Kaplan-Meier estimator of censoring survival P(C >= t)."""
    time = np.asarray(time, float)
    cens = (np.asarray(status, int) == 0).astype(int)
    order = np.argsort(time, kind="mergesort")
    time, cens = time[order], cens[order]
    n = len(time)
    at = n
    S = 1.0
    knots_t = [0.0]
    knots_s = [1.0]
    i = 0
    while i < n:
        j = i + 1
        while j < n and time[j] == time[i]:
            j += 1
        knots_t.append(float(time[i]))
        knots_s.append(float(S))
        d = int(cens[i:j].sum())
        if at > 0 and d:
            S *= 1 - d / at
        at -= (j - i)
        i = j
    kt = np.asarray(knots_t)
    ks = np.asarray(knots_s)

    def G(t):
        t = np.asarray(t, float)
        idx = np.searchsorted(kt, t, side="left") - 1
        idx = np.clip(idx, 0, len(ks) - 1)
        return np.maximum(ks[idx], 1e-3)

    return G


def ipcw_brier(time, status, pred, horizon):
    time = np.asarray(time, float)
    status = np.asarray(status, int)
    pred = np.asarray(pred, float)
    y = ((status == 1) & (time <= horizon)).astype(float)
    G = km_censoring_left(time, status)
    w = np.zeros(len(time))
    early = (time <= horizon) & (status != 0)
    late = time > horizon
    w[early] = 1.0 / G(time[early])
    w[late] = 1.0 / G(np.full(late.sum(), horizon))
    return float(np.sum(w * (y - pred) ** 2) / len(time))


def uno_cindex(time, status, risk, horizon):
    """Cause-specific IPCW C-index (competing events censored at T_j)."""
    time = np.asarray(time, float)
    status = np.asarray(status, int)
    risk = np.asarray(risk, float)
    G = km_censoring_left(time, status)
    events = np.flatnonzero((status == 1) & (time <= horizon) & (time > 0))
    if events.size < 5:
        return np.nan
    num = 0.0
    den = 0.0
    for i in events:
        later = np.flatnonzero(time > time[i])
        if later.size == 0:
            continue
        wt = 1.0 / (G(np.array([time[i]]))[0] ** 2)
        conc = np.sum(risk[i] > risk[later]) + 0.5 * np.sum(risk[i] == risk[later])
        den += wt * later.size
        num += wt * conc
    return float(num / den) if den > 0 else np.nan


def wolbers_cindex(time, status, risk, horizon):
    """Wolbers et al. (Biostatistics 2014) IPCW competing-risk C-index for cumulative incidence."""
    time = np.asarray(time, float)
    status = np.asarray(status, int)
    risk = np.asarray(risk, float)
    G = km_censoring_left(time, status)
    events = np.flatnonzero((status == 1) & (time <= horizon) & (time > 0))
    if events.size < 5:
        return np.nan
    num = 0.0
    den = 0.0
    for i in events:
        ti = time[i]
        gi = G(np.array([ti]))[0]
        later = np.flatnonzero(time > ti)
        if later.size:
            wt = 1.0 / (gi ** 2)
            num += wt * (np.sum(risk[i] > risk[later]) + 0.5 * np.sum(risk[i] == risk[later]))
            den += wt * later.size
        comp = np.flatnonzero((status == 2) & (time <= ti) & (time > 0))
        if comp.size:
            gj = G(time[comp])
            wts = 1.0 / (gi * gj)
            conc = (risk[i] > risk[comp]).astype(float) + 0.5 * (risk[i] == risk[comp]).astype(float)
            num += float(np.sum(wts * conc))
            den += float(np.sum(wts))
    return float(num / den) if den > 0 else np.nan


def ipcw_net_benefit(time, status, pred, horizon, threshold):
    time = np.asarray(time, float)
    status = np.asarray(status, int)
    pred = np.asarray(pred, float)
    G = km_censoring_left(time, status)
    treat = pred >= threshold
    odds = threshold / (1 - threshold)
    nb = 0.0
    n = len(time)
    early_event = (time <= horizon) & (status == 1)
    early_other = (time <= horizon) & (status == 2)
    late = time > horizon
    if early_event.any():
        nb += np.sum(treat[early_event] / G(time[early_event]))
    if early_other.any():
        nb -= odds * np.sum(treat[early_other] / G(time[early_other]))
    if late.any():
        nb -= odds * np.sum(treat[late] / G(np.full(late.sum(), horizon)))
    return float(nb / n)


def calibration_slope(lp, time, status, horizon):
    tm, st = admin_outcome(time, status, horizon)
    ev = (st == 1).astype(int)
    if ev.sum() < 8 or np.nanstd(lp) < 1e-8:
        return {"slope": np.nan, "se": np.nan, "lo": np.nan, "hi": np.nan}
    fit = fit_cox(np.asarray(lp, float).reshape(-1, 1), tm, ev, penalizer=0.0)
    slope = float(fit["beta"][0] / fit["sd"][0])
    Xs, _, _ = standardize_fit(np.asarray(lp, float).reshape(-1, 1))
    order = np.argsort(tm, kind="mergesort")
    _, _, hess = cox_parts(Xs[order], tm[order], ev[order], fit["beta"], 0.0)
    try:
        var_std = float(np.linalg.inv(-hess)[0, 0])
        se = np.sqrt(max(var_std, 0)) / float(fit["sd"][0])
    except np.linalg.LinAlgError:
        se = np.nan
    return {
        "slope": slope,
        "se": float(se) if np.isfinite(se) else np.nan,
        "lo": float(slope - 1.96 * se) if np.isfinite(se) else np.nan,
        "hi": float(slope + 1.96 * se) if np.isfinite(se) else np.nan,
    }


def observed_expected(time, status, pred, horizon):
    est = aj_at(time, status, horizon)
    mean_p = float(np.mean(pred))
    oe = float(est["cif1"] / mean_p) if est["supported"] and mean_p > 1e-8 else np.nan
    return {
        "oe_ratio": oe, "observed": est["cif1"], "expected": mean_p,
        "n_event": est["n_event"], "n_competing": est["n_competing"], "n": est["n"],
    }


def uncensored_auc(time, status, score, horizon):
    time = np.asarray(time, float)
    status = np.asarray(status, int)
    known = (time > horizon) | ((time <= horizon) & (status != 0))
    if known.sum() < 20:
        return np.nan
    y = ((status == 1) & (time <= horizon)).astype(int)
    yk = y[known]
    if yk.min() == yk.max():
        return np.nan
    return float(roc_auc_score(yk, np.asarray(score, float)[known]))


def cts5_category_risk(time, status, cat, horizon, train_idx, test_idx):
    out = np.full(test_idx.size, np.nan)
    for level in ["Low", "Intermediate", "High"]:
        tr = train_idx[cat[train_idx] == level]
        if tr.size == 0:
            continue
        est = aj_at(time[tr], status[tr], horizon)
        if not est["supported"]:
            continue
        out[cat[test_idx] == level] = est["cif1"]
    return out


def quantile_table(time, status, pred, horizon, n_q=5):
    pred = np.asarray(pred, float)
    qs = np.quantile(pred, np.linspace(0, 1, n_q + 1))
    qs[0] -= 1e-9
    qs[-1] += 1e-9
    rows = []
    for i in range(n_q):
        m = (pred > qs[i]) & (pred <= qs[i + 1])
        if m.sum() < 15:
            continue
        est = aj_at(time[m], status[m], horizon)
        rows.append({
            "quintile": i + 1,
            "n": int(m.sum()),
            "mean_predicted": float(pred[m].mean()),
            "observed": est["cif1"] if est["supported"] else None,
            "observed_competing": est["cif2"] if est["supported"] else None,
        })
    return rows


def r_half_up_1(val: float) -> float:
    return float(Decimal(str(val)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def pct_map(counts, labels):
    """Exact half-up percentages per cell without forced sum distortion."""
    total = int(sum(counts[k] for k in labels))
    return {
        k: {"n": int(counts[k]), "pct": r_half_up_1(100.0 * counts[k] / total) if total else 0.0}
        for k in labels
    }


def cont_summary(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"median": None, "q25": None, "q75": None, "mean": None, "sd": None}
    return {
        "median": float(np.median(x)),
        "q25": float(np.quantile(x, 0.25)),
        "q75": float(np.quantile(x, 0.75)),
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
    }


def baseline_block(df, event_time, event_status, pam_col=None):
    age_counts = {k: int((df["age_grp"] == k).sum()) for k in AGE_ORDER}
    known = df[df["nodal_cat"].notna()]
    nodal_counts = {
        "N0": int((known["nodal_cat"] == 0).sum()),
        "N1": int((known["nodal_cat"] == 1).sum()),
        "N2plus": int((known["nodal_cat"] == 2).sum()),
    }
    nod_pct = pct_map(nodal_counts, ["N0", "N1", "N2plus"])
    out = {
        "n_t5": int(len(df)),
        "age": cont_summary(df["age"]),
        "age_grp": pct_map(age_counts, AGE_ORDER),
        "nodal_N0": nod_pct["N0"],
        "nodal_N1": nod_pct["N1"],
        "nodal_N2plus": nod_pct["N2plus"],
        "nodal_missing": int(df["nodal_cat"].isna().sum()),
        "event1_n": int((event_status == 1).sum()),
        "event2_n": int((event_status == 2).sum()),
        "post5y_followup_yr": cont_summary(event_time),
    }
    if "size_mm" in df.columns and df["size_mm"].notna().any():
        out["size_mm"] = cont_summary(df["size_mm"])
        out["size_missing"] = int(df["size_mm"].isna().sum())
    if "grade" in df.columns and df["grade"].notna().any():
        g_kn = df[df["grade"].notna()]
        gc = {"1": int((g_kn["grade"] == 1).sum()), "2": int((g_kn["grade"] == 2).sum()), "3": int((g_kn["grade"] == 3).sum())}
        out["grade"] = pct_map(gc, ["1", "2", "3"])
        out["grade_missing"] = int(df["grade"].isna().sum())
    if "pr_pos" in df.columns and df["pr_pos"].notna().any():
        p_kn = df[df["pr_pos"].notna()]
        out["pr_pos"] = {"n": int((p_kn["pr_pos"] == 1).sum()), "denom": int(len(p_kn)), "pct": r_half_up_1(100.0 * float((p_kn["pr_pos"] == 1).mean()))}
    if "chemo" in df.columns and df["chemo"].notna().any():
        c_kn = df[df["chemo"].notna()]
        out["chemo"] = {"n": int((c_kn["chemo"] == 1).sum()), "denom": int(len(c_kn)), "pct": r_half_up_1(100.0 * float((c_kn["chemo"] == 1).mean()))}
    if "endo_confirmed" in df.columns:
        out["endo_confirmed"] = {"n": int((df["endo_confirmed"] == 1).sum()), "denom": int(len(df)), "pct": r_half_up_1(100.0 * float((df["endo_confirmed"] == 1).mean()))}
    if "cts5_cat" in df.columns and df["cts5_cat"].isin(["Low", "Intermediate", "High"]).any():
        c_kn = df[df["cts5_cat"].isin(["Low", "Intermediate", "High"])]
        cc = {k: int((c_kn["cts5_cat"] == k).sum()) for k in ["Low", "Intermediate", "High"]}
        out["cts5_cat"] = pct_map(cc, ["Low", "Intermediate", "High"])
        out["cts5_missing"] = int((~df["cts5_cat"].isin(["Low", "Intermediate", "High"])).sum())
    if pam_col and pam_col in df.columns:
        pam = df[pam_col].astype(str)
        counts = {
            "LumA": int((pam == "LumA").sum()),
            "LumB": int((pam == "LumB").sum()),
            "NonLum": int((~pam.isin(["LumA", "LumB"])).sum()),
        }
        mapped = pct_map(counts, ["LumA", "LumB", "NonLum"])
        out["pam50_LumA"] = mapped["LumA"]
        out["pam50_LumB"] = mapped["LumB"]
        out["pam50_NonLum"] = mapped["NonLum"]
    return out


def age_node_support(df, time_col, horizon=HORIZON):
    rows = []
    for age in AGE_ORDER:
        for node, node_name in [(0.0, "N0"), (1.0, "N1"), (2.0, "N2plus")]:
            sub = df[(df["age_grp"] == age) & (df["nodal_cat"] == node)]
            tm = sub[time_col].to_numpy(float)
            rows.append({
                "age_grp": age,
                "nodal": node_name,
                "n": int(len(sub)),
                "max_followup": float(np.nanmax(tm)) if len(sub) else None,
                "n_risk_at_5y": int(np.sum(tm >= horizon)) if len(sub) else 0,
                "supported_5y": bool(len(sub) and np.sum(tm >= horizon) >= SUPPORT_AT_RISK),
            })
    return rows


def prepare_model_frame(df, time, status):
    need = ["age", "nodal_cat", "size_mm", "grade", "pr_pos", "chemo", "cts5_score"]
    out = df.copy()
    out["_time"] = time
    out["_status"] = status
    m = np.ones(len(out), dtype=bool)
    for c in need:
        m &= out[c].notna().to_numpy()
    m &= out["_time"].notna().to_numpy() & (out["_time"] > 0)
    m &= out["_status"].notna().to_numpy()
    return out.loc[m].reset_index(drop=True)


def metric_bundle(time, status, pred, lp, horizon, thresholds=(0.03, 0.05, 0.08)):
    oe = observed_expected(time, status, pred, horizon)
    slope = calibration_slope(lp, time, status, horizon)
    return {
        "n": int(len(time)),
        "oe_ratio": oe["oe_ratio"],
        "observed_cif": oe["observed"],
        "mean_predicted": oe["expected"],
        "n_event": oe["n_event"],
        "n_competing": oe["n_competing"],
        "brier": ipcw_brier(time, status, pred, horizon),
        "c_index": uno_cindex(time, status, pred, horizon),
        "wolbers_c_index": wolbers_cindex(time, status, pred, horizon),
        "auc_known_status": uncensored_auc(time, status, pred, horizon),
        "calibration_slope": slope["slope"],
        "calibration_slope_se": slope["se"],
        "calibration_slope_lo": slope["lo"],
        "calibration_slope_hi": slope["hi"],
        "net_benefit": {str(t): ipcw_net_benefit(time, status, pred, horizon, t) for t in thresholds},
    }


def crossfit_recalibrated(time, status, lp1, lp2, horizon, n_splits=5, seed=SEED):
    """
    Properly paired cross-fitted cause-specific baseline recalibration:
    fits f1 on lp1[tr] and f2 on lp2[tr], then evaluates f1 on lp1[te] and f2 on lp2[te]
    before jointly integrating CIF1 and CIF2.
    """
    rng = np.random.default_rng(seed)
    n = len(time)
    fold = np.empty(n, dtype=int)
    for s in (0, 1, 2):
        idx = np.flatnonzero(status == s)
        rng.shuffle(idx)
        fold[idx] = np.arange(idx.size) % n_splits
    pred = np.full(n, np.nan)
    for k in range(n_splits):
        te = np.flatnonzero(fold == k)
        tr = np.flatnonzero(fold != k)
        if te.size == 0 or (status[tr] == 1).sum() < 8 or (status[tr] == 2).sum() < 8:
            continue
        f1 = fit_cox(lp1[tr].reshape(-1, 1), time[tr], (status[tr] == 1).astype(int), penalizer=0.0)
        f2 = fit_cox(lp2[tr].reshape(-1, 1), time[tr], (status[tr] == 2).astype(int), penalizer=0.0)
        l1_te = linear_predictor(lp1[te].reshape(-1, 1), f1)
        l2_te = linear_predictor(lp2[te].reshape(-1, 1), f2)
        cif1, _ = integrate_cif(l1_te, l2_te, f1, f2, horizon)
        pred[te] = cif1
    ok = np.isfinite(pred)
    if ok.sum() < 50:
        return {"n": int(ok.sum()), "oe_ratio": np.nan, "brier": np.nan}
    oe = observed_expected(time[ok], status[ok], pred[ok], horizon)
    return {
        "n": int(ok.sum()),
        "oe_ratio": oe["oe_ratio"],
        "observed_cif": oe["observed"],
        "mean_predicted": oe["expected"],
        "brier": ipcw_brier(time[ok], status[ok], pred[ok], horizon),
        "c_index": uno_cindex(time[ok], status[ok], pred[ok], horizon),
        "wolbers_c_index": wolbers_cindex(time[ok], status[ok], pred[ok], horizon),
    }


def oof_predictions(df, horizon=HORIZON, n_splits=5, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(df)
    fold = np.empty(n, dtype=int)
    for s in (0, 1, 2):
        idx = np.flatnonzero(df["_status"].to_numpy(int) == s)
        rng.shuffle(idx)
        fold[idx] = np.arange(idx.size) % n_splits
    pred1 = np.full(n, np.nan)
    pred2 = np.full(n, np.nan)
    lp1 = np.full(n, np.nan)
    # Also compute CTS5-CR hybrid OOF on identical folds
    pred1_cts = np.full(n, np.nan)
    pred2_cts = np.full(n, np.nan)
    lp1_cts = np.full(n, np.nan)
    for k in range(n_splits):
        tr = df.loc[fold != k]
        te_idx = np.flatnonzero(fold == k)
        if (tr["_status"] == 1).sum() < 8:
            continue
        knots = make_knots(tr["age"])
        Xtr = design_frame(tr, knots)
        t_tr = tr["_time"].to_numpy(float)
        s_tr = tr["_status"].to_numpy(int)
        f1, f2 = fit_pair(Xtr, t_tr, s_tr)
        Xte = design_frame(df.iloc[te_idx], knots)
        a, _, c1, c2 = predict_pair(Xte, f1, f2, horizon)
        pred1[te_idx] = c1
        pred2[te_idx] = c2
        lp1[te_idx] = a
        # CTS5-CR: cause-1 Cox on CTS5 score, cause-2 paired with f2
        f1_c = fit_cox(tr["cts5_score"].to_numpy(float).reshape(-1, 1), t_tr, (s_tr == 1).astype(int), penalizer=0.0)
        l1_c = linear_predictor(df.iloc[te_idx]["cts5_score"].to_numpy(float).reshape(-1, 1), f1_c)
        l2_c = linear_predictor(Xte, f2)
        c1_c, c2_c = integrate_cif(l1_c, l2_c, f1_c, f2, horizon)
        pred1_cts[te_idx] = c1_c
        pred2_cts[te_idx] = c2_c
        lp1_cts[te_idx] = l1_c
    return pred1, pred2, lp1, pred1_cts, pred2_cts, lp1_cts


def percentile_ci(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    return {
        "n": int(v.size),
        "mean": float(np.mean(v)),
        "lo": float(np.quantile(v, 0.025)),
        "hi": float(np.quantile(v, 0.975)),
    }


def point_hr_se(hr, lo, hi):
    se = (np.log(hi) - np.log(lo)) / (2 * 1.96)
    return np.log(hr), se


def benefit_harm(fit1, fit2, X1, X2, horizon, n_draw=1000, seed=SEED):
    """
    Trial-informed probabilistic sensitivity analysis transporting published
    NSABP B-42, MA.17R, and ATLAS parameters onto paired cause-specific hazards.
    """
    rng = np.random.default_rng(seed)
    lp1 = linear_predictor(X1, fit1)
    lp2 = linear_predictor(X2, fit2)
    log_hr, se_hr = point_hr_se(B42_HR, B42_HR_LO, B42_HR_HI)
    hrs = np.exp(log_hr + rng.normal(0, se_hr, size=n_draw))
    se_let = (B42_FX_LET_HI - B42_FX_LET_LO) / (2 * 1.96)
    se_pbo = (B42_FX_PBO_HI - B42_FX_PBO_LO) / (2 * 1.96)
    fx_let = rng.normal(B42_FX_LET, se_let, size=n_draw)
    fx_pbo = rng.normal(B42_FX_PBO, se_pbo, size=n_draw)
    ard_b42 = (fx_let - fx_pbo) / 100.0
    # Beta-binomial draws for MA.17R clinical fractures (133/959 vs 88/954)
    p_let_ma17 = rng.beta(MA17_FX_LET_N + 0.5, MA17_FX_LET_D - MA17_FX_LET_N + 0.5, size=n_draw)
    p_pbo_ma17 = rng.beta(MA17_FX_PBO_N + 0.5, MA17_FX_PBO_D - MA17_FX_PBO_N + 0.5, size=n_draw)
    ard_ma17_draws = p_let_ma17 - p_pbo_ma17
    ma17_ard_point = (MA17_FX_LET_N / MA17_FX_LET_D) - (MA17_FX_PBO_N / MA17_FX_PBO_D)

    cif_base, cif2_base = integrate_cif(lp1, lp2, fit1, fit2, horizon, hr1=1.0)
    cif_b42_point, _ = integrate_cif(lp1, lp2, fit1, fit2, horizon, hr1=B42_HR)
    arr_b42_point = cif_base - cif_b42_point

    e1 = np.exp(lp1)
    e2 = np.exp(lp2)
    t1, h1 = fit1["jump_t"], fit1["jump_h"]
    t2, h2 = fit2["jump_t"], fit2["jump_h"]
    mask1 = t1 <= horizon + 1e-12
    mask2 = t2 <= horizon + 1e-12
    times = np.unique(np.concatenate([t1[mask1], t2[mask2]]))
    h1_map = {round(t, 8): h for t, h in zip(t1, h1)}
    h2_map = {round(t, 8): h for t, h in zip(t2, h2)}

    def sim_arr(hr_vec):
        surv = np.ones((n_draw, e1.size))
        cif_tx = np.zeros((n_draw, e1.size))
        for t in times:
            key = round(float(t), 8)
            a = h1_map.get(key, 0.0)
            b = h2_map.get(key, 0.0)
            dh1 = hr_vec[:, None] * a * e1[None, :]
            dh2 = b * e2[None, :]
            tot = dh1 + dh2
            one_m = -np.expm1(-tot)
            use = tot > 1e-15
            share = np.zeros_like(tot)
            share[use] = dh1[use] / tot[use]
            cif_tx += surv * one_m * share
            surv *= np.exp(-tot)
        return cif_base[None, :] - cif_tx

    arr = sim_arr(hrs)
    log_rr, se_rr = point_hr_se(ATLAS_RR, ATLAS_RR_LO, ATLAS_RR_HI)
    rrs = np.exp(log_rr + rng.normal(0, se_rr, size=n_draw))
    arr_atlas = sim_arr(rrs)

    return {
        "cif1": cif_base,
        "cif2": cif2_base,
        "arr_b42_point": arr_b42_point,
        "mean_arr_b42": arr.mean(axis=0),
        "p_arr_exceeds_b42_fracture": np.mean(arr > ard_b42[:, None], axis=0),
        "p_arr_exceeds_b42_point_06": np.mean(arr > 0.006, axis=0),
        "mean_arr_atlas": arr_atlas.mean(axis=0),
        "p_arr_exceeds_ma17_point": np.mean(arr > ma17_ard_point, axis=0),
        "p_arr_exceeds_ma17_prob": np.mean(arr > ard_ma17_draws[:, None], axis=0),
        "ma17_fracture_difference": float(ma17_ard_point),
        "b42_fracture_difference_point": (B42_FX_LET - B42_FX_PBO) / 100.0,
        "b42_fracture_neg_draw_pct": float(np.mean(ard_b42 <= 0) * 100.0),
    }


def self_tests():
    dt = 0.01
    grid = np.arange(dt, 5.0 + 1e-9, dt)
    h1, h2 = 0.02, 0.05
    f1 = {"jump_t": grid, "jump_h": np.full(grid.shape, h1 * dt)}
    f2 = {"jump_t": grid, "jump_h": np.full(grid.shape, h2 * dt)}
    c1, c2 = integrate_cif(np.array([0.0]), np.array([0.0]), f1, f2, 5.0)
    true1 = h1 / (h1 + h2) * (1 - np.exp(-(h1 + h2) * 5))
    true2 = h2 / (h1 + h2) * (1 - np.exp(-(h1 + h2) * 5))
    if abs(c1[0] - true1) > 5e-3 or abs(c2[0] - true2) > 5e-3 or c1[0] + c2[0] > 1 + 1e-8:
        raise RuntimeError(f"CIF integrator failed: {c1[0]:.4f} vs {true1:.4f}")
    rng = np.random.default_rng(7)
    n = 1200
    x = rng.normal(size=n)
    beta = 0.80
    u = rng.random(n)
    t = -np.log(u) / (0.15 * np.exp(beta * x))
    cens = rng.uniform(0.4, 4.0, size=n)
    event = (t <= cens).astype(int)
    obs = np.minimum(t, cens)
    fit = fit_cox(x.reshape(-1, 1), obs, event, penalizer=0.0)
    recovered = float(fit["beta"][0] / fit["sd"][0])
    if abs(recovered - beta) > 0.20:
        raise RuntimeError(f"Cox recovery failed: {recovered:.3f} vs {beta:.3f}")
    print(f"[self-test] integrator CIF1 {c1[0]:.4f} (truth {true1:.4f}); Cox beta {recovered:.3f}")


def horizon_counts(time, status, horizon):
    time = np.asarray(time, float)
    status = np.asarray(status, int)
    return {
        "n": int(len(time)),
        "events": int(((status == 1) & (time <= horizon)).sum()),
        "competing": int(((status == 2) & (time <= horizon)).sum()),
        "n_risk": int((time >= horizon).sum()),
    }


def export_tables_csv(results):
    """Synchronize all results/tables/*.csv directly from frozen master_results.json."""
    b = results["baseline_summary"]
    ca = results["cif_audits"]
    # Table 1
    t1_rows = []
    for lbl, bk, aud in [
        ("SCAN-B", "SCANB_T5", ca["scanb_rfi_5y"]["overall"]),
        ("METABRIC", "METABRIC_T5", ca["metabric_rfs_5y"]["overall"]),
        ("TCGA-BRCA (Disease-Free)", "TCGA_T5_CSM", ca["tcga_csm_5y_disease_free"]),
        ("GSE20685", "GSE20685_T5_AllM0", results["gse_landmark"]["cif"]),
    ]:
        blk = b[bk]
        t1_rows.append({
            "Cohort": lbl, "n_landmark": blk["n_t5"],
            "Age_median": round(blk["age"]["median"], 1),
            "Age_IQR": f"{blk['age']['q25']:.1f}-{blk['age']['q75']:.1f}",
            "N0_pct": blk["nodal_N0"]["pct"], "N1_pct": blk["nodal_N1"]["pct"], "N2plus_pct": blk["nodal_N2plus"]["pct"],
            "Post5y_FU_median_yr": round(blk["post5y_followup_yr"]["median"], 2),
            "Events_5y": aud["n_event"], "Competing_deaths_5y": aud["n_competing"],
        })
    pd.DataFrame(t1_rows).to_csv(TAB / "Table1_cohorts_baseline.csv", index=False)

    # Table 2
    t2_rows = []
    for ag in AGE_ORDER:
        s5 = ca["scanb_rfi_5y"]["by_age"][ag]
        sd5 = ca["scanb_drfi_5y"]["by_age"][ag]
        m5 = ca["metabric_rfs_5y"]["by_age"][ag]
        m10 = ca["metabric_rfs_10y"]["by_age"][ag]
        t2_rows.append({
            "Age_group": ag,
            "SCANB_n": s5["n"], "SCANB_RFI_5y_pct": round(s5["cif1"] * 100, 2), "SCANB_CompDeath_5y_pct": round(s5["cif2"] * 100, 2),
            "SCANB_DRFi_5y_pct": round(sd5["cif1"] * 100, 2), "SCANB_Inversion_Ratio": round(s5["inv_ratio"], 2),
            "METABRIC_n": m10["n"], "METABRIC_Rec_5y_pct": round(m5["cif1"] * 100, 2), "METABRIC_CompDeath_5y_pct": round(m5["cif2"] * 100, 2),
            "METABRIC_Rec_10y_pct": round(m10["cif1"] * 100, 2), "METABRIC_CompDeath_10y_pct": round(m10["cif2"] * 100, 2),
            "METABRIC_10y_KM_AbsBias_pp": round(m10["abs_bias"] * 100, 2), "METABRIC_10y_KM_RelBias_pct": round(m10["rel_bias_pct"], 2),
        })
    pd.DataFrame(t2_rows).to_csv(TAB / "Table2_cif_inversion_bias.csv", index=False)

    # Table 3
    dr = results["model_drfi"]
    tr = results["model_rfi_transport"]
    dec = results["decision"]
    t3_rows = [
        {"Metric": "SCAN-B OOF C-index (De novo paired CSH, DRFi)", "Value": round(dr["out_of_fold"]["c_index"], 3), "Detail": f"Wolbers C={dr['out_of_fold']['wolbers_c_index']:.3f}; Brier={dr['out_of_fold']['brier']:.4f}"},
        {"Metric": "SCAN-B OOF C-index (CTS5-CR paired model, DRFi)", "Value": round(dr["cts5_cr_oof"]["c_index"], 3), "Detail": f"Wolbers C={dr['cts5_cr_oof']['wolbers_c_index']:.3f}; Brier={dr['cts5_cr_oof']['brier']:.4f}"},
        {"Metric": "SCAN-B CTS5 C-index (3-category / continuous, DRFi)", "Value": round(dr["cts5_comparison"]["cts5_c_index"], 3), "Detail": f"Continuous C={dr['cts5_comparison']['cts5_continuous_c_index']:.3f}; Brier={dr['cts5_comparison']['cts5_brier']:.4f}"},
        {"Metric": "METABRIC Frozen External O/E (De novo CSH, 5y)", "Value": round(tr["external_metabric_frozen_5y"]["oe_ratio"], 2), "Detail": f"Boot 95% CI {tr['boot_external_oe']['lo']:.2f}-{tr['boot_external_oe']['hi']:.2f}"},
        {"Metric": "METABRIC Frozen External C-index (De novo CSH / CTS5-CR / CTS5)", "Value": round(tr["external_metabric_frozen_5y"]["c_index"], 3), "Detail": f"CTS5-CR={tr['external_cts5_cr_frozen_5y']['c_index']:.3f}; CTS5={tr['external_cts5_discrimination']['c_index_5y']:.3f}"},
        {"Metric": "METABRIC Locked Calibration Slope (5y / 10y)", "Value": round(tr["external_metabric_frozen_5y"]["calibration_slope"], 2), "Detail": f"10y={tr['external_metabric_slope_10y']['slope']:.2f}"},
        {"Metric": "Eligible Decision Cohort n", "Value": dec["n_eligible"], "Detail": f"Median B-42 ARR={dec['b42_median_arr_eligible']*100:.2f} pp"},
    ]
    pd.DataFrame(t3_rows).to_csv(TAB / "Table3_models_validation.csv", index=False)

    # Table S1: Cohort flow
    fl = results["cohort_flows"]
    pd.DataFrame([
        {"Source": "All Sources", "Step": "Total expression/clinical profiles screened", "n": results["meta"]["total_patients_screened_all_profiles"]},
        {"Source": "All Sources", "Step": "Repository-level unique patients screened (incl. 608 Nordic assay samples)", "n": results["meta"]["total_unique_patients_screened"]},
        {"Source": "All Sources", "Step": "After restricting SCAN-B to official clinical follow-up cohort (incl. 608 Nordic)", "n": results["meta"]["total_followup_eligible_plus_nordic"]},
        {"Source": "SCAN-B", "Step": "ER+/HER2- strict >5y landmark", "n": fl["SCANB"]["er_pos_her2_neg_t5_landmark"]},
        {"Source": "METABRIC", "Step": "ER+/HER2- M0 strict >5y landmark", "n": fl["METABRIC"]["er_pos_her2_neg_t5_landmark"]},
        {"Source": "TCGA-BRCA", "Step": "Luminal A/B M0 disease-free >5y landmark", "n": ca["tcga_csm_5y_disease_free"]["n"]},
        {"Source": "GSE20685", "Step": "M0 strict >5y landmark (3 exact year-5 excluded)", "n": results["gse_landmark"]["n"]},
    ]).to_csv(TAB / "TableS1_cohort_selection_flow.csv", index=False)

    # Table S2: Follow-up support & multivariable CSH regression
    pd.DataFrame(results["followup_support"]).to_csv(TAB / "TableS2_followup_support_grid.csv", index=False)
    pd.DataFrame(dr["multivariable_csh_table"]).to_csv(TAB / "TableS2_cscox_vs_finegray_regression.csv", index=False)

    # Table S3: CTS5 groups
    cts_rows = []
    for k in ["Low", "Intermediate", "High"]:
        g = dr["cts5_groups_drfi"][k]
        cts_rows.append({"CTS5": k, "n": g["n"], "n_event": g["n_event"], "n_competing": g["n_competing"],
                         "DRFi_5y_pct": round(g["cif1"] * 100, 2), "CompDeath_5y_pct": round(g["cif2"] * 100, 2),
                         "DRFi_CI95_lo": round(g["cif1_boot_lo"] * 100, 2), "DRFi_CI95_hi": round(g["cif1_boot_hi"] * 100, 2)})
    pd.DataFrame(cts_rows).to_csv(TAB / "TableS3_age_x_cts5_grid.csv", index=False)

    # Table S4: External frozen calibration quintiles
    pd.DataFrame(tr["external_calibration_quintiles_frozen"]).to_csv(TAB / "TableS4_dca_net_benefit.csv", index=False)

    # Table S5: Eligible age-stratified benefit-harm
    d_rows = []
    for ag in AGE_ORDER:
        g = dec["by_age_eligible"][ag]
        d_rows.append({"Age_group": ag, "n": g["n"], "Median_pred_DRFi_pct": round(g["median_predicted_distant_cif"] * 100, 2),
                       "Median_pred_CompDeath_pct": round(g["median_predicted_competing_cif"] * 100, 2),
                       "Median_B42_ARR_pp": round(g["median_arr"] * 100, 2),
                       "Obs_DRFi_pct": round(g["observed"]["cif1"] * 100, 2), "Obs_CompDeath_pct": round(g["observed"]["cif2"] * 100, 2)})
    pd.DataFrame(d_rows).to_csv(TAB / "TableS5_nri_safe_deescalation.csv", index=False)

    # Table S6: Nordic concordance
    nrd = results["nordic_concordance"]
    pd.DataFrame([{"Cohort": k, **v} for k, v in nrd.items()]).to_csv(TAB / "TableS6_nordic_concordance.csv", index=False)

    # Table S7: WHO 2023 life-table transport
    who = results["who_2023_lifetable_transport"]["countries"]
    w_rows = []
    for code in ["CHN", "USA", "GBR", "CAN", "SWE", "JPN"]:
        w = who[code]
        w_rows.append({"Code": code, "Country": w["country"],
                       "N0_Inversion_5to10y": w["inversion_age_5to10y"]["N0"],
                       "N1_Inversion_5to10y": w["inversion_age_5to10y"]["N1_1to3"],
                       "N2plus_Inversion_5to10y": w["inversion_age_5to10y"]["N2plus_4plus"],
                       "N0_Inversion_5to15y": w["inversion_age_5to15y"]["N0"]})
    pd.DataFrame(w_rows).to_csv(TAB / "TableS7_who_2023_lifetable_transport.csv", index=False)

    # Table S8: Mature 2010-2013 & sensitivity analyses
    mat = results["sensitivity_mature_2010_2013"]
    s8_rows = [
        {"Analysis": "SCAN-B mature 2010-2013 overall", "n": mat["n"], "Rec_CIF_pct": round(mat["overall_cif1"] * 100, 2), "CompDeath_CIF_pct": round(mat["overall_cif2"] * 100, 2)},
        {"Analysis": "SCAN-B mature 2010-2013 age >75", "n": mat["by_age"][">75"]["n"], "Rec_CIF_pct": round(mat["by_age"][">75"]["cif1"] * 100, 2), "CompDeath_CIF_pct": round(mat["by_age"][">75"]["cif2"] * 100, 2)},
        {"Analysis": "TCGA-BRCA disease-free 5y CSM", "n": ca["tcga_csm_5y_disease_free"]["n"], "Rec_CIF_pct": round(ca["tcga_csm_5y_disease_free"]["cif1"] * 100, 2), "CompDeath_CIF_pct": round(ca["tcga_csm_5y_disease_free"]["cif2"] * 100, 2)},
        {"Analysis": "GSE20685 strict >5y recurrence", "n": results["gse_landmark"]["n"], "Rec_CIF_pct": round(results["gse_landmark"]["cif"]["cif1"] * 100, 2), "CompDeath_CIF_pct": round(results["gse_landmark"]["cif"]["cif2"] * 100, 2)},
    ]
    pd.DataFrame(s8_rows).to_csv(TAB / "TableS8_sensitivity_analyses.csv", index=False)


def main():
    t0 = time.time()
    self_tests()
    pre_path = RES / "master_results_pre_upgrade.json"
    old_path = RES / "master_results.json"
    if not pre_path.exists():
        shutil.copyfile(old_path, pre_path)
    pre_base = json.loads(pre_path.read_text(encoding="utf-8"))

    sb = pd.read_csv(COH / "scanb_t5.csv")
    mb = pd.read_csv(COH / "metabric_t5.csv")
    tc0 = pd.read_csv(COH / "tcga_t0.csv")
    gs0 = pd.read_csv(COH / "gse20685_t0.csv")

    # Strict landmark rules (>5.0 years) directly from original diagnosis-anchored clocks.
    sb = sb[(sb["cr_rfi_time"] > 5.0) & (sb["os_yr"] > 5.0)].copy()
    sb["time_rfi"] = sb["cr_rfi_time"] - 5.0
    sb["status_rfi"] = sb["cr_rfi_status"].astype(int)
    sb["time_drfi"] = sb["cr_drfi_time"] - 5.0
    sb["status_drfi"] = sb["cr_drfi_status"].astype(int)
    sb = sb[(sb["time_drfi"] > 0) & sb["status_drfi"].notna()].copy()

    mb = mb[(mb["cr_rec_time"] > 5.0) & (mb["os_yr"] > 5.0)].copy()
    mb["time_rfs"] = mb["cr_rec_time"] - 5.0
    mb["status_rfs"] = mb["cr_rec_status"].astype(int)

    tc_gt5 = tc0[tc0["cr_csm_time"] > 5.0].copy()
    tc_gt5["time_csm"] = tc_gt5["cr_csm_time"] - 5.0
    tc_gt5["status_csm"] = tc_gt5["cr_csm_status"].astype(int)
    pre_prog = (tc_gt5["cr_pfs_status"] == 1) & (tc_gt5["cr_pfs_time"] <= 5.0)
    tc_all_n = int(len(tc_gt5))
    tc = tc_gt5[~pre_prog.fillna(False)].copy()

    gs_ge5 = gs0[gs0["cr_rec_time"] >= 5.0].copy()
    gs = gs0[gs0["cr_rec_time"] > 5.0].copy()
    gs["time_rec"] = gs["cr_rec_time"] - 5.0
    gs["status_rec"] = gs["cr_rec_status"].astype(int)
    gse_excl_exact5 = int(len(gs_ge5) - len(gs))

    # Horizon-specific administrative censoring counts for METABRIC.
    meta_h5 = horizon_counts(mb["time_rfs"], mb["status_rfs"], 5.0)
    meta_h10 = horizon_counts(mb["time_rfs"], mb["status_rfs"], 10.0)
    if (meta_h5["events"], meta_h5["competing"], meta_h10["events"], meta_h10["competing"]) != (149, 102, 225, 196):
        raise RuntimeError(f"METABRIC horizon counts changed unexpectedly: {meta_h5} {meta_h10}")
    print(f"[counts] METABRIC 5y {meta_h5['events']}/{meta_h5['competing']}; 10y {meta_h10['events']}/{meta_h10['competing']}")

    def by_age(df, time_col, status_col, horizon):
        out = {"overall": aj_at(df[time_col], df[status_col], horizon), "by_age": {}}
        for age in AGE_ORDER:
            sub = df[df["age_grp"] == age]
            out["by_age"][age] = aj_at(sub[time_col], sub[status_col], horizon)
        return out

    cif_audits = {
        "scanb_rfi_5y": by_age(sb, "time_rfi", "status_rfi", 5),
        "scanb_drfi_5y": by_age(sb, "time_drfi", "status_drfi", 5),
        "metabric_rfs_5y": by_age(mb, "time_rfs", "status_rfs", 5),
        "metabric_rfs_10y": by_age(mb, "time_rfs", "status_rfs", 10),
        "tcga_csm_5y_including_prelandmark_progression": aj_at(tc_gt5["time_csm"], tc_gt5["status_csm"], 5),
        "tcga_csm_5y_disease_free": aj_at(tc["time_csm"], tc["status_csm"], 5),
        "gse_rec_5y": aj_at(gs["time_rec"], gs["status_rec"], 5),
    }

    # Mature 2010-2013 SCAN-B enrollment sensitivity (computed deterministically here).
    m13 = sb[sb["mature_2010_2013"] == 1].copy()
    m13_all = aj_at(m13["time_rfi"], m13["status_rfi"], 5.0)
    m13_by_age = {}
    for age in AGE_ORDER:
        sub = m13[m13["age_grp"] == age]
        est = aj_at(sub["time_rfi"], sub["status_rfi"], 5.0)
        m13_by_age[age] = {
            "n": est["n"], "cif1": float(est["cif1"]), "cif2": float(est["cif2"]),
            "n_event": est["n_event"], "n_competing": est["n_competing"], "n_risk": est["n_risk"],
            "inv_ratio": float(est["inv_ratio"]),
        }
    sensitivity_mature_2010_2013 = {
        "n": int(len(m13)),
        "median_postlandmark_years": float(m13["time_rfi"].median()),
        "n_risk_at_5y": m13_all["n_risk"],
        "overall_cif1": m13_all["cif1"],
        "overall_cif2": m13_all["cif2"],
        "events": m13_all["n_event"],
        "competing": m13_all["n_competing"],
        "by_age": m13_by_age,
    }

    support_rows = age_node_support(sb, "time_drfi", 5.0)
    support_key = {(r["age_grp"], r["nodal"]): r["supported_5y"] for r in support_rows}

    # Export Aalen-Johansen curves (halting strictly when follow-up support ends).
    curve_frames = []
    for age in AGE_ORDER:
        sub = sb[sb["age_grp"] == age]
        for row in aj_curve(sub["time_rfi"], sub["status_rfi"], np.round(np.arange(0, 5.01, 0.25), 2)):
            row.update({"cohort": "SCANB", "endpoint": "RFI", "group": age})
            curve_frames.append(row)
        for row in aj_curve(sub["time_drfi"], sub["status_drfi"], np.round(np.arange(0, 5.01, 0.25), 2)):
            row.update({"cohort": "SCANB", "endpoint": "DRFI", "group": age})
            curve_frames.append(row)
        subm = mb[mb["age_grp"] == age]
        for row in aj_curve(subm["time_rfs"], subm["status_rfs"], np.round(np.arange(0, 10.01, 0.5), 2)):
            row.update({"cohort": "METABRIC", "endpoint": "RFS", "group": age})
            curve_frames.append(row)
    pd.DataFrame(curve_frames).to_csv(CURVE / "upgrade_age_cif_curves.csv", index=False)

    dev_dr = prepare_model_frame(sb, sb["time_drfi"], sb["status_drfi"])
    dev_rfi = prepare_model_frame(sb, sb["time_rfi"], sb["status_rfi"])
    ext = prepare_model_frame(mb, mb["time_rfs"], mb["status_rfs"])

    def fit_final(frame):
        knots = make_knots(frame["age"])
        X = design_frame(frame, knots)
        f1, f2 = fit_pair(X, frame["_time"].to_numpy(float), frame["_status"].to_numpy(int))
        lp1, lp2, c1, c2 = predict_pair(X, f1, f2, HORIZON)
        if np.nanmax(c1 + c2) > 1 + 1e-6:
            raise RuntimeError("Joint CIF exceeded 1")
        return knots, X, f1, f2, lp1, lp2, c1, c2

    knots_dr, X_dr, f1_dr, f2_dr, lp1_dr, lp2_dr, cif1_dr, cif2_dr = fit_final(dev_dr)
    knots_rfi, X_rfi, f1_rfi, f2_rfi, lp1_rfi, lp2_rfi, cif1_rfi, cif2_rfi = fit_final(dev_rfi)

    # CTS5-anchored paired competing-risk models (CTS5 cause 1 + age-spline CSH cause 2)
    f1_dr_cts = fit_cox(dev_dr["cts5_score"].to_numpy(float).reshape(-1, 1), dev_dr["_time"].to_numpy(float), (dev_dr["_status"] == 1).astype(int), penalizer=0.0)
    f1_rfi_cts = fit_cox(dev_rfi["cts5_score"].to_numpy(float).reshape(-1, 1), dev_rfi["_time"].to_numpy(float), (dev_rfi["_status"] == 1).astype(int), penalizer=0.0)
    lp1_dr_cts = linear_predictor(dev_dr["cts5_score"].to_numpy(float).reshape(-1, 1), f1_dr_cts)
    cif1_dr_cts, cif2_dr_cts = integrate_cif(lp1_dr_cts, lp2_dr, f1_dr_cts, f2_dr, HORIZON)
    if np.nanmax(cif1_dr_cts + cif2_dr_cts) > 1 + 1e-6:
        raise RuntimeError("CTS5-CR joint CIF exceeded 1")

    apparent_dr = metric_bundle(dev_dr["_time"], dev_dr["_status"], cif1_dr, lp1_dr, HORIZON)
    apparent_rfi = metric_bundle(dev_rfi["_time"], dev_rfi["_status"], cif1_rfi, lp1_rfi, HORIZON)

    # 5-fold out-of-fold predictions for both de novo paired CSH and CTS5-CR
    oof1_dr, oof2_dr, oof_lp_dr, oof1_cts_cr, oof2_cts_cr, oof_lp_cts_cr = oof_predictions(dev_dr)
    oof_ok = np.isfinite(oof1_dr)
    oof_metrics = metric_bundle(
        dev_dr.loc[oof_ok, "_time"], dev_dr.loc[oof_ok, "_status"], oof1_dr[oof_ok], oof_lp_dr[oof_ok], HORIZON
    )
    oof_cts_cr_metrics = metric_bundle(
        dev_dr.loc[oof_ok, "_time"], dev_dr.loc[oof_ok, "_status"], oof1_cts_cr[oof_ok], oof_lp_cts_cr[oof_ok], HORIZON
    )

    # CTS5 benchmark on identical complete-case patients and DRFi endpoint
    cat = dev_dr["cts5_cat"].astype(str).to_numpy()
    cts_ok = np.isin(cat, ["Low", "Intermediate", "High"]) & oof_ok
    rng_cts = np.random.default_rng(SEED + 3)
    n_dr = len(dev_dr)
    fold_cts = np.empty(n_dr, dtype=int)
    status_dr = dev_dr["_status"].to_numpy(int)
    time_dr = dev_dr["_time"].to_numpy(float)
    for s in (0, 1, 2):
        idx = np.flatnonzero(status_dr == s)
        rng_cts.shuffle(idx)
        fold_cts[idx] = np.arange(idx.size) % 5
    cts_pred = np.full(n_dr, np.nan)
    for k in range(5):
        tr = np.flatnonzero((fold_cts != k) & np.isin(cat, ["Low", "Intermediate", "High"]))
        te = np.flatnonzero((fold_cts == k) & np.isin(cat, ["Low", "Intermediate", "High"]))
        cts_pred[te] = cts5_category_risk(time_dr, status_dr, cat, HORIZON, tr, te)
    both = np.isfinite(cts_pred) & np.isfinite(oof1_dr)
    cts_score_dr = dev_dr["cts5_score"].to_numpy(float)
    cts_vs_model = {
        "n": int(both.sum()),
        "model_c_index": uno_cindex(time_dr[both], status_dr[both], oof1_dr[both], HORIZON),
        "model_wolbers_c_index": wolbers_cindex(time_dr[both], status_dr[both], oof1_dr[both], HORIZON),
        "cts5_cr_c_index": uno_cindex(time_dr[both], status_dr[both], oof1_cts_cr[both], HORIZON),
        "cts5_cr_wolbers_c_index": wolbers_cindex(time_dr[both], status_dr[both], oof1_cts_cr[both], HORIZON),
        "cts5_c_index": uno_cindex(time_dr[both], status_dr[both], cts_pred[both], HORIZON),
        "cts5_wolbers_c_index": wolbers_cindex(time_dr[both], status_dr[both], cts_pred[both], HORIZON),
        "cts5_continuous_c_index": uno_cindex(time_dr[both], status_dr[both], cts_score_dr[both], HORIZON),
        "cts5_continuous_wolbers_c_index": wolbers_cindex(time_dr[both], status_dr[both], cts_score_dr[both], HORIZON),
        "model_brier": ipcw_brier(time_dr[both], status_dr[both], oof1_dr[both], HORIZON),
        "cts5_cr_brier": ipcw_brier(time_dr[both], status_dr[both], oof1_cts_cr[both], HORIZON),
        "cts5_brier": ipcw_brier(time_dr[both], status_dr[both], cts_pred[both], HORIZON),
        "model_nb_5pct": ipcw_net_benefit(time_dr[both], status_dr[both], oof1_dr[both], HORIZON, 0.05),
        "cts5_cr_nb_5pct": ipcw_net_benefit(time_dr[both], status_dr[both], oof1_cts_cr[both], HORIZON, 0.05),
        "cts5_nb_5pct": ipcw_net_benefit(time_dr[both], status_dr[both], cts_pred[both], HORIZON, 0.05),
        "cts5_auc_on_drfi": uncensored_auc(time_dr[cts_ok], status_dr[cts_ok], cts_score_dr[cts_ok], HORIZON),
        "cts5_auc_on_rfi_same_patients": uncensored_auc(
            dev_dr["time_rfi"].to_numpy(float)[cts_ok],
            dev_dr["status_rfi"].to_numpy(int)[cts_ok],
            cts_score_dr[cts_ok],
            HORIZON,
        ),
    }

    cts_groups = {}
    for level in ["Low", "Intermediate", "High"]:
        m_lvl = cat == level
        cts_groups[level] = aj_at(time_dr[m_lvl], status_dr[m_lvl], HORIZON)
        rng_g = np.random.default_rng(SEED + 11 + len(level))
        draws = []
        idx = np.flatnonzero(m_lvl)
        for _ in range(400):
            take = rng_g.choice(idx, size=idx.size, replace=True)
            est = aj_at(time_dr[take], status_dr[take], HORIZON)
            if est["supported"]:
                draws.append(est["cif1"])
        ci = percentile_ci(draws)
        cts_groups[level]["cif1_boot_lo"] = ci["lo"]
        cts_groups[level]["cif1_boot_hi"] = ci["hi"]

    # External frozen transport to METABRIC (RFI -> RFS)
    X_ext = design_frame(ext, knots_rfi)
    lp1_e, lp2_e, cif1_e, cif2_e = predict_pair(X_ext, f1_rfi, f2_rfi, HORIZON)
    if np.nanmax(cif1_e + cif2_e) > 1 + 1e-6:
        raise RuntimeError("External joint CIF exceeded 1")
    ext_time = ext["_time"].to_numpy(float)
    ext_status = ext["_status"].to_numpy(int)
    frozen_5 = metric_bundle(ext_time, ext_status, cif1_e, lp1_e, 5.0)
    slope_10 = calibration_slope(lp1_e, ext_time, ext_status, 10.0)
    cross_5 = crossfit_recalibrated(ext_time, ext_status, lp1_e, lp2_e, 5.0)
    calib_q = quantile_table(ext_time, ext_status, cif1_e, 5.0)

    # CTS5-CR frozen transport to METABRIC
    lp1_e_cts = linear_predictor(ext["cts5_score"].to_numpy(float).reshape(-1, 1), f1_rfi_cts)
    cif1_e_cts, cif2_e_cts = integrate_cif(lp1_e_cts, lp2_e, f1_rfi_cts, f2_rfi, HORIZON)
    frozen_5_cts_cr = metric_bundle(ext_time, ext_status, cif1_e_cts, lp1_e_cts, 5.0)
    cross_5_cts_cr = crossfit_recalibrated(ext_time, ext_status, lp1_e_cts, lp2_e, 5.0)

    ext_cts = ext["cts5_score"].to_numpy(float)
    ext_cat = ext["cts5_cat"].astype(str).to_numpy()
    ext_cts_ok = np.isfinite(ext_cts) & np.isin(ext_cat, ["Low", "Intermediate", "High"])
    external_cts = {
        "n": int(ext_cts_ok.sum()),
        "c_index_5y": uno_cindex(ext_time[ext_cts_ok], ext_status[ext_cts_ok], ext_cts[ext_cts_ok], 5.0),
        "wolbers_c_index_5y": wolbers_cindex(ext_time[ext_cts_ok], ext_status[ext_cts_ok], ext_cts[ext_cts_ok], 5.0),
        "c_index_10y": uno_cindex(ext_time[ext_cts_ok], ext_status[ext_cts_ok], ext_cts[ext_cts_ok], 10.0),
        "auc_5y": uncensored_auc(ext_time[ext_cts_ok], ext_status[ext_cts_ok], ext_cts[ext_cts_ok], 5.0),
    }

    # Trial-informed benefit-harm decision analysis on DRFi (primary CSH + CTS5-CR sensitivity)
    bh = benefit_harm(f1_dr, f2_dr, X_dr, X_dr, HORIZON, n_draw=1000, seed=SEED)
    bh_cts_cr = benefit_harm(f1_dr_cts, f2_dr, dev_dr["cts5_score"].to_numpy(float).reshape(-1, 1), X_dr, HORIZON, n_draw=1000, seed=SEED)

    dev_dr = dev_dr.copy()
    dev_dr["pred_cif1"] = bh["cif1"]
    dev_dr["pred_cif2"] = bh["cif2"]
    dev_dr["arr_point"] = bh["arr_b42_point"]
    dev_dr["mean_arr"] = bh["mean_arr_b42"]
    dev_dr["p_exceed"] = bh["p_arr_exceeds_b42_fracture"]
    dev_dr["p_exceed_06_fixed"] = bh["p_arr_exceeds_b42_point_06"]
    dev_dr["p_exceed_ma17"] = bh["p_arr_exceeds_ma17_point"]
    dev_dr["p_exceed_ma17_prob"] = bh["p_arr_exceeds_ma17_prob"]
    dev_dr["mean_arr_atlas"] = bh["mean_arr_atlas"]
    dev_dr["cts_cr_mean_arr"] = bh_cts_cr["mean_arr_b42"]
    dev_dr["cts_cr_p_exceed"] = bh_cts_cr["p_arr_exceeds_b42_fracture"]
    dev_dr["cts_cr_p_exceed_ma17"] = bh_cts_cr["p_arr_exceeds_ma17_point"]
    dev_dr["supported"] = [
        bool(support_key.get((a, {0.0: "N0", 1.0: "N1", 2.0: "N2plus"}.get(n, ""))))
        for a, n in zip(dev_dr["age_grp"], dev_dr["nodal_cat"])
    ]
    eligible = (dev_dr["endo_confirmed"] == 1) & dev_dr["supported"]
    ineligible_no_endo = (dev_dr["endo_confirmed"] != 1) & dev_dr["supported"]
    low = eligible & (dev_dr["p_exceed"] < 0.10)
    high = eligible & (dev_dr["p_exceed"] > 0.90)
    mid = eligible & ~low & ~high

    def group_obs(mask):
        est = aj_at(dev_dr.loc[mask, "_time"], dev_dr.loc[mask, "_status"], HORIZON)
        est["n_group"] = int(mask.sum())
        est["median_predicted_cif"] = float(dev_dr.loc[mask, "pred_cif1"].median()) if mask.any() else None
        est["median_arr"] = float(dev_dr.loc[mask, "mean_arr"].median()) if mask.any() else None
        return est

    arr_elig = dev_dr.loc[eligible, "mean_arr"].to_numpy(float)
    decision = {
        "rules": {
            "efficacy": "NSABP B-42 distant-recurrence hazard ratio 0.72 (95% CI 0.53 to 0.97), applied exclusively to the distant-recurrence cause-specific hazard",
            "harm_primary": "NSABP B-42 7-year osteoporotic fracture cumulative incidence 5.4% (4.3% to 6.6%) versus 4.8% (3.8% to 6.0%)",
            "harm_sensitivity": "MA.17R clinical fractures 133/959 (13.9%) versus 88/954 (9.2%)",
            "tamoxifen_sensitivity": "ATLAS years 5-9 recurrence rate ratio 0.90 (95% CI 0.79 to 1.02)",
            "eligible": "Recorded endocrine therapy and an age-by-node cell with at least 10 women still followed at 5 years",
            "low_benefit": "Posterior probability below 10% that absolute distant-recurrence reduction exceeds sampled trial fracture excess",
        },
        "n_model": int(len(dev_dr)),
        "n_eligible": int(eligible.sum()),
        "n_supported_without_recorded_endocrine": int(ineligible_no_endo.sum()),
        "n_unsupported_cells": int((~dev_dr["supported"]).sum()),
        "n_low_benefit": int(low.sum()),
        "n_uncertain": int(mid.sum()),
        "n_reduction_likely_above_fracture": int(high.sum()),
        "b42_fracture_neg_draw_pct": bh["b42_fracture_neg_draw_pct"],
        "low_benefit_observed": group_obs(low),
        "uncertain_observed": group_obs(mid),
        "high_benefit_observed": group_obs(high),
        "eligible_observed": group_obs(eligible),
        "ma17_harm_n_low_benefit": int((eligible & (dev_dr["p_exceed_ma17"] < 0.10)).sum()),
        "ma17_harm_prob_n_low_benefit": int((eligible & (dev_dr["p_exceed_ma17_prob"] < 0.10)).sum()),
        "ma17_mean_arr_below_harm_n": int((eligible & (dev_dr["mean_arr"] < bh["ma17_fracture_difference"])).sum()),
        "ma17_mean_arr_below_harm_pct": float(np.mean(arr_elig < bh["ma17_fracture_difference"]) * 100.0),
        "atlas_median_arr_eligible": float(dev_dr.loc[eligible, "mean_arr_atlas"].median()),
        "b42_median_arr_eligible": float(np.median(arr_elig)),
        "b42_iqr_arr_eligible": [float(np.quantile(arr_elig, 0.25)), float(np.quantile(arr_elig, 0.75))],
        "b42_arr_below_1pp_n": int(np.sum(arr_elig < 0.01)),
        "b42_arr_below_1pp_pct": float(np.mean(arr_elig < 0.01) * 100.0),
        "b42_arr_below_2pp_n": int(np.sum(arr_elig < 0.02)),
        "b42_arr_below_2pp_pct": float(np.mean(arr_elig < 0.02) * 100.0),
        "cts5_cr_b42_median_arr_eligible": float(dev_dr.loc[eligible, "cts_cr_mean_arr"].median()),
        "cts5_cr_ma17_n_low_benefit": int((eligible & (dev_dr["cts_cr_p_exceed_ma17"] < 0.10)).sum()),
        "cts5_cr_b42_n_above_90": int((eligible & (dev_dr["cts_cr_p_exceed"] > 0.90)).sum()),
        "b42_fracture_difference_point": bh["b42_fracture_difference_point"],
        "ma17_fracture_difference": bh["ma17_fracture_difference"],
        "by_age_eligible": {},
    }
    for age in AGE_ORDER:
        m_a = eligible & (dev_dr["age_grp"] == age)
        decision["by_age_eligible"][age] = {
            "n": int(m_a.sum()),
            "n_low_benefit": int((m_a & (dev_dr["p_exceed"] < 0.10)).sum()),
            "n_low_benefit_ma17": int((m_a & (dev_dr["p_exceed_ma17"] < 0.10)).sum()),
            "median_predicted_distant_cif": float(dev_dr.loc[m_a, "pred_cif1"].median()) if m_a.any() else None,
            "median_predicted_competing_cif": float(dev_dr.loc[m_a, "pred_cif2"].median()) if m_a.any() else None,
            "median_arr": float(dev_dr.loc[m_a, "mean_arr"].median()) if m_a.any() else None,
            "iqr_arr": [float(dev_dr.loc[m_a, "mean_arr"].quantile(0.25)), float(dev_dr.loc[m_a, "mean_arr"].quantile(0.75))] if m_a.any() else None,
            "median_arr_atlas": float(dev_dr.loc[m_a, "mean_arr_atlas"].median()) if m_a.any() else None,
            "median_arr_cts5_cr": float(dev_dr.loc[m_a, "cts_cr_mean_arr"].median()) if m_a.any() else None,
            "observed": aj_at(dev_dr.loc[m_a, "_time"], dev_dr.loc[m_a, "_status"], HORIZON) if m_a.any() else None,
        }

    dev_dr[["patient_id", "age", "age_grp", "nodal_cat", "endo_confirmed", "cts5_cat", "supported",
            "pred_cif1", "pred_cif2", "mean_arr", "p_exceed", "p_exceed_ma17", "cts_cr_mean_arr"]].to_csv(
        PRED / "scanb_drfi_csh_predictions.csv", index=False
    )
    ext_out = ext[["patient_id", "age", "age_grp", "nodal_cat", "cts5_cat"]].copy()
    ext_out["pred_cif_rfi_frozen"] = cif1_e
    ext_out["pred_cif_competing_frozen"] = cif2_e
    ext_out["pred_cif_rfi_cts5_cr_frozen"] = cif1_e_cts
    ext_out["lp_rfi"] = lp1_e
    ext_out.to_csv(PRED / "metabric_frozen_rfi_predictions.csv", index=False)

    # Reference covariate profile for age-spline hazard contrast
    ref_base = dev_dr.iloc[[0]].copy()
    ref_base["nodal_cat"] = 0.0
    ref_base["size_mm"] = float(dev_dr["size_mm"].median())
    ref_base["grade"] = 2.0
    ref_base["pr_pos"] = 1.0
    ref_base["chemo"] = 0.0
    age_grid = np.arange(40.0, 86.0, 2.5)

    def age_curve_hrs(f_obj, knots_obj):
        grid_df = pd.concat([ref_base] * len(age_grid), ignore_index=True)
        grid_df["age"] = age_grid
        ref60 = ref_base.copy()
        ref60["age"] = 60.0
        lp_g = linear_predictor(design_frame(grid_df, knots_obj), f_obj)
        lp_60 = linear_predictor(design_frame(ref60, knots_obj), f_obj)[0]
        return np.exp(lp_g - lp_60)

    def hr_between(age_a, age_b, f_obj, knots_obj):
        a = ref_base.copy(); b = ref_base.copy()
        a["age"] = age_a; b["age"] = age_b
        return float(np.exp(linear_predictor(design_frame(a, knots_obj), f_obj)[0] - linear_predictor(design_frame(b, knots_obj), f_obj)[0]))

    age_hr_75 = hr_between(75, 60, f1_dr, knots_dr)
    age_hr_50 = hr_between(50, 60, f1_dr, knots_dr)
    age_hr_75_death = hr_between(75, 60, f2_dr, knots_dr)
    age_hr_50_death = hr_between(50, 60, f2_dr, knots_dr)
    pt_curve_dr = age_curve_hrs(f1_dr, knots_dr)
    pt_curve_dth = age_curve_hrs(f2_dr, knots_dr)

    # Full-pipeline bootstrap (200 refits)
    print(f"[bootstrap] {N_BOOT} refits")
    rng_b = np.random.default_rng(SEED + 21)
    boot_delta_brier = []
    boot_delta_nb = []
    boot_delta_c_int = []
    boot_delta_c_cts5cr_int = []
    boot_ext_oe = []
    boot_ext_brier = []
    boot_ext_slope5 = []
    boot_ext_slope10 = []
    boot_ext_delta_c = []
    boot_ext_delta_c_cts5cr = []
    boot_age_hr = []
    boot_age_hr_death = []
    boot_curve_dr = []
    boot_curve_dth = []
    boot_cov_hr1 = {nm: [] for nm in COV_NAMES[2:]}
    boot_cov_hr2 = {nm: [] for nm in COV_NAMES[2:]}

    n_ext = len(ext)
    for b_idx in range(N_BOOT):
        take = rng_b.choice(n_dr, size=n_dr, replace=True)
        oob_mask = np.ones(n_dr, dtype=bool)
        oob_mask[np.unique(take)] = False
        oob = np.flatnonzero(oob_mask)
        sample = dev_dr.iloc[take]
        if (sample["_status"] == 1).sum() < 12 or oob.size < 40:
            continue
        try:
            knots_b = make_knots(sample["age"])
            Xb = design_frame(sample, knots_b)
            t_s = sample["_time"].to_numpy(float)
            s_s = sample["_status"].to_numpy(int)
            fb1, fb2 = fit_pair(Xb, t_s, s_s)
            Xo = design_frame(dev_dr.iloc[oob], knots_b)
            _, _, po, _ = predict_pair(Xo, fb1, fb2, HORIZON)
            # CTS5-CR on bootstrap
            fb1_c = fit_cox(sample["cts5_score"].to_numpy(float).reshape(-1, 1), t_s, (s_s == 1).astype(int), penalizer=0.0)
            l1o_c = linear_predictor(dev_dr.iloc[oob]["cts5_score"].to_numpy(float).reshape(-1, 1), fb1_c)
            l2o_c = linear_predictor(Xo, fb2)
            po_cts_cr, _ = integrate_cif(l1o_c, l2o_c, fb1_c, fb2, HORIZON)
        except Exception:
            continue

        cat_s = sample["cts5_cat"].astype(str).to_numpy()
        cat_o = dev_dr["cts5_cat"].astype(str).to_numpy()[oob]
        cts_hat = np.full(oob.size, np.nan)
        for level in ["Low", "Intermediate", "High"]:
            tr_l = np.flatnonzero(cat_s == level)
            if tr_l.size < 15:
                continue
            est = aj_at(t_s[tr_l], s_s[tr_l], HORIZON)
            if est["supported"]:
                cts_hat[cat_o == level] = est["cif1"]
        use = np.isfinite(cts_hat) & np.isfinite(po)
        if use.sum() >= 30:
            tb = dev_dr["_time"].to_numpy(float)[oob][use]
            sb_ = dev_dr["_status"].to_numpy(int)[oob][use]
            cts_sc_o = dev_dr["cts5_score"].to_numpy(float)[oob][use]
            boot_delta_brier.append(ipcw_brier(tb, sb_, po[use], HORIZON) - ipcw_brier(tb, sb_, cts_hat[use], HORIZON))
            boot_delta_nb.append(ipcw_net_benefit(tb, sb_, po[use], HORIZON, 0.05) - ipcw_net_benefit(tb, sb_, cts_hat[use], HORIZON, 0.05))
            c_m_o = uno_cindex(tb, sb_, po[use], HORIZON)
            c_ccr_o = uno_cindex(tb, sb_, po_cts_cr[use], HORIZON)
            c_cts_o = uno_cindex(tb, sb_, cts_sc_o, HORIZON)
            if np.isfinite(c_m_o) and np.isfinite(c_cts_o):
                boot_delta_c_int.append(c_m_o - c_cts_o)
            if np.isfinite(c_ccr_o) and np.isfinite(c_cts_o):
                boot_delta_c_cts5cr_int.append(c_ccr_o - c_cts_o)

        boot_age_hr.append(hr_between(75, 60, fb1, knots_b))
        boot_age_hr_death.append(hr_between(75, 60, fb2, knots_b))
        boot_curve_dr.append(age_curve_hrs(fb1, knots_b))
        boot_curve_dth.append(age_curve_hrs(fb2, knots_b))
        for c_i, nm in enumerate(COV_NAMES[2:], start=2):
            boot_cov_hr1[nm].append(float(np.exp(fb1["beta"][c_i] / fb1["sd"][c_i])))
            boot_cov_hr2[nm].append(float(np.exp(fb2["beta"][c_i] / fb2["sd"][c_i])))

        take_r = rng_b.choice(len(dev_rfi), size=len(dev_rfi), replace=True)
        sample_r = dev_rfi.iloc[take_r]
        take_e = rng_b.choice(n_ext, size=n_ext, replace=True)
        try:
            knots_e = make_knots(sample_r["age"])
            fe1, fe2 = fit_pair(
                design_frame(sample_r, knots_e),
                sample_r["_time"].to_numpy(float),
                sample_r["_status"].to_numpy(int),
            )
            fe1_c = fit_cox(sample_r["cts5_score"].to_numpy(float).reshape(-1, 1), sample_r["_time"].to_numpy(float), (sample_r["_status"] == 1).astype(int), penalizer=0.0)
            ext_b = ext.iloc[take_e]
            Xe_b = design_frame(ext_b, knots_e)
            lpe, lpe2, cife, _ = predict_pair(Xe_b, fe1, fe2, HORIZON)
            lpe_c = linear_predictor(ext_b["cts5_score"].to_numpy(float).reshape(-1, 1), fe1_c)
            cife_c, _ = integrate_cif(lpe_c, lpe2, fe1_c, fe2, HORIZON)
            oe_b = observed_expected(ext_b["_time"], ext_b["_status"], cife, 5.0)
            boot_ext_oe.append(oe_b["oe_ratio"])
            boot_ext_brier.append(ipcw_brier(ext_b["_time"], ext_b["_status"], cife, 5.0))
            sl5 = calibration_slope(lpe, ext_b["_time"].to_numpy(float), ext_b["_status"].to_numpy(int), 5.0)
            sl10 = calibration_slope(lpe, ext_b["_time"].to_numpy(float), ext_b["_status"].to_numpy(int), 10.0)
            boot_ext_slope5.append(sl5["slope"])
            boot_ext_slope10.append(sl10["slope"])
            cts_b = ext_b["cts5_score"].to_numpy(float)
            okc = np.isfinite(cts_b)
            if okc.sum() > 50:
                c_model = uno_cindex(ext_b["_time"].to_numpy(float)[okc], ext_b["_status"].to_numpy(int)[okc], cife[okc], 5.0)
                c_ccr = uno_cindex(ext_b["_time"].to_numpy(float)[okc], ext_b["_status"].to_numpy(int)[okc], cife_c[okc], 5.0)
                c_cts = uno_cindex(ext_b["_time"].to_numpy(float)[okc], ext_b["_status"].to_numpy(int)[okc], cts_b[okc], 5.0)
                boot_ext_delta_c.append(c_model - c_cts)
                boot_ext_delta_c_cts5cr.append(c_ccr - c_cts)
        except Exception:
            pass
        if (b_idx + 1) % 50 == 0:
            print(f"  bootstrap {b_idx+1}/{N_BOOT}  {time.time()-t0:.0f}s")

    # Export age-spline cause-specific HR curve CSV
    arr_dr_c = np.vstack(boot_curve_dr)
    arr_dth_c = np.vstack(boot_curve_dth)
    spline_rows = []
    for i, a_val in enumerate(age_grid):
        spline_rows.append({
            "age": float(a_val),
            "drfi_hr": float(pt_curve_dr[i]),
            "drfi_lo": float(np.quantile(arr_dr_c[:, i], 0.025)),
            "drfi_hi": float(np.quantile(arr_dr_c[:, i], 0.975)),
            "death_hr": float(pt_curve_dth[i]),
            "death_lo": float(np.quantile(arr_dth_c[:, i], 0.025)),
            "death_hi": float(np.quantile(arr_dth_c[:, i], 0.975)),
        })
    pd.DataFrame(spline_rows).to_csv(CURVE / "upgrade_age_spline_hr.csv", index=False)

    # Build clean multivariable CSH regression table
    cov_labels = {
        "N1_1to3": "Nodal status N1 (1–3 positive vs N0)",
        "N2plus_4plus": "Nodal status N2+ (≥4 positive vs N0)",
        "size_per_10mm": "Tumor size (per 10 mm increase)",
        "grade": "Histologic grade (per grade unit)",
        "pr_pos": "Progesterone receptor positive (vs negative)",
        "chemo": "Prior adjuvant chemotherapy (yes vs no)",
    }
    mv_table = [
        {
            "predictor": "Age at diagnosis (75 vs 60 years, spline)",
            "drfi_hr": age_hr_75,
            "drfi_lo": percentile_ci(boot_age_hr)["lo"],
            "drfi_hi": percentile_ci(boot_age_hr)["hi"],
            "death_hr": age_hr_75_death,
            "death_lo": percentile_ci(boot_age_hr_death)["lo"],
            "death_hi": percentile_ci(boot_age_hr_death)["hi"],
        }
    ]
    for c_i, nm in enumerate(COV_NAMES[2:], start=2):
        ci1 = percentile_ci(boot_cov_hr1[nm])
        ci2 = percentile_ci(boot_cov_hr2[nm])
        mv_table.append({
            "predictor": cov_labels[nm],
            "drfi_hr": float(np.exp(f1_dr["beta"][c_i] / f1_dr["sd"][c_i])),
            "drfi_lo": ci1["lo"], "drfi_hi": ci1["hi"],
            "death_hr": float(np.exp(f2_dr["beta"][c_i] / f2_dr["sd"][c_i])),
            "death_lo": ci2["lo"], "death_hi": ci2["hi"],
        })

    basel = {
        "SCANB_T5": baseline_block(sb, sb["time_rfi"], sb["status_rfi"], "pam50_grp"),
        "METABRIC_T5": baseline_block(mb, mb["time_rfs"], mb["status_rfs"], "pam50_grp"),
        "TCGA_T5_CSM": baseline_block(tc, tc["time_csm"], tc["status_csm"], "pam50_grp"),
        "GSE20685_T5_AllM0": baseline_block(gs, gs["time_rec"], gs["status_rec"]),
    }

    # Independent 400-replicate bootstrap 95% CIs for headline Aalen-Johansen CIFs
    rng_cif = np.random.default_rng(SEED + 999)

    def add_cif_boot_ci(df, time_col, status_col, horizon, target_block, n_rep=400):
        def _boot(sub_df, entry):
            t_arr = sub_df[time_col].to_numpy(float)
            s_arr = sub_df[status_col].to_numpy(int)
            n_sub = len(t_arr)
            d1, d2 = [], []
            for _ in range(n_rep):
                idx = rng_cif.integers(0, n_sub, size=n_sub)
                est = aj_at(t_arr[idx], s_arr[idx], horizon)
                if est["supported"]:
                    d1.append(est["cif1"])
                    d2.append(est["cif2"])
            c1_ci = percentile_ci(d1)
            c2_ci = percentile_ci(d2)
            entry["cif1_boot_lo"] = c1_ci["lo"]
            entry["cif1_boot_hi"] = c1_ci["hi"]
            entry["cif2_boot_lo"] = c2_ci["lo"]
            entry["cif2_boot_hi"] = c2_ci["hi"]

        _boot(df, target_block["overall"])
        for age in AGE_ORDER:
            _boot(df[df["age_grp"] == age], target_block["by_age"][age])

    add_cif_boot_ci(sb, "time_rfi", "status_rfi", 5.0, cif_audits["scanb_rfi_5y"])
    add_cif_boot_ci(sb, "time_drfi", "status_drfi", 5.0, cif_audits["scanb_drfi_5y"])
    add_cif_boot_ci(mb, "time_rfs", "status_rfs", 5.0, cif_audits["metabric_rfs_5y"])
    add_cif_boot_ci(mb, "time_rfs", "status_rfs", 10.0, cif_audits["metabric_rfs_10y"])

    fl_pre = pre_base["cohort_flows"]
    nord_pre = pre_base["nordic_concordance"]
    nord_n = int(nord_pre["ABiM_405"]["n_total"] + nord_pre["OSLO2EMIT0_103"]["n_total"] + nord_pre["ABiM_100"]["n_total"])
    total_longitudinal_screened = int(
        fl_pre["SCANB"]["unique_patients_all"]
        + fl_pre["METABRIC"]["total_patients"]
        + fl_pre["TCGA_BRCA"]["total_patients"]
        + fl_pre["GSE20685"]["total_patients"]
    )
    total_unique_screened_all = total_longitudinal_screened + nord_n
    total_longitudinal_followup = int(
        fl_pre["SCANB"]["followup_cohort_unique_patients"]
        + fl_pre["METABRIC"]["total_patients"]
        + fl_pre["TCGA_BRCA"]["total_patients"]
        + fl_pre["GSE20685"]["total_patients"]
    )
    total_followup_plus_nordic = total_longitudinal_followup + nord_n

    results = {
        "meta": {
            "analysis": "paired_penalized_cause_specific_hazards",
            "seed": SEED,
            "n_bootstrap": N_BOOT,
            "penalty": PENALTY,
            "horizon_years": HORIZON,
            "support_rule": "Age-by-node cell must have at least 10 patients still followed at 5 years",
            "landmark_rule": "Follow-up must extend strictly beyond 5.0 years; events or censoring at exactly 5.0 years are excluded.",
            "tcga_rule": "Cancer-mortality landmark excludes progression at or before year 5",
            "elapsed_sec": None,
            "total_patients_screened_all_profiles": pre_base["total_patients_screened_all_profiles"],
            "total_unique_patients_screened": total_unique_screened_all,
            "total_longitudinal_patients_screened": total_longitudinal_screened,
            "total_followup_eligible_plus_nordic": total_followup_plus_nordic,
            "total_longitudinal_followup_eligible": total_longitudinal_followup,
        },
        "baseline_summary": basel,
        "cif_audits": cif_audits,
        "followup_support": support_rows,
        "horizon_counts": {
            "metabric_5y": meta_h5,
            "metabric_10y": meta_h10,
            "tcga_excluded_prelandmark_progression": int(pre_prog.fillna(False).sum()),
            "tcga_n_before": tc_all_n,
        },
        "model_drfi": {
            "n": int(len(dev_dr)),
            "events": int((dev_dr["_status"] == 1).sum()),
            "competing": int((dev_dr["_status"] == 2).sum()),
            "knots_age": [float(k) for k in knots_dr],
            "apparent": apparent_dr,
            "out_of_fold": oof_metrics,
            "cts5_cr_oof": oof_cts_cr_metrics,
            "age_hr_75_vs_60": age_hr_75,
            "age_hr_50_vs_60": age_hr_50,
            "competing_death_hr_75_vs_60": age_hr_75_death,
            "competing_death_hr_50_vs_60": age_hr_50_death,
            "age_hr_75_vs_60_boot": percentile_ci(boot_age_hr),
            "competing_death_hr_75_vs_60_boot": percentile_ci(boot_age_hr_death),
            "multivariable_csh_table": mv_table,
            "max_cif_sum": float(np.max(cif1_dr + cif2_dr)),
            "max_cif_sum_cts5_cr": float(np.max(cif1_dr_cts + cif2_dr_cts)),
            "cts5_comparison": cts_vs_model,
            "cts5_groups_drfi": cts_groups,
            "paired_oob_delta_brier_model_minus_cts5": percentile_ci(boot_delta_brier),
            "paired_oob_delta_nb5_model_minus_cts5": percentile_ci(boot_delta_nb),
            "paired_oob_delta_c_model_minus_cts5_cont": percentile_ci(boot_delta_c_int),
            "paired_oob_delta_c_cts5cr_minus_cts5_cont": percentile_ci(boot_delta_c_cts5cr_int),
        },
        "model_rfi_transport": {
            "n": int(len(dev_rfi)),
            "events": int((dev_rfi["_status"] == 1).sum()),
            "competing": int((dev_rfi["_status"] == 2).sum()),
            "apparent": apparent_rfi,
            "external_metabric_frozen_5y": frozen_5,
            "external_cts5_cr_frozen_5y": frozen_5_cts_cr,
            "external_metabric_slope_10y": slope_10,
            "external_metabric_crossfit_recalibration_5y": cross_5,
            "external_cts5_cr_crossfit_recalibration_5y": cross_5_cts_cr,
            "external_calibration_quintiles_frozen": calib_q,
            "external_cts5_discrimination": external_cts,
            "boot_external_oe": percentile_ci(boot_ext_oe),
            "boot_external_brier": percentile_ci(boot_ext_brier),
            "boot_external_slope_5y": percentile_ci(boot_ext_slope5),
            "boot_external_slope_10y": percentile_ci(boot_ext_slope10),
            "boot_external_delta_c_model_minus_cts5": percentile_ci(boot_ext_delta_c),
            "boot_external_delta_c_cts5cr_minus_cts5": percentile_ci(boot_ext_delta_c_cts5cr),
            "max_external_cif_sum": float(np.max(cif1_e + cif2_e)),
        },
        "decision": decision,
        "gse_landmark": {
            "n": int(len(gs)),
            "excluded_event_or_censor_at_exact_year_5": gse_excl_exact5,
            "cif": cif_audits["gse_rec_5y"],
        },
        "who_2023_lifetable_transport": pre_base["who_2023_lifetable_transport"],
        "nordic_concordance": pre_base["nordic_concordance"],
        "cohort_flows": pre_base["cohort_flows"],
        "sensitivity_mature_2010_2013": sensitivity_mature_2010_2013,
    }
    results["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    cleaned = clean(results)
    (RES / "master_results.json").write_text(json.dumps(cleaned, indent=2), encoding="utf-8")
    export_tables_csv(cleaned)
    print(f"[done] {cleaned['meta']['elapsed_sec']}s  wrote master_results.json and synced 11 CSV tables")


if __name__ == "__main__":
    main()
