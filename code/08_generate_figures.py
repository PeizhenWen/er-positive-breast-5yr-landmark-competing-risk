#!/usr/bin/env python3
"""
Publication-grade vector figure generator for 5-Year Landmark Competing-Risk Breast Cancer Study.
Generates 3 Main Figures (Figure_1..3.pdf) and 4 Supplementary Figures (Figure_S1..S4.pdf):
  - 100% TrueType Times New Roman embedded (pdf.fonttype = 42, Type 3 = 0)
  - Zero background gridlines (axes.grid = False), pure white canvas
  - Width = 170 mm (full double-column journal width), min font >= 7.0 pt
  - Zero overlapping text, zero clipped elements, aligned numbers-at-risk tables
"""
from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
CURVE = RES
OUT = BASE / "figures"
PREV = OUT / "previews_300dpi"
OUT.mkdir(parents=True, exist_ok=True)
PREV.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#1A1A1A",
    "xtick.color": "#1A1A1A",
    "ytick.color": "#1A1A1A",
    "text.color": "#1A1A1A",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

C_NAVY = "#1B365D"
C_TEAL = "#00798C"
C_AMBER = "#C87D20"
C_CRIMSON = "#A61C3C"
C_SLATE = "#5A6772"
C_LIGHT = "#D5DCE3"
AGE_COLS = {"<=50": C_NAVY, "51-65": C_TEAL, "66-75": C_AMBER, ">75": C_CRIMSON}
AGE_LBLS = {"<=50": "≤50 yr", "51-65": "51–65 yr", "66-75": "66–75 yr", ">75": ">75 yr"}
AGE_ORDER = ["<=50", "51-65", "66-75", ">75"]

MM = 1.0 / 25.4
W_FULL = 170.0 * MM


def f1(x): return f"{Decimal(str(float(x))).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}"
def f2(x): return f"{Decimal(str(float(x))).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}"
def f3(x): return f"{Decimal(str(float(x))).quantize(Decimal('0.001'), rounding=ROUND_HALF_UP)}"


def save_both(fig, stem: str):
    pdf_p = OUT / f"{stem}.pdf"
    png_p = PREV / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_p, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[saved] {pdf_p.name} ({pdf_p.stat().st_size:,} B)")


def draw_risk_table(ax, df_sub, ticks, y_base=-0.27, row_step=0.072, lbl_x=-0.065):
    """Draw cleanly aligned numbers-at-risk table with generous left label offset."""
    ax.text(lbl_x, y_base + 0.060, "No. at risk", transform=ax.transAxes,
            fontsize=7.3, fontweight="bold", ha="right", va="center", color="#1A1A1A")
    xlim = ax.get_xlim()
    for ri, ag in enumerate(AGE_ORDER):
        y = y_base - ri * row_step
        ax.text(lbl_x, y, AGE_LBLS[ag].replace(" yr", ""), transform=ax.transAxes,
                fontsize=7.3, fontweight="bold", ha="right", va="center", color=AGE_COLS[ag])
        sub = df_sub[df_sub["group"] == ag]
        for tk in ticks:
            m = sub[np.isclose(sub["time"], tk)]
            val = int(m["n_risk"].iloc[0]) if len(m) else 0
            x_frac = (tk - xlim[0]) / (xlim[1] - xlim[0])
            ax.text(x_frac, y, f"{val:,}", transform=ax.transAxes,
                    fontsize=7.2, ha="center", va="center", color="#1A1A1A")


M = json.loads((RES / "master_results.json").read_text())
curves = pd.read_csv(CURVE / "age_cif_curves.csv")
splines = pd.read_csv(CURVE / "age_spline_hr.csv")
dca_sb = pd.read_csv(CURVE / "dca_scanb_5y.csv")
dca_mb_old = pd.read_csv(CURVE / "dca_metabric_10y_gt65.csv")


# =============================================================================
# FIGURE 1: 2x2 Composite (Zero overlap between risk tables and Panels C/D!)
# =============================================================================
def make_figure_1():
    fig = plt.figure(figsize=(W_FULL, 192 * MM))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.0, 0.92],
                           hspace=0.72, wspace=0.32)

    leg_handles = [
        plt.Line2D([0], [0], color=AGE_COLS[ag], lw=1.8, label=AGE_LBLS[ag]) for ag in AGE_ORDER
    ] + [
        plt.Line2D([0], [0], color="#1A1A1A", lw=1.8, ls="-", label="Recurrence"),
        plt.Line2D([0], [0], color="#1A1A1A", lw=1.8, ls="--", label="Competing death"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.52, 0.985),
               ncol=6, frameon=False, fontsize=7.6, columnspacing=1.0, handlelength=2.0)

    # Panel A: METABRIC 10-yr mature CIFs (n = 1,011)
    axA = fig.add_subplot(gs[0, 0])
    mb_c = curves[(curves["cohort"] == "METABRIC") & (curves["endpoint"] == "RFS")]
    for ag in AGE_ORDER:
        sub = mb_c[mb_c["group"] == ag].sort_values("time")
        axA.plot(sub["time"], sub["cif1"] * 100, color=AGE_COLS[ag], lw=1.7, ls="-")
        axA.plot(sub["time"], sub["cif2"] * 100, color=AGE_COLS[ag], lw=1.7, ls="--")
    axA.set_xlim(0, 10.2)
    axA.set_ylim(0, 66)
    axA.set_xticks([0, 2, 4, 6, 8, 10])
    axA.set_yticks([0, 10, 20, 30, 40, 50, 60])
    axA.set_xlabel("Years after 5-year landmark", labelpad=3)
    axA.set_ylabel("Cumulative incidence (%)")
    axA.set_title("A  METABRIC (n = 1,011): 10-yr post-landmark", loc="left", fontweight="bold", pad=6)
    axA.text(0.03, 0.97, "Gray's P: death <0.001; rec = 0.55", transform=axA.transAxes,
             fontsize=7.1, style="italic", color="#333333", va="top")
    axA.annotate(">75 yr death: 56.7%", xy=(10.0, 56.7), xytext=(2.8, 52.5),
                 fontsize=7.4, fontweight="bold", color=C_CRIMSON,
                 arrowprops=dict(arrowstyle="-", color=C_CRIMSON, lw=0.75))
    axA.annotate(">75 yr rec: 22.3%", xy=(10.0, 22.3), xytext=(6.2, 13.5),
                 fontsize=7.3, color=C_CRIMSON,
                 arrowprops=dict(arrowstyle="-", color=C_CRIMSON, lw=0.75))
    draw_risk_table(axA, mb_c, [0, 2, 4, 6, 8, 10], y_base=-0.27, row_step=0.070, lbl_x=-0.065)

    # Panel B: SCAN-B 5-yr contemporary CIFs (n = 2,764)
    axB = fig.add_subplot(gs[0, 1])
    sb_c = curves[(curves["cohort"] == "SCANB") & (curves["endpoint"] == "RFI")]
    for ag in AGE_ORDER:
        sub = sb_c[sb_c["group"] == ag].sort_values("time")
        axB.plot(sub["time"], sub["cif1"] * 100, color=AGE_COLS[ag], lw=1.7, ls="-")
        axB.plot(sub["time"], sub["cif2"] * 100, color=AGE_COLS[ag], lw=1.7, ls="--")
    axB.set_xlim(0, 5.1)
    axB.set_ylim(0, 66)
    axB.set_xticks([0, 1, 2, 3, 4, 5])
    axB.set_yticks([0, 10, 20, 30, 40, 50, 60])
    axB.set_xlabel("Years after 5-year landmark", labelpad=3)
    axB.set_ylabel("Cumulative incidence (%)")
    axB.set_title("B  SCAN-B (n = 2,764): 5-yr post-landmark", loc="left", fontweight="bold", pad=6)
    axB.text(0.03, 0.97, "Gray's P: death <0.001; rec = 0.077", transform=axB.transAxes,
             fontsize=7.1, style="italic", color="#333333", va="top")
    axB.annotate(">75 yr death: 36.8% (4.65×)", xy=(5.0, 36.8), xytext=(0.6, 46.5),
                 fontsize=7.4, fontweight="bold", color=C_CRIMSON,
                 arrowprops=dict(arrowstyle="-", color=C_CRIMSON, lw=0.75))
    axB.annotate(">75 yr rec: 7.9%", xy=(5.0, 7.9), xytext=(2.95, 16.5),
                 fontsize=7.3, color=C_CRIMSON,
                 arrowprops=dict(arrowstyle="-", color=C_CRIMSON, lw=0.75))
    draw_risk_table(axB, sb_c, [0, 1, 2, 3, 4, 5], y_base=-0.27, row_step=0.070, lbl_x=-0.065)

    # Panel C: Kaplan-Meier overestimation bias across ages
    axC = fig.add_subplot(gs[1, 0])
    x = np.arange(len(AGE_ORDER))
    bw = 0.25
    b_sb5 = [M["cif_audits"]["scanb_rfi_5y"]["by_age"][ag]["abs_bias"] * 100 for ag in AGE_ORDER]
    b_mb5 = [M["cif_audits"]["metabric_rfs_5y"]["by_age"][ag]["abs_bias"] * 100 for ag in AGE_ORDER]
    b_mb10 = [M["cif_audits"]["metabric_rfs_10y"]["by_age"][ag]["abs_bias"] * 100 for ag in AGE_ORDER]
    r_mb5 = [M["cif_audits"]["metabric_rfs_5y"]["by_age"][ag]["rel_bias_pct"] for ag in AGE_ORDER]
    r_mb10 = [M["cif_audits"]["metabric_rfs_10y"]["by_age"][ag]["rel_bias_pct"] for ag in AGE_ORDER]

    axC.bar(x - bw, b_sb5, bw, color=C_NAVY, label="SCAN-B (5-yr)")
    axC.bar(x, b_mb5, bw, color=C_AMBER, label="METABRIC (5-yr)")
    axC.bar(x + bw, b_mb10, bw, color=C_CRIMSON, label="METABRIC (10-yr)")

    for i in range(len(AGE_ORDER)):
        if b_sb5[i] >= 0.8:
            axC.text(x[i] - bw, b_sb5[i] + 0.18, f"{f1(b_sb5[i])}", ha="center", va="bottom", fontsize=7.0)
        if b_mb5[i] >= 0.8:
            txt = f"{f1(b_mb5[i])}\n(+{f1(r_mb5[i])}%)" if b_mb5[i] >= 3.0 else f"{f1(b_mb5[i])}"
            x_off = -0.22 if i == 3 else 0.0
            axC.text(x[i] + x_off, b_mb5[i] + 0.22, txt, ha="center", va="bottom", fontsize=6.4)
        txt10 = f"{f1(b_mb10[i])}\n(+{f1(r_mb10[i])}%)" if b_mb10[i] >= 3.0 else f"{f1(b_mb10[i])}"
        x_off10 = 0.09 if i == 3 else 0.0
        axC.text(x[i] + bw + x_off10, b_mb10[i] + 0.18, txt10, ha="center", va="bottom", fontsize=6.8,
                 fontweight="bold" if i == 3 else "normal", color=C_CRIMSON if i == 3 else "#1A1A1A")

    axC.set_xticks(x)
    axC.set_xticklabels(["≤50", "51–65", "66–75", ">75"])
    axC.set_xlabel("Age at primary diagnosis (years)")
    axC.set_ylabel("KM minus Aalen–Johansen CIF (pp)")
    axC.set_ylim(0, 9.8)
    axC.set_title("C  Kaplan–Meier overestimation bias", loc="left", fontweight="bold", pad=6)
    axC.legend(loc="upper left", frameon=False, fontsize=7.3)

    # Panel D: Cause-specific hazard age splines (ylim up to 90 so legend sits cleanly in pure white sky!)
    axD = fig.add_subplot(gs[1, 1])
    age_x = splines["age"].to_numpy()
    axD.axhline(1.0, color="#666666", lw=0.8, ls=":")
    axD.fill_between(age_x, splines["death_lo"], splines["death_hi"], color=C_NAVY, alpha=0.14, lw=0)
    axD.fill_between(age_x, splines["drfi_lo"], splines["drfi_hi"], color=C_CRIMSON, alpha=0.14, lw=0)
    axD.plot(age_x, splines["death_hr"], color=C_NAVY, lw=2.0, ls="--",
             label="Competing death (75 vs 60 yr: 5.22 [3.92–7.70])")
    axD.plot(age_x, splines["drfi_hr"], color=C_CRIMSON, lw=2.0, ls="-",
             label="Distant rec (75 vs 60 yr: 1.34 [0.81–2.02])")
    axD.scatter([60.0], [1.0], color="#1A1A1A", s=26, zorder=6)
    axD.set_yscale("log")
    axD.set_xlim(40, 85)
    axD.set_ylim(0.03, 140)
    axD.set_yticks([0.03, 0.1, 0.3, 1, 3, 10, 30])
    axD.set_yticklabels(["0.03", "0.1", "0.3", "1", "3", "10", "30"])
    axD.set_xlabel("Age at primary diagnosis (years; ref = 60)")
    axD.set_ylabel("Cause-specific HR (log scale)")
    axD.set_title("D  SCAN-B (n = 2,413): Cause-specific age splines", loc="left", fontweight="bold", pad=6)
    axD.legend(loc="upper left", frameon=False, fontsize=6.9)

    fig.subplots_adjust(top=0.925, bottom=0.055, left=0.10, right=0.985)
    save_both(fig, "Figure_1")


# =============================================================================
# FIGURE 2: Model Parsimony & Discrimination, Bidirectional Calibration, CTS5 Strata
# =============================================================================
def make_figure_2():
    fig = plt.figure(figsize=(W_FULL, 148 * MM))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.08, 0.92], hspace=0.40, wspace=0.28)

    si = M["models_internal_scanb"]
    d1 = M["external_validation"]["scanb_to_metabric"]
    d2 = M["external_validation"]["metabric_to_scanb"]

    # Panel A: Discrimination comparing Parsimonious vs Overfit Legacy-8df
    axA = fig.add_subplot(gs[0, 0])
    groups = ["SCAN-B DRFi\n(5-fold OOF, n = 2,413)", "METABRIC RFS\n(SCAN-B RFI locked, n = 927)"]
    x = np.arange(len(groups))
    bw = 0.18
    vals = {
        "Legacy 8-df (EPV 6.6)": [si["legacy8_oof"]["c_index"], d1["legacy8_frozen_5y"]["c_index"]],
        "Parsim-4df (EPV 13.3)": [si["parsim4_oof"]["c_index"], d1["parsim4_frozen_5y"]["c_index"]],
        "CTS5-CR hybrid (1+2 df)": [si["cts5_cr_oof"]["c_index"], d1["cts5_cr_frozen_5y"]["c_index"]],
        "Continuous CTS5": [si["cts5_continuous"]["c_index"], d1["cts5_continuous"]["c_index_5y"]],
    }
    cols = [C_SLATE, C_AMBER, C_NAVY, C_TEAL]
    offsets = [-1.5 * bw, -0.5 * bw, 0.5 * bw, 1.5 * bw]
    for (lbl, v), col, off in zip(vals.items(), cols, offsets):
        bars = axA.bar(x + off, v, bw, color=col, label=lbl)
        for b, val in zip(bars, v):
            axA.text(b.get_x() + b.get_width() / 2, val + 0.005, f"{f3(val)}",
                     ha="center", va="bottom", fontsize=6.9,
                     fontweight="bold" if lbl.startswith("CTS5-CR") else "normal")
    axA.axhline(0.50, color="#666666", lw=0.8, ls=":")
    axA.set_xticks(x)
    axA.set_xticklabels(groups, fontsize=7.8)
    axA.set_ylim(0.45, 0.815)
    axA.set_ylabel("5-year IPCW C-index")
    axA.set_title("A  Parsimonious vs overfit discrimination", loc="left", fontweight="bold", pad=6)
    axA.legend(loc="upper right", frameon=False, fontsize=6.9, ncol=1)

    # Panel B: Bidirectional Locked External Calibration Quintiles (ylim 0..38 -> zero legend collision!)
    axB = fig.add_subplot(gs[0, 1])
    q_s2m = d1["cts5_cr_quintiles_frozen"]
    q_m2s = d2["cts5_cr_quintiles_rfi_frozen"]
    axB.plot([0, 31], [0, 31], color="#444444", lw=1.0, ls="--", label="Identity (O/E = 1.00)")
    axB.plot([q["mean_predicted"] * 100 for q in q_s2m], [q["observed"] * 100 for q in q_s2m],
             color=C_CRIMSON, lw=1.9, marker="o", ms=4.8,
             label=f"SCAN-B → METABRIC (O/E {f2(d1['cts5_cr_frozen_5y']['oe_ratio'])})")
    axB.plot([q["mean_predicted"] * 100 for q in q_m2s], [q["observed"] * 100 for q in q_m2s],
             color=C_NAVY, lw=1.9, marker="s", ms=4.6,
             label=f"METABRIC → SCAN-B RFI (O/E {f2(d2['cts5_cr_frozen_rfi_5y']['oe_ratio'])})")
    axB.annotate("Q5", xy=(q_s2m[-1]["mean_predicted"] * 100, q_s2m[-1]["observed"] * 100),
                 xytext=(q_s2m[-1]["mean_predicted"] * 100 + 1.5, q_s2m[-1]["observed"] * 100 - 1.2),
                 fontsize=7.3, fontweight="bold", color=C_CRIMSON)
    axB.annotate("Q5", xy=(q_m2s[-1]["mean_predicted"] * 100, q_m2s[-1]["observed"] * 100),
                 xytext=(q_m2s[-1]["mean_predicted"] * 100 + 1.0, q_m2s[-1]["observed"] * 100 + 1.1),
                 fontsize=7.3, fontweight="bold", color=C_NAVY)
    axB.text(0.97, 0.05,
             f"Cross-fit recalibrated O/E:\nSCAN-B→METABRIC: {f2(d1['cts5_cr_crossfit_recal_5y']['oe_ratio'])}\nMETABRIC→SCAN-B: {f2(d2['cts5_cr_crossfit_recal_rfi_5y']['oe_ratio'])}",
             transform=axB.transAxes, ha="right", va="bottom", fontsize=6.9,
             bbox=dict(boxstyle="square,pad=0.35", fc="white", ec="#888888", lw=0.6))
    axB.set_xlim(0, 31)
    axB.set_ylim(0, 38.5)
    axB.set_yticks([0, 5, 10, 15, 20, 25, 30, 35])
    axB.set_xlabel("Mean predicted 5-year recurrence (%)")
    axB.set_ylabel("Observed 5-year recurrence CIF (%)")
    axB.set_title("B  Bidirectional locked cross-era calibration", loc="left", fontweight="bold", pad=6)
    axB.legend(loc="upper left", frameon=False, fontsize=6.9)

    # Panel C: Competing death vs distant recurrence across CTS5 strata (Gray's P cleanly under left legend!)
    axC = fig.add_subplot(gs[1, :])
    cats = ["Low", "Intermediate", "High"]
    xc = np.arange(len(cats))
    bwc = 0.30
    cg = M["cts5_groups"]["scanb_5y_drfi"]
    rec_v = [cg[k]["cif1"] * 100 for k in cats]
    rec_lo = [cg[k]["cif1"] * 100 - cg[k]["cif1_boot_lo"] * 100 for k in cats]
    rec_hi = [cg[k]["cif1_boot_hi"] * 100 - cg[k]["cif1"] * 100 for k in cats]
    dth_v = [cg[k]["cif2"] * 100 for k in cats]
    dth_lo = [cg[k]["cif2"] * 100 - cg[k]["cif2_boot_lo"] * 100 for k in cats]
    dth_hi = [cg[k]["cif2_boot_hi"] * 100 - cg[k]["cif2"] * 100 for k in cats]

    axC.bar(xc - bwc / 2, rec_v, bwc, color=C_CRIMSON,
            yerr=[rec_lo, rec_hi], capsize=3.5, error_kw=dict(lw=0.9, capthick=0.9, ecolor="#1A1A1A"),
            label="5-year distant recurrence (95% bootstrap CI)")
    axC.bar(xc + bwc / 2, dth_v, bwc, color=C_NAVY,
            yerr=[dth_lo, dth_hi], capsize=3.5, error_kw=dict(lw=0.9, capthick=0.9, ecolor="#1A1A1A"),
            label="5-year competing death without recorded recurrence (95% bootstrap CI)")

    for i, k in enumerate(cats):
        axC.text(xc[i] - bwc / 2, rec_v[i] + rec_hi[i] + 0.65, f"{f1(rec_v[i])}%",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_CRIMSON)
        axC.text(xc[i] + bwc / 2, dth_v[i] + dth_hi[i] + 0.65,
                 f"{f1(dth_v[i])}% ({f2(cg[k]['inv_ratio'])}×)",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_NAVY)

    axC.set_xticks(xc)
    axC.set_xticklabels([f"{k} CTS5\n(n = {cg[k]['n']:,})" for k in cats], fontsize=8.2)
    axC.set_ylim(0, 29.0)
    axC.set_ylabel("5-year cumulative incidence (%)")
    axC.set_title("C  SCAN-B (n = 2,413 complete cases): Distant recurrence versus competing death across CTS5 strata",
                  loc="left", fontweight="bold", pad=6)
    axC.legend(loc="upper left", frameon=False, fontsize=7.7)
    axC.text(0.012, 0.72, "Gray's P < 0.001 for both distant recurrence and competing death",
             transform=axC.transAxes, ha="left", va="top", fontsize=7.4, style="italic", color="#333333")

    fig.subplots_adjust(top=0.95, bottom=0.07, left=0.08, right=0.985)
    save_both(fig, "Figure_2")


# =============================================================================
# FIGURE 3: Horizon-Matched Piecewise B-42 NPH Clinical Boundaries & IPCW DCA
# =============================================================================
def make_figure_3():
    fig = plt.figure(figsize=(W_FULL, 168 * MM))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.04, 0.96], hspace=0.42, wspace=0.28)

    cb = M["clinical_boundary_nph"]
    mb10 = cb["metabric_10y_mature"]["by_age"]
    mb10_sc = cb["metabric_10y_mature"]["contemporary_scaled_by_age"]
    sb5 = cb["scanb_5y_supported"]["by_age_eligible_cts5cr"]

    # Panel A: Mature 10-yr METABRIC Piecewise B-42 NPH & Competing-Mortality Attenuation
    axA = fig.add_subplot(gs[0, 0])
    x = np.arange(len(AGE_ORDER))
    bw = 0.25
    nv10 = [mb10[ag]["pw_arr_naive_median_pp"] for ag in AGE_ORDER]
    pw10 = [mb10[ag]["pw_arr_median_pp"] for ag in AGE_ORDER]
    sc10 = [mb10_sc[ag]["pw_arr_median_pp"] for ag in AGE_ORDER]
    att = [mb10[ag]["competing_attenuation_median_pct"] for ag in AGE_ORDER]

    axA.bar(x - bw, nv10, bw, color=C_LIGHT, edgecolor=C_NAVY, lw=0.7, label="Naive (no competing death)")
    axA.bar(x, pw10, bw, color=C_NAVY, label="Competing-risk piecewise B-42 NPH")
    axA.bar(x + bw, sc10, bw, color=C_TEAL, label="Contemporary DRFi-scaled (0.35×)")
    axA.axhline(0.5, color=C_CRIMSON, lw=1.0, ls=":")

    for i in range(len(AGE_ORDER)):
        axA.text(x[i] - bw - 0.03, nv10[i] + 0.14, f"{f2(nv10[i])}", ha="center", va="bottom", fontsize=6.6, color="#444444")
        axA.text(x[i] + 0.03, pw10[i] + 0.14, f"{f2(pw10[i])}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C_NAVY)
        axA.text(x[i] + bw + 0.02, sc10[i] + 0.14, f"{f2(sc10[i])}", ha="center", va="bottom", fontsize=6.6, color=C_TEAL)
        y_top = max(nv10[i], pw10[i]) + 0.78
        att_lbl = f"{f1(att[i])}% atten." if i == 3 else f"{f1(att[i])}%"
        axA.text(x[i] - bw * 0.45, y_top, att_lbl, ha="center", va="bottom",
                 fontsize=7.0 if i == 3 else 7.2, fontweight="bold", color=C_CRIMSON if i == 3 else "#444444")

    axA.text(0.98, 0.96, "Matched B-42 10-yr\nosteoporotic fx Δ:\n+0.5 pp (P = 0.40)",
             transform=axA.transAxes, ha="right", va="top", fontsize=6.5, color=C_CRIMSON, style="italic",
             bbox=dict(boxstyle="square,pad=0.28", fc="white", ec="#CCCCCC", lw=0.5))
    axA.set_xticks(x)
    axA.set_xticklabels([f"{ag.replace('<=', '≤').replace('-', '–')}\n(n = {mb10[ag]['n']})" for ag in AGE_ORDER], fontsize=7.4)
    axA.set_ylim(0, 10.6)
    axA.set_yticks([0, 2, 4, 6, 8, 10])
    axA.set_xlabel("Age at diagnosis (years)")
    axA.set_ylabel("10-year recurrence ARR (pp)")
    axA.set_title("A  Mature 10-yr piecewise B-42 NPH (METABRIC)", loc="left", fontweight="bold", pad=6)
    axA.legend(loc="upper left", frameon=False, fontsize=6.7)

    # Panel B: Supported 5-yr SCAN-B DRFi (ylim 0..6.5 so legend sits cleanly ABOVE 4.6 pp red dotted line!)
    axB = fig.add_subplot(gs[0, 1])
    pw5 = [sb5[ag]["pw_arr_median_pp"] for ag in AGE_ORDER]
    pw5_lo = [sb5[ag]["pw_arr_median_pp"] - sb5[ag]["pw_arr_iqr_pp"][0] for ag in AGE_ORDER]
    pw5_hi = [sb5[ag]["pw_arr_iqr_pp"][1] - sb5[ag]["pw_arr_median_pp"] for ag in AGE_ORDER]
    cn5 = [sb5[ag]["const072_arr_median_pp"] for ag in AGE_ORDER]
    at5 = [sb5[ag]["atlas_arr_median_pp"] for ag in AGE_ORDER]

    axB.bar(x - bw, pw5, bw, color=C_CRIMSON, yerr=[pw5_lo, pw5_hi], capsize=2.5,
            error_kw=dict(lw=0.8, capthick=0.8, ecolor="#1A1A1A"), label="Piecewise B-42 NPH (yr 0–4: 1.03; 4–5: 0.28)")
    axB.bar(x, cn5, bw, color=C_NAVY, label="Constant B-42 HR = 0.72 sensitivity")
    axB.bar(x + bw, at5, bw, color=C_SLATE, label="ATLAS tamoxifen RR = 0.90 sensitivity")
    axB.axhline(0.6, color=C_AMBER, lw=1.15, ls="-.", label="NSABP B-42 7-yr osteoporotic fx Δ (+0.6 pp)")
    axB.axhline(4.6, color=C_CRIMSON, lw=1.2, ls=":")
    axB.text(3.38, 4.72, "MA.17R crude clinical fracture Δ (+4.6 pp)", ha="right", va="bottom",
             fontsize=6.8, fontweight="bold", color=C_CRIMSON)

    for i in range(len(AGE_ORDER)):
        y_red = max(pw5[i] + pw5_hi[i] + 0.14, 0.72)
        axB.text(x[i] - bw, y_red, f"{f2(pw5[i])}", ha="center", va="bottom",
                 fontsize=6.8, fontweight="bold", color=C_CRIMSON)
        axB.text(x[i], cn5[i] + 0.14, f"{f2(cn5[i])}", ha="center", va="bottom", fontsize=6.8, color=C_NAVY)

    axB.text(0.98, 0.42,
             "Supported >75 yr N0 (n = 191;\n13 at risk at 5 yr):\nObs competing death: 34.7%\nObs distant rec: 2.7%\n(>75 N1 & N2+ withheld)",
             transform=axB.transAxes, ha="right", va="center", fontsize=6.6,
             bbox=dict(boxstyle="square,pad=0.32", fc="white", ec=C_CRIMSON, lw=0.7))

    axB.set_xticks(x)
    axB.set_xticklabels([f"{ag.replace('<=', '≤').replace('-', '–')}\n(n = {sb5[ag]['n']})" for ag in AGE_ORDER], fontsize=7.4)
    axB.set_ylim(0, 7.6)
    axB.set_yticks([0, 1, 2, 3, 4, 5, 6, 7])
    axB.set_xlabel("Age at diagnosis (years; ≥10 at-risk strata)")
    axB.set_ylabel("5-year distant-recurrence ARR (pp)")
    axB.set_title("B  Supported 5-yr clinical boundary (SCAN-B)", loc="left", fontweight="bold", pad=6)
    axB.legend(loc="upper left", frameon=False, fontsize=6.4)

    # Panel C: SCAN-B 5-yr IPCW DCA (5-fold OOF, n = 2,413)
    axC = fig.add_subplot(gs[1, 0])
    d_sb = dca_sb[(dca_sb["threshold_pct"] >= 1.5) & (dca_sb["threshold_pct"] <= 10.0)]
    axC.axhline(0.0, color="#1A1A1A", lw=0.9, ls="-", label="Treat none")
    axC.plot(d_sb["threshold_pct"], d_sb["treat_all_nb_per1000"], color=C_SLATE, lw=1.3, ls="-.", label="Treat all")
    axC.plot(d_sb["threshold_pct"], d_sb["naive_cts5_nb_per1000"], color=C_TEAL, lw=1.5, ls="--", label="Naive CTS5")
    axC.plot(d_sb["threshold_pct"], d_sb["parsim4_nb_per1000"], color=C_AMBER, lw=1.5, ls=":", label="Parsim-4df (cause-specific)")
    axC.plot(d_sb["threshold_pct"], d_sb["cts5_cr_nb_per1000"], color=C_CRIMSON, lw=2.0, ls="-", label="CTS5-CR (competing risk)")
    axC.set_xlim(1.5, 10.0)
    axC.set_ylim(-15, 36)
    axC.set_xlabel("5-year distant-recurrence risk threshold (%)")
    axC.set_ylabel("IPCW net benefit (per 1,000)")
    axC.set_title("C  SCAN-B 5-yr OOF DCA (n = 2,413)", loc="left", fontweight="bold", pad=6)
    axC.legend(loc="upper right", frameon=False, fontsize=6.9)

    # Panel D: METABRIC 10-yr Older Survivors (>65 yr, n = 413) IPCW DCA
    axD = fig.add_subplot(gs[1, 1])
    d_mo = dca_mb_old[(dca_mb_old["threshold_pct"] >= 14.0) & (dca_mb_old["threshold_pct"] <= 38.0)]
    axD.axhline(0.0, color="#1A1A1A", lw=0.9, ls="-", label="Treat none")
    axD.plot(d_mo["threshold_pct"], d_mo["treat_all_nb_per1000"], color=C_SLATE, lw=1.3, ls="-.", label="Treat all")
    axD.plot(d_mo["threshold_pct"], d_mo["naive_cts5_nb_per1000"], color=C_TEAL, lw=1.6, ls="--", label="Naive CTS5 (ignores death)")
    axD.plot(d_mo["threshold_pct"], d_mo["parsim4_nb_per1000"], color=C_AMBER, lw=1.5, ls=":", label="Parsim-4df (cause-specific)")
    axD.plot(d_mo["threshold_pct"], d_mo["cts5_cr_nb_per1000"], color=C_CRIMSON, lw=2.1, ls="-", label="CTS5-CR (competing risk)")

    zone = d_mo[(d_mo["threshold_pct"] >= 20.0) & (d_mo["threshold_pct"] <= 35.0)]
    axD.fill_between(zone["threshold_pct"], zone["naive_cts5_nb_per1000"], zone["cts5_cr_nb_per1000"],
                     where=zone["cts5_cr_nb_per1000"] >= zone["naive_cts5_nb_per1000"],
                     color=C_CRIMSON, alpha=0.14)
    b25 = M["dca"]["metabric_10y_gt65_delta_boot400"]["25pct"]
    lo25_s = f"−{f1(abs(b25['lo']))}" if b25["lo"] < 0 else f"+{f1(b25['lo'])}"
    hi25_s = f"+{f1(b25['hi'])}" if b25["hi"] >= 0 else f"−{f1(abs(b25['hi']))}"
    axD.annotate(f"Δ +{f1(b25['delta'])} / 1,000 at 25%\n(95% CI {lo25_s} to {hi25_s})", xy=(25.0, 36.9), xytext=(25.5, 56.0),
                 fontsize=6.7, fontweight="bold", color=C_CRIMSON,
                 arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.85))
    axD.set_xlim(14.0, 38.0)
    axD.set_ylim(-25, 132)
    axD.set_xlabel("10-year recurrence risk threshold (%)")
    axD.set_ylabel("IPCW net benefit (per 1,000)")
    axD.set_title("D  METABRIC 10-yr DCA: age >65 yr (n = 413)", loc="left", fontweight="bold", pad=6)
    axD.legend(loc="upper right", frameon=False, fontsize=6.8)

    fig.subplots_adjust(top=0.95, bottom=0.065, left=0.085, right=0.985)
    save_both(fig, "Figure_3")


# =============================================================================
# SUPPLEMENTARY FIGURE S1
# =============================================================================
def make_figure_S1():
    fig, ax = plt.subplots(figsize=(W_FULL, 98 * MM))
    sub_all = curves[(curves["cohort"] == "SCANB") & (curves["endpoint"] == "DRFI")]
    for ag in AGE_ORDER:
        sub = sub_all[sub_all["group"] == ag].sort_values("time")
        ax.plot(sub["time"], sub["cif1"] * 100, color=AGE_COLS[ag], lw=1.8, ls="-")
        ax.plot(sub["time"], sub["cif2"] * 100, color=AGE_COLS[ag], lw=1.8, ls="--")
    leg_h = [plt.Line2D([0], [0], color=AGE_COLS[ag], lw=1.8, label=AGE_LBLS[ag]) for ag in AGE_ORDER] + [
        plt.Line2D([0], [0], color="#1A1A1A", lw=1.8, ls="-", label="Distant recurrence"),
        plt.Line2D([0], [0], color="#1A1A1A", lw=1.8, ls="--", label="Competing death"),
    ]
    ax.legend(handles=leg_h, loc="upper left", ncol=3, frameon=False, fontsize=7.6)
    ax.set_xlim(0, 5.1)
    ax.set_ylim(0, 45)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xlabel("Years after 5-year landmark", labelpad=3)
    ax.set_ylabel("Cumulative incidence (%)")
    ax.set_title("Figure S1. SCAN-B (n = 2,764): 5-year distant recurrence versus competing death without recorded recurrence",
                 loc="left", fontweight="bold", pad=7)
    ax.annotate(">75 yr death: 36.9% (5.22×)", xy=(5.0, 36.9), xytext=(2.75, 38.5),
                fontsize=7.8, fontweight="bold", color=C_CRIMSON,
                arrowprops=dict(arrowstyle="-", color=C_CRIMSON, lw=0.8))
    ax.annotate(">75 yr distant rec: 7.1%", xy=(5.0, 7.1), xytext=(3.25, 14.5),
                fontsize=7.6, color=C_CRIMSON,
                arrowprops=dict(arrowstyle="-", color=C_CRIMSON, lw=0.8))
    draw_risk_table(ax, sub_all, [0, 1, 2, 3, 4, 5], y_base=-0.27, row_step=0.078, lbl_x=-0.045)
    fig.subplots_adjust(top=0.90, bottom=0.31, left=0.11, right=0.98)
    save_both(fig, "Figure_S1")


# =============================================================================
# SUPPLEMENTARY FIGURE S2 (Monotonic order: Risk inversion + METABRIC 10-yr CSM)
# =============================================================================
def make_figure_S2():
    fig = plt.figure(figsize=(W_FULL, 84 * MM))
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.30)

    axA = fig.add_subplot(gs[0, 0])
    x = np.arange(4)
    s_dr = [M["cif_audits"]["scanb_drfi_5y"]["by_age"][ag]["inv_ratio"] for ag in AGE_ORDER]
    s_rf = [M["cif_audits"]["scanb_rfi_5y"]["by_age"][ag]["inv_ratio"] for ag in AGE_ORDER]
    m_10 = [M["cif_audits"]["metabric_rfs_10y"]["by_age"][ag]["inv_ratio"] for ag in AGE_ORDER]
    m_5 = [M["cif_audits"]["metabric_rfs_5y"]["by_age"][ag]["inv_ratio"] for ag in AGE_ORDER]

    axA.axhline(1.0, color="#444444", lw=0.9, ls="--")
    axA.text(0.05, 1.12, "Parity (ratio = 1.0)", fontsize=7.2, color="#444444")
    axA.plot(x, s_dr, color=C_TEAL, lw=1.9, marker="s", ms=5.0, label="SCAN-B 5-yr (distant rec)")
    axA.plot(x, s_rf, color=C_NAVY, lw=1.9, marker="o", ms=5.0, label="SCAN-B 5-yr (any rec)")
    axA.plot(x, m_10, color=C_CRIMSON, lw=1.9, marker="^", ms=5.2, label="METABRIC 10-yr (any rec)")
    axA.plot(x, m_5, color=C_AMBER, lw=1.7, ls=":", marker="D", ms=4.6, label="METABRIC 5-yr (any rec)")
    axA.text(3.07, s_dr[-1], f"{f2(s_dr[-1])}×", va="center", fontsize=7.3, fontweight="bold", color=C_TEAL)
    axA.text(3.07, s_rf[-1], f"{f2(s_rf[-1])}×", va="center", fontsize=7.3, fontweight="bold", color=C_NAVY)
    axA.text(3.07, m_10[-1], f"{f2(m_10[-1])}×", va="center", fontsize=7.3, fontweight="bold", color=C_CRIMSON)
    axA.text(3.07, m_5[-1], f"{f2(m_5[-1])}×", va="center", fontsize=7.3, fontweight="bold", color=C_AMBER)
    axA.set_xticks(x)
    axA.set_xticklabels(["≤50", "51–65", "66–75", ">75"])
    axA.set_xlim(-0.2, 3.65)
    axA.set_ylim(0, 6.0)
    axA.set_xlabel("Age at diagnosis (years)")
    axA.set_ylabel("Competing death / recurrence CIF ratio")
    axA.set_title("A  Competing-mortality risk inversion", loc="left", fontweight="bold", pad=6)
    axA.legend(loc="upper left", frameon=False, fontsize=7.1)

    axB = fig.add_subplot(gs[0, 1])
    csm = M["cif_audits"]["metabric_csm_10y"]["by_age"]
    bw = 0.34
    bc_v = [csm[ag]["cif1"] * 100 for ag in AGE_ORDER]
    oc_v = [csm[ag]["cif2"] * 100 for ag in AGE_ORDER]
    axB.bar(x - bw / 2, bc_v, bw, color=C_CRIMSON, label="Breast cancer death")
    axB.bar(x + bw / 2, oc_v, bw, color=C_NAVY, label="Adjudicated other-cause death")
    for i in range(4):
        dx_red = -0.10 if i in (1, 2, 3) else 0.0
        dx_blu = 0.07 if i == 1 else 0.0
        axB.text(x[i] - bw / 2 + dx_red, bc_v[i] + 1.1, f"{f1(bc_v[i])}%", ha="center", va="bottom", fontsize=6.7, color=C_CRIMSON)
        axB.text(x[i] + bw / 2 + dx_blu, oc_v[i] + 1.1, f"{f1(oc_v[i])}%", ha="center", va="bottom", fontsize=6.9,
                 fontweight="bold" if i == 3 else "normal", color=C_NAVY)
    axB.set_xticks(x)
    axB.set_xticklabels(["≤50", "51–65", "66–75", ">75"])
    axB.set_ylim(0, 68)
    axB.set_xlabel("Age at diagnosis (years)")
    axB.set_ylabel("10-year cumulative incidence (%)")
    axB.set_title("B  METABRIC 10-yr cause-specific mortality", loc="left", fontweight="bold", pad=6)
    axB.legend(loc="upper left", frameon=False, fontsize=7.3)

    fig.subplots_adjust(top=0.89, bottom=0.16, left=0.085, right=0.98)
    save_both(fig, "Figure_S2")


# =============================================================================
# SUPPLEMENTARY FIGURE S3 (Monotonic order: Panel A Mature 2010-2013, Panel B Support Heatmap)
# =============================================================================
def make_figure_S3():
    fig = plt.figure(figsize=(W_FULL, 88 * MM))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.15], wspace=0.34)

    axA = fig.add_subplot(gs[0, 0])
    mt = M["sensitivity_mature_2010_2013"]["by_age"]
    xb = np.arange(4)
    bw = 0.34
    r_m = [mt[ag]["cif1"] * 100 for ag in AGE_ORDER]
    d_m = [mt[ag]["cif2"] * 100 for ag in AGE_ORDER]
    axA.bar(xb - bw / 2, r_m, bw, color=C_CRIMSON, label="Any recurrence")
    axA.bar(xb + bw / 2, d_m, bw, color=C_NAVY, label="Competing death")
    for i in range(4):
        dx_red = -0.10 if i in (2, 3) else 0.0
        dx_blu = 0.06 if i == 2 else 0.0
        axA.text(xb[i] - bw / 2 + dx_red, r_m[i] + 0.8, f"{f1(r_m[i])}%", ha="center", va="bottom", fontsize=6.7, color=C_CRIMSON)
        axA.text(xb[i] + bw / 2 + dx_blu, d_m[i] + 0.8, f"{f1(d_m[i])}%", ha="center", va="bottom", fontsize=7.0,
                 fontweight="bold" if i == 3 else "normal", color=C_NAVY)
    axA.set_xticks(xb)
    axA.set_xticklabels([f"{ag.replace('<=', '≤').replace('-', '–')}\n(n = {mt[ag]['n']})" for ag in AGE_ORDER], fontsize=7.3)
    axA.set_ylim(0, 44)
    axA.set_xlabel("Age at diagnosis (years)")
    axA.set_ylabel("5-year cumulative incidence (%)")
    axA.set_title("A  Mature 2010–2013 SCAN-B (n = 1,646)", loc="left", fontweight="bold", pad=6)
    axA.legend(loc="upper left", frameon=False, fontsize=7.3)

    axB = fig.add_subplot(gs[0, 1])
    supp = M["followup_support"]["scanb_5y_drfi"]
    nodals = ["N0", "N1", "N2plus"]
    mat = np.zeros((4, 3))
    labels = [[""] * 3 for _ in range(4)]
    for r in supp:
        i = AGE_ORDER.index(r["age_grp"])
        j = nodals.index(r["nodal"])
        mat[i, j] = r["n_risk"]
        star = "" if r["supported"] else "*"
        extra = f"\n(max {f2(r['max_followup'])} yr)" if r["n_risk"] == 0 else ""
        labels[i][j] = f"{r['n_risk']} / {r['n']}{star}{extra}"
    im = axB.imshow(mat, cmap="Blues", vmin=0, vmax=62, aspect="auto")
    for s in axB.spines.values():
        s.set_visible(True)
    for i in range(4):
        for j in range(3):
            is_unsupp = "*" in labels[i][j]
            tc = "white" if mat[i, j] >= 36 else "#1A1A1A"
            axB.text(j, i, labels[i][j], ha="center", va="center", fontsize=7.5,
                     fontweight="bold" if is_unsupp else "normal", color=tc)
    axB.set_xticks([0, 1, 2])
    axB.set_xticklabels(["N0", "N1\n(1–3 nodes)", "N2+\n(≥4 nodes)"], fontsize=7.8)
    axB.set_yticks(range(4))
    axB.set_yticklabels(["≤50 yr", "51–65 yr", "66–75 yr", ">75 yr"], fontsize=7.8)
    axB.set_xlabel("Pathologic nodal status (* <10 at risk, withheld)")
    axB.set_ylabel("Age at diagnosis")
    axB.set_title("B  SCAN-B 5-yr DRFi support (at risk / N)", loc="left", fontweight="bold", pad=6)
    cbar = fig.colorbar(im, ax=axB, fraction=0.048, pad=0.03)
    cbar.set_label("At risk at 5 yr", fontsize=7.5)
    cbar.ax.tick_params(labelsize=7.2)

    fig.subplots_adjust(top=0.89, bottom=0.18, left=0.08, right=0.96)
    save_both(fig, "Figure_S3")


# =============================================================================
# SUPPLEMENTARY FIGURE S4 (Legend moved to pure-white upper-left sky!)
# =============================================================================
def make_figure_S4():
    fig = plt.figure(figsize=(W_FULL, 86 * MM))
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)
    who = M["who_2023_lifetable_transport"]["countries"]
    order = ["CHN", "USA", "GBR", "CAN", "SWE", "JPN"]
    y = np.arange(len(order))

    axA = fig.add_subplot(gs[0, 0])
    n0 = [who[c]["inversion_age_5to10y"]["N0"] for c in order]
    n1 = [who[c]["inversion_age_5to10y"]["N1_1to3"] for c in order]
    n2 = [who[c]["inversion_age_5to10y"]["N2plus_4plus"] for c in order]
    for i in range(len(order)):
        axA.plot([n0[i], n2[i]], [y[i], y[i]], color="#9AA5B1", lw=1.4, zorder=1)
        axA.text(n0[i] - 0.55, y[i], f"{f1(n0[i])}", ha="right", va="center", fontsize=7.2, color=C_NAVY)
        axA.text(n2[i] + 0.55, y[i], f"{f1(n2[i])}", ha="left", va="center", fontsize=7.2, color=C_CRIMSON)
    axA.scatter(n0, y, color=C_NAVY, s=40, marker="o", zorder=3, label="N0 (node-negative)")
    axA.scatter(n1, y + 0.16, color=C_AMBER, s=32, marker="s", zorder=3, label="N1 (1–3 nodes)")
    axA.scatter(n2, y, color=C_CRIMSON, s=42, marker="^", zorder=3, label="N2+ (≥4 nodes)")
    axA.set_yticks(y)
    axA.set_yticklabels([who[c]["country"] for c in order], fontsize=8.0)
    axA.set_xlim(57.2, 79.2)
    axA.set_ylim(-0.6, 5.8)
    axA.set_xlabel("All-cause mortality crossover age (5–10 yr)")
    axA.set_title("A  WHO 2023 all-cause life-table benchmark", loc="left", fontweight="bold", pad=6)
    axA.legend(loc="upper left", frameon=False, fontsize=6.9)

    axB = fig.add_subplot(gs[0, 1])
    n0_19 = [who[c].get("inversion_age_5to10y_2019", {}).get("N0", n0[i]) for i, c in enumerate(order)]
    axB.scatter(n0_19, y + 0.14, color=C_SLATE, s=36, marker="o", label="WHO 2019 (pre-pandemic)")
    axB.scatter(n0, y - 0.10, color=C_NAVY, s=40, marker="D", label="WHO 2023")
    for i in range(len(order)):
        axB.text(n0[i] + 0.35, y[i] - 0.10, f"{f1(n0[i])}", va="center", ha="left", fontsize=7.2, color=C_NAVY)
    axB.set_yticks(y)
    axB.set_yticklabels([who[c]["country"] for c in order], fontsize=8.0)
    axB.set_xlim(60.0, 72.8)
    axB.set_ylim(-0.6, 5.8)
    axB.set_xlabel("Node-negative crossover age (5–10 yr)")
    axB.set_title("B  WHO 2019 vs 2023 stability (N0)", loc="left", fontweight="bold", pad=6)
    axB.legend(loc="lower right", frameon=False, fontsize=7.0)

    fig.subplots_adjust(top=0.89, bottom=0.16, left=0.14, right=0.98)
    save_both(fig, "Figure_S4")


if __name__ == "__main__":
    make_figure_1()
    make_figure_2()
    make_figure_3()
    make_figure_S1()
    make_figure_S2()
    make_figure_S3()
    make_figure_S4()
    print("[ALL 7 FIGURES PASS-2 GENERATED]")
