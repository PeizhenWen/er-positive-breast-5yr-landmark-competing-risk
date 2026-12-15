#!/usr/bin/env python3
"""
Publication-grade multi-panel figures for Study.
170.0 mm single-page vector PDFs, 100% TrueType Times New Roman / STIX,
ZERO background gridlines, minimum font >= 6.5 pt.
"""
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tnr_nogrid_mpl
tnr_nogrid_mpl.apply()

BASE = Path(__file__).resolve().parents[2]
RES = BASE / "_WORK/03_results"
CURVE = RES / "curves"
FIG = BASE / "_WORK/04_figures"
PREV = FIG / "previews"
SUBS = [
    BASE / "figures/pdf",
    BASE / "figures/reach_pdf",
]
for d in [FIG, PREV, *SUBS]:
    d.mkdir(parents=True, exist_ok=True)

MM = 1.0 / 25.4
W = 170.0 * MM
AGES = ["<=50", "51-65", "66-75", ">75"]
AGE_LAB = {"<=50": "≤50", "51-65": "51–65", "66-75": "66–75", ">75": ">75"}
# Colorblind-safe, high-contrast academic journal palette
AGE_COLOR = {"<=50": "#1F4E79", "51-65": "#2E7D6B", "66-75": "#C27D1A", ">75": "#9E2A2B"}
C_REC = "#9E2A2B"
C_DTH = "#1F4E79"
C_TEAL = "#2E7D6B"
C_AMBER = "#C27D1A"
C_SLATE = "#4A5568"
C_LIGHT = "#D9E2EC"


def load_all():
    m = json.loads((RES / "master_results.json").read_text(encoding="utf-8"))
    cif_df = pd.read_csv(CURVE / "upgrade_age_cif_curves.csv")
    spline_df = pd.read_csv(CURVE / "upgrade_age_spline_hr.csv")
    return m, cif_df, spline_df


def style_ax(ax):
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#000000")
    ax.spines["bottom"].set_color("#000000")
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(width=0.65, length=3.0, color="#000000", labelsize=7.5)
    ax.xaxis.label.set_size(8.2)
    ax.yaxis.label.set_size(8.2)


def add_panel_title(ax, letter, title):
    ax.set_title(f"{letter}  {title}", fontsize=8.4, fontweight="bold", loc="left", pad=6, color="#000000")


def save_and_render(fig, name, supplement=False):
    pdf_path = FIG / f"{name}.pdf"
    fig.savefig(pdf_path)
    fig.savefig(PREV / f"{name}.png", dpi=300)
    if not supplement:
        for folder in SUBS:
            shutil.copy2(pdf_path, folder / f"{name}.pdf")
    plt.close(fig)
    print(f"saved {name}.pdf and rendered {name}.png")


def add_risk_table(ax_tbl, sub_df, ticks, x_max, lbl_offset=-0.18):
    """Draw compact aligned numbers-at-risk table directly below a CIF panel."""
    ax_tbl.set_xlim(0, x_max)
    ax_tbl.set_ylim(-0.5, len(AGES) - 0.1)
    ax_tbl.axis("off")
    ax_tbl.text(lbl_offset * x_max, len(AGES) - 0.25, "No. at risk", fontsize=6.7, fontweight="bold", ha="left", va="center")
    for row_i, age in enumerate(AGES):
        y = len(AGES) - 1 - row_i - 0.25
        g = sub_df[sub_df.group == age].sort_values("time")
        ax_tbl.text(lbl_offset * x_max, y, AGE_LAB[age], fontsize=6.6, color=AGE_COLOR[age], fontweight="bold", ha="left", va="center")
        for tk in ticks:
            match = g[np.isclose(g["time"], tk, atol=0.05)]
            val = int(match["n_risk"].iloc[0]) if len(match) else 0
            ax_tbl.text(tk, y, f"{val:,}", fontsize=6.6, color="#000000", ha="center", va="center")


def fig1(m, cif_df, spline_df):
    fig = plt.figure(figsize=(W, 134 * MM))
    gs = gridspec.GridSpec(
        3, 2,
        height_ratios=[3.2, 1.05, 2.5],
        hspace=0.42, wspace=0.30,
        left=0.11, right=0.96, top=0.88, bottom=0.08,
    )

    # Panel A: SCAN-B RFI
    ax_a = fig.add_subplot(gs[0, 0])
    sub_a = cif_df[(cif_df.cohort == "SCANB") & (cif_df.endpoint == "RFI")]
    for age in AGES:
        g = sub_a[sub_a.group == age].sort_values("time")
        ax_a.plot(g.time, g.cif1 * 100, color=AGE_COLOR[age], lw=1.55, ls="-")
        ax_a.plot(g.time, g.cif2 * 100, color=AGE_COLOR[age], lw=1.35, ls="--")
    ax_a.set_xlim(0, 5.0)
    ax_a.set_ylim(0, 65)
    ax_a.set_xticks([0, 1, 2, 3, 4, 5])
    ax_a.set_xlabel("Years after 5-year landmark")
    ax_a.set_ylabel("Cumulative incidence (%)")
    add_panel_title(ax_a, "A", "SCAN-B (n = 2,764): 5-yr post-landmark")
    style_ax(ax_a)
    # Direct annotations for age >75
    s_old = m["cif_audits"]["scanb_rfi_5y"]["by_age"][">75"]
    ax_a.annotate(f">75 yr death: {s_old['cif2']*100:.1f}%", xy=(4.95, s_old["cif2"]*100),
                  xytext=(1.70, 46.5), fontsize=6.9, fontweight="bold", color=AGE_COLOR[">75"],
                  arrowprops=dict(arrowstyle="-", color=AGE_COLOR[">75"], lw=0.65))
    ax_a.annotate(f">75 yr rec: {s_old['cif1']*100:.1f}%", xy=(4.95, s_old["cif1"]*100),
                  xytext=(3.20, 16.5), fontsize=6.7, color=AGE_COLOR[">75"],
                  arrowprops=dict(arrowstyle="-", color=AGE_COLOR[">75"], lw=0.65))

    ax_atbl = fig.add_subplot(gs[1, 0])
    add_risk_table(ax_atbl, sub_a, [0, 1, 2, 3, 4, 5], 5.0)

    # Panel B: METABRIC RFS
    ax_b = fig.add_subplot(gs[0, 1])
    sub_b = cif_df[(cif_df.cohort == "METABRIC") & (cif_df.endpoint == "RFS")]
    for age in AGES:
        g = sub_b[sub_b.group == age].sort_values("time")
        ax_b.plot(g.time, g.cif1 * 100, color=AGE_COLOR[age], lw=1.55, ls="-")
        ax_b.plot(g.time, g.cif2 * 100, color=AGE_COLOR[age], lw=1.35, ls="--")
    ax_b.set_xlim(0, 10.0)
    ax_b.set_ylim(0, 65)
    ax_b.set_xticks([0, 2, 4, 6, 8, 10])
    ax_b.set_xlabel("Years after 5-year landmark")
    ax_b.set_ylabel("Cumulative incidence (%)")
    add_panel_title(ax_b, "B", "METABRIC (n = 1,011): 10-yr post-landmark")
    style_ax(ax_b)
    m_old = m["cif_audits"]["metabric_rfs_10y"]["by_age"][">75"]
    ax_b.annotate(f">75 yr (n = {m_old['n']}) death: {m_old['cif2']*100:.1f}%", xy=(9.9, m_old["cif2"]*100),
                  xytext=(2.7, 56.5), fontsize=7.0, fontweight="bold", color=AGE_COLOR[">75"],
                  arrowprops=dict(arrowstyle="-", color=AGE_COLOR[">75"], lw=0.65))
    ax_b.annotate(f">75 yr rec: {m_old['cif1']*100:.1f}%", xy=(9.9, m_old["cif1"]*100),
                  xytext=(6.4, 15.2), fontsize=6.8, color=AGE_COLOR[">75"],
                  arrowprops=dict(arrowstyle="-", color=AGE_COLOR[">75"], lw=0.65))

    ax_btbl = fig.add_subplot(gs[1, 1])
    add_risk_table(ax_btbl, sub_b, [0, 2, 4, 6, 8, 10], 10.0)

    # Panel C: Cause-specific age spline HR curve (spanning bottom row)
    ax_c = fig.add_subplot(gs[2, :])
    ag = spline_df["age"].to_numpy()
    ax_c.axhline(1.0, color="#666666", lw=0.75, ls=":")
    ax_c.fill_between(ag, spline_df["death_lo"], spline_df["death_hi"], color=C_DTH, alpha=0.14, lw=0)
    ax_c.plot(ag, spline_df["death_hr"], color=C_DTH, lw=1.7, ls="--", label="Competing death without recurrence csHR (75 vs 60 yr: 5.18, 95% CI 3.90–7.95)")
    ax_c.fill_between(ag, spline_df["drfi_lo"], spline_df["drfi_hi"], color=C_REC, alpha=0.14, lw=0)
    ax_c.plot(ag, spline_df["drfi_hr"], color=C_REC, lw=1.7, ls="-", label="Late distant recurrence csHR (75 vs 60 yr: 1.27, 95% CI 0.75–2.16)")
    ax_c.scatter([60.0], [1.0], color="#000000", s=22, zorder=5)
    ax_c.set_yscale("log")
    ax_c.set_xlim(40, 85)
    # Cover the complete bootstrap envelope on both sides of the reference HR.
    ax_c.set_ylim(0.02, 50)
    bounds = spline_df[["death_lo", "death_hi", "drfi_lo", "drfi_hi"]].to_numpy()
    low, high = ax_c.get_ylim()
    if not (np.isfinite(bounds).all() and low < bounds.min() and bounds.max() < high):
        raise ValueError("Figure 1C must show the complete bootstrap confidence bands")
    ax_c.set_yticks([0.03, 0.1, 0.3, 1, 3, 10, 30])
    ax_c.set_yticklabels(["0.03", "0.1", "0.3", "1", "3", "10", "30"])
    ax_c.yaxis.set_minor_formatter(plt.NullFormatter())
    ax_c.set_xlabel("Age at primary breast cancer diagnosis (years; reference = 60 years)")
    ax_c.set_ylabel("Cause-specific hazard ratio\n(log scale, 95% bootstrap CI)")
    add_panel_title(ax_c, "C", "SCAN-B (n = 2,413): Cause-specific hazard splines for distant recurrence versus competing death")
    ax_c.legend(frameon=False, fontsize=7.2, loc="upper left")
    style_ax(ax_c)

    # Top shared legend for Panels A & B
    handles = [plt.Line2D([0], [0], color=AGE_COLOR[a], lw=1.8, label=f"{AGE_LAB[a]} yr") for a in AGES]
    handles += [
        plt.Line2D([0], [0], color="#000000", lw=1.6, ls="-", label="Recurrence"),
        plt.Line2D([0], [0], color="#000000", lw=1.4, ls="--", label="Competing death"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, fontsize=7.5, bbox_to_anchor=(0.53, 0.975))
    save_and_render(fig, "Figure_1")


def fig2(m):
    fig, axes = plt.subplots(1, 2, figsize=(W, 92 * MM))
    x = np.arange(len(AGES))
    w = 0.26

    # Panel A: Absolute KM overestimation across 3 horizons
    ax = axes[0]
    s5 = [m["cif_audits"]["scanb_rfi_5y"]["by_age"][a]["abs_bias"] * 100 for a in AGES]
    m5 = [m["cif_audits"]["metabric_rfs_5y"]["by_age"][a]["abs_bias"] * 100 for a in AGES]
    m10 = [m["cif_audits"]["metabric_rfs_10y"]["by_age"][a]["abs_bias"] * 100 for a in AGES]
    rel_s5 = [m["cif_audits"]["scanb_rfi_5y"]["by_age"][a]["rel_bias_pct"] for a in AGES]
    rel_m5 = [m["cif_audits"]["metabric_rfs_5y"]["by_age"][a]["rel_bias_pct"] for a in AGES]
    rel_m10 = [m["cif_audits"]["metabric_rfs_10y"]["by_age"][a]["rel_bias_pct"] for a in AGES]

    b1 = ax.bar(x - w, s5, w, color=C_DTH, label="SCAN-B (5-year)")
    b2 = ax.bar(x, m5, w, color=C_AMBER, label="METABRIC (5-year)")
    b3 = ax.bar(x + w, m10, w, color=C_REC, label="METABRIC (10-year)")
    for b_idx, (bars, rels) in enumerate([(b1, rel_s5), (b2, rel_m5), (b3, rel_m10)]):
        for bar, rv in zip(bars, rels):
            h = bar.get_height()
            if h >= 0.45:
                lbl = f"{h:.1f}\n(+{rv:.0f}%)" if h >= 3.0 else f"{h:.1f}"
                x_shift = -0.09 if (b_idx == 1 and h >= 3.0) else 0.0
                ax.text(bar.get_x() + bar.get_width() / 2 + x_shift, h + 0.16, lbl,
                        ha="center", va="bottom", fontsize=6.2, color="#000000")
    ax.set_xticks(x)
    ax.set_xticklabels([AGE_LAB[a] for a in AGES])
    ax.set_ylim(0, 9.2)
    ax.set_xlabel("Age at diagnosis (years)")
    ax.set_ylabel("Kaplan–Meier minus Aalen–Johansen CIF\n(percentage points)")
    add_panel_title(ax, "A", "Kaplan–Meier overestimation bias")
    ax.legend(frameon=False, fontsize=7.0, loc="upper left")
    style_ax(ax)

    # Panel B: Competing-death-to-recurrence inversion ratio
    ax = axes[1]
    def get_ratios(block):
        return [block["by_age"][a]["inv_ratio"] for a in AGES]

    r_s5_rfi = get_ratios(m["cif_audits"]["scanb_rfi_5y"])
    r_s5_drfi = get_ratios(m["cif_audits"]["scanb_drfi_5y"])
    r_m5 = get_ratios(m["cif_audits"]["metabric_rfs_5y"])
    r_m10 = get_ratios(m["cif_audits"]["metabric_rfs_10y"])

    ax.axhline(1.0, color="#000000", lw=0.8, ls="--")
    ax.text(0.05, 1.12, "Parity (ratio = 1.0)", fontsize=6.6, color="#333333", ha="left")
    ax.plot(x, r_s5_drfi, color=C_TEAL, marker="s", ms=4.5, lw=1.5, label="SCAN-B 5-yr (distant recurrence)")
    ax.plot(x, r_s5_rfi, color=C_DTH, marker="o", ms=4.5, lw=1.5, label="SCAN-B 5-yr (any recurrence)")
    ax.plot(x, r_m10, color=C_REC, marker="^", ms=4.8, lw=1.5, label="METABRIC 10-yr (any recurrence)")
    ax.plot(x, r_m5, color=C_AMBER, marker="D", ms=4.0, lw=1.3, ls=":", label="METABRIC 5-yr (any recurrence)")
    # Clean endpoint callouts for >75
    ax.text(3.06, r_s5_drfi[-1], f"{r_s5_drfi[-1]:.2f}×", fontsize=6.8, color=C_TEAL, va="center", fontweight="bold")
    ax.text(3.06, r_s5_rfi[-1] - 0.14, f"{r_s5_rfi[-1]:.2f}×", fontsize=6.8, color=C_DTH, va="center", fontweight="bold")
    ax.text(3.06, r_m10[-1], f"{r_m10[-1]:.2f}×", fontsize=6.8, color=C_REC, va="center", fontweight="bold")
    ax.text(3.06, r_m5[-1], f"{r_m5[-1]:.2f}×", fontsize=6.8, color=C_AMBER, va="center")

    ax.set_xticks(x)
    ax.set_xticklabels([AGE_LAB[a] for a in AGES])
    ax.set_xlim(-0.25, 3.65)
    ax.set_ylim(0, 5.8)
    ax.set_xlabel("Age at diagnosis (years)")
    ax.set_ylabel("Ratio of competing death to recurrence CIF")
    add_panel_title(ax, "B", "Competing-mortality risk inversion")
    ax.legend(frameon=False, fontsize=6.8, loc="upper left")
    style_ax(ax)

    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.16, top=0.88, wspace=0.30)
    save_and_render(fig, "Figure_2")


def fig3(m):
    fig = plt.figure(figsize=(W, 128 * MM))
    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[1.0, 1.05],
        hspace=0.44, wspace=0.32,
        left=0.10, right=0.97, top=0.92, bottom=0.09,
    )

    # Panel A: Discrimination comparison (SCAN-B OOF DRFi & METABRIC Frozen External)
    ax_a = fig.add_subplot(gs[0, 0])
    dr = m["model_drfi"]
    tr = m["model_rfi_transport"]
    cats = ["SCAN-B DRFi\n(5-fold OOF)", "METABRIC RFS\n(Frozen external)"]
    x = np.arange(len(cats))
    w = 0.24
    v_denovo = [dr["cts5_comparison"]["model_c_index"], tr["external_metabric_frozen_5y"]["c_index"]]
    v_cts5cr = [dr["cts5_comparison"]["cts5_cr_c_index"], tr["external_cts5_cr_frozen_5y"]["c_index"]]
    v_cts5 = [dr["cts5_comparison"]["cts5_continuous_c_index"], tr["external_cts5_discrimination"]["c_index_5y"]]

    b1 = ax_a.bar(x - w, v_denovo, w, color=C_SLATE, label="De novo paired CSH")
    b2 = ax_a.bar(x, v_cts5cr, w, color=C_DTH, label="CTS5-CR paired hybrid")
    b3 = ax_a.bar(x + w, v_cts5, w, color=C_TEAL, label="Continuous CTS5")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_a.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}",
                      ha="center", va="bottom", fontsize=6.6, color="#000000")
    ax_a.axhline(0.50, color="#666666", lw=0.7, ls=":")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(cats)
    ax_a.set_ylim(0.45, 0.77)
    ax_a.set_ylabel("5-year IPCW C-index")
    add_panel_title(ax_a, "A", "Discrimination against CTS5")
    ax_a.legend(frameon=False, fontsize=6.6, loc="upper right")
    style_ax(ax_a)

    # Panel B: Frozen external calibration quintiles in METABRIC
    ax_b = fig.add_subplot(gs[0, 1])
    q = tr["external_calibration_quintiles_frozen"]
    px = [r["mean_predicted"] * 100 for r in q]
    py = [r["observed"] * 100 for r in q]
    ax_b.plot([0, 26], [0, 26], color="#000000", lw=0.75, ls="--", label="Identity (O/E = 1.0)")
    ax_b.plot(px, py, color=C_REC, lw=1.6, marker="o", ms=5.0, label="Frozen SCAN-B model")
    ax_b.annotate("Q1", (px[0], py[0]), textcoords="offset points", xytext=(-10, 6), fontsize=6.8, color=C_REC)
    ax_b.annotate("Q5", (px[-1], py[-1]), textcoords="offset points", xytext=(6, -3), fontsize=6.8, color=C_REC, fontweight="bold")
    oe = tr["external_metabric_frozen_5y"]["oe_ratio"]
    oe_lo, oe_hi = tr["boot_external_oe"]["lo"], tr["boot_external_oe"]["hi"]
    sl5 = tr["external_metabric_frozen_5y"]["calibration_slope"]
    sl10 = tr["external_metabric_slope_10y"]["slope"]
    cf_oe = tr["external_metabric_crossfit_recalibration_5y"]["oe_ratio"]
    ax_b.text(
        0.96, 0.08,
        f"Frozen O/E: {oe:.2f} (95% CI {oe_lo:.2f}–{oe_hi:.2f})\n"
        f"Locked slope: 5 yr = {sl5:.2f}; 10 yr = {sl10:.2f}\n"
        f"Cross-fit recalibrated O/E: {cf_oe:.2f}",
        transform=ax_b.transAxes, fontsize=6.5, ha="right", va="bottom",
        bbox=dict(boxstyle="square,pad=0.35", fc="white", ec="#888888", lw=0.5),
    )
    ax_b.set_xlim(0, 26)
    ax_b.set_ylim(0, 26)
    ax_b.set_xlabel("Mean predicted 5-year recurrence (%)")
    ax_b.set_ylabel("Observed 5-year recurrence (%)")
    add_panel_title(ax_b, "B", "Frozen calibration (METABRIC, n = 927)")
    ax_b.legend(frameon=False, fontsize=6.6, loc="upper left")
    style_ax(ax_b)

    # Panel C: Competing mortality within CTS5 risk groups (spanning bottom row)
    ax_c = fig.add_subplot(gs[1, :])
    groups = ["Low", "Intermediate", "High"]
    gmap = dr["cts5_groups_drfi"]
    xc = np.arange(len(groups))
    wc = 0.34
    rec = [gmap[k]["cif1"] * 100 for k in groups]
    dth = [gmap[k]["cif2"] * 100 for k in groups]
    err_lo = [(gmap[k]["cif1"] - gmap[k]["cif1_boot_lo"]) * 100 for k in groups]
    err_hi = [(gmap[k]["cif1_boot_hi"] - gmap[k]["cif1"]) * 100 for k in groups]

    bc1 = ax_c.bar(xc - wc / 2, rec, wc, color=C_REC, yerr=[err_lo, err_hi], capsize=3.0, error_kw=dict(lw=0.8, ecolor="#000000"), label="5-year distant recurrence (95% bootstrap CI)")
    bc2 = ax_c.bar(xc + wc / 2, dth, wc, color=C_DTH, label="5-year competing death without recurrence")
    for i, k in enumerate(groups):
        ax_c.text(xc[i] - wc / 2, rec[i] + err_hi[i] + 0.55, f"{rec[i]:.1f}%", ha="center", va="bottom", fontsize=7.0, color=C_REC, fontweight="bold")
        ax_c.text(xc[i] + wc / 2, dth[i] + 0.55, f"{dth[i]:.1f}%", ha="center", va="bottom", fontsize=7.0, color=C_DTH, fontweight="bold")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([f"{k} CTS5\n(n = {gmap[k]['n']:,})" for k in groups])
    ax_c.set_ylim(0, 21.5)
    ax_c.set_ylabel("5-year cumulative incidence (%)")
    add_panel_title(ax_c, "C", "SCAN-B (n = 2,413 complete cases): Distant recurrence versus competing death across CTS5 strata")
    ax_c.legend(frameon=False, fontsize=7.2, loc="upper left")
    style_ax(ax_c)

    save_and_render(fig, "Figure_3")


def fig4(m):
    fig = plt.figure(figsize=(W, 130 * MM))
    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[1.05, 0.95],
        hspace=0.45, wspace=0.32,
        left=0.11, right=0.97, top=0.92, bottom=0.09,
    )
    dec = m["decision"]
    by = dec["by_age_eligible"]
    x = np.arange(len(AGES))

    # Panel A: Median (IQR) predicted ARR across age strata (B-42 vs ATLAS)
    ax_a = fig.add_subplot(gs[0, 0])
    w = 0.34
    arr_b42 = [by[a]["median_arr"] * 100 for a in AGES]
    iqr_lo = [(by[a]["median_arr"] - by[a]["iqr_arr"][0]) * 100 for a in AGES]
    iqr_hi = [(by[a]["iqr_arr"][1] - by[a]["median_arr"]) * 100 for a in AGES]
    arr_atl = [by[a]["median_arr_atlas"] * 100 for a in AGES]

    ax_a.bar(x - w / 2, arr_b42, w, color=C_DTH, yerr=[iqr_lo, iqr_hi], capsize=2.8,
             error_kw=dict(lw=0.8, ecolor="#000000"), label="NSABP B-42 (HR = 0.72, median & IQR)")
    ax_a.bar(x + w / 2, arr_atl, w, color=C_SLATE, alpha=0.8, label="ATLAS sensitivity (RR = 0.90)")
    ax_a.axhline(0.6, color="#000000", lw=0.9, ls="--")
    ax_a.annotate("B-42 fracture excess (0.6 pp)", xy=(2.48, 0.62), xytext=(2.45, 2.35),
                  fontsize=6.5, ha="center", va="bottom", color="#000000",
                  arrowprops=dict(arrowstyle="->", color="#000000", lw=0.6))
    ma17_pp = dec["ma17_fracture_difference"] * 100
    ax_a.axhline(ma17_pp, color=C_REC, lw=0.95, ls=":")
    ax_a.text(3.42, ma17_pp + 0.12, f"MA.17R fracture excess ({ma17_pp:.1f} pp)", fontsize=6.5, ha="right", va="bottom", color=C_REC, fontweight="bold")
    for i, val in enumerate(arr_b42):
        ax_a.text(x[i] - w / 2, val + iqr_hi[i] + 0.12, f"{val:.2f}", ha="center", va="bottom", fontsize=6.5, color=C_DTH, fontweight="bold")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([AGE_LAB[a] for a in AGES])
    ax_a.set_xlim(-0.5, 3.55)
    ax_a.set_ylim(0, 5.5)
    ax_a.set_xlabel("Age at diagnosis (years)")
    ax_a.set_ylabel("Predicted 5-year distant-recurrence\nARR (percentage points)")
    add_panel_title(ax_a, "A", "Predicted ARR vs trial fracture harms")
    ax_a.legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(0.0, 0.84))
    style_ax(ax_a)

    # Panel B: Observed 5-year CIF among eligible women (n = 2,126)
    ax_b = fig.add_subplot(gs[0, 1])
    rec = [by[a]["observed"]["cif1"] * 100 for a in AGES]
    dth = [by[a]["observed"]["cif2"] * 100 for a in AGES]
    ax_b.bar(x - w / 2, rec, w, color=C_REC, label="Observed distant recurrence")
    ax_b.bar(x + w / 2, dth, w, color=C_DTH, label="Observed competing death")
    for i in range(len(AGES)):
        ax_b.text(x[i] - w / 2 - 0.04, rec[i] + 0.7, f"{rec[i]:.1f}%", ha="center", va="bottom", fontsize=6.4, color=C_REC)
        ax_b.text(x[i] + w / 2 + 0.04, dth[i] + 0.7, f"{dth[i]:.1f}%", ha="center", va="bottom", fontsize=6.4, color=C_DTH, fontweight="bold" if i == 3 else "normal")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([f"{AGE_LAB[a]}\n(n={by[a]['n']})" for a in AGES])
    ax_b.set_ylim(0, 42)
    ax_b.set_xlabel("Age at diagnosis (years)")
    ax_b.set_ylabel("Observed 5-year cumulative incidence (%)")
    add_panel_title(ax_b, "B", "Observed risks in eligible cohort (n = 2,126)")
    ax_b.legend(frameon=False, fontsize=6.8, loc="upper left")
    style_ax(ax_b)

    # Panel C: Probabilistic classification across harm assumptions (spanning bottom)
    ax_c = fig.add_subplot(gs[1, :])
    n_el = dec["n_eligible"]
    scenarios = [
        ("NSABP B-42 osteoporotic fractures\n(+0.6 pp; paired CSH)",
         dec["n_low_benefit"] / n_el * 100,
         dec["n_uncertain"] / n_el * 100,
         dec["n_reduction_likely_above_fracture"] / n_el * 100),
        ("MA.17R clinical fractures, probabilistic\n(+4.6 pp Beta-binomial; paired CSH)",
         dec["ma17_harm_prob_n_low_benefit"] / n_el * 100,
         (n_el - dec["ma17_harm_prob_n_low_benefit"]) / n_el * 100,
         0.0),
        ("MA.17R clinical fractures, point harm\n(+4.6 pp; paired CSH)",
         dec["ma17_harm_n_low_benefit"] / n_el * 100,
         (n_el - dec["ma17_harm_n_low_benefit"]) / n_el * 100,
         0.0),
        ("MA.17R clinical fractures, point harm\n(+4.6 pp; CTS5-CR hybrid sensitivity)",
         dec["cts5_cr_ma17_n_low_benefit"] / n_el * 100,
         (n_el - dec["cts5_cr_ma17_n_low_benefit"]) / n_el * 100,
         0.0),
    ]
    yc = np.arange(len(scenarios))[::-1]
    for yi, (lbl, p_low, p_mid, p_hi) in zip(yc, scenarios):
        ax_c.barh(yi, p_low, height=0.58, color=C_DTH)
        ax_c.barh(yi, p_mid, left=p_low, height=0.58, color="#D5DCE4", edgecolor="#555555", lw=0.4)
        ax_c.barh(yi, p_hi, left=p_low + p_mid, height=0.58, color=C_REC)
        if p_low >= 8:
            ax_c.text(p_low / 2, yi, f"{p_low:.1f}%", ha="center", va="center", fontsize=7.2, color="#FFFFFF", fontweight="bold")
        if p_mid >= 8:
            ax_c.text(p_low + p_mid / 2, yi, f"{p_mid:.1f}%", ha="center", va="center", fontsize=7.2, color="#000000", fontweight="bold")
        if p_hi >= 2:
            ax_c.text(101.2, yi, f"{p_hi:.1f}%", ha="left", va="center", fontsize=6.8, color=C_REC, fontweight="bold")
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([s[0] for s in scenarios], fontsize=6.9)
    ax_c.set_xlim(0, 108)
    ax_c.set_xlabel("Proportion of eligible survivors (%, n = 2,126)")
    add_panel_title(ax_c, "C", "Exploratory threshold classification across trial fracture-harm assumptions")
    style_ax(ax_c)
    gs.update(left=0.11, right=0.96, top=0.93, bottom=0.15)
    pos_c = ax_c.get_position()
    ax_c.set_position([0.33, pos_c.y0, 0.62, pos_c.height])
    from matplotlib.patches import Patch
    c_handles = [
        Patch(facecolor=C_DTH, label="P(ARR > fracture excess) <10%"),
        Patch(facecolor="#D5DCE4", edgecolor="#555555", lw=0.4, label="10%–90% (uncertain)"),
        Patch(facecolor=C_REC, label="P(ARR > fracture excess) >90%"),
    ]
    fig.legend(handles=c_handles, frameon=False, fontsize=6.8, loc="lower center", ncol=3, bbox_to_anchor=(0.51, 0.015))
    save_and_render(fig, "Figure_4")


def fig5(m):
    fig = plt.figure(figsize=(W, 92 * MM))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.02, 1.05], wspace=0.68, left=0.10, right=0.97, top=0.86, bottom=0.17)

    # Panel A: Follow-up support matrix (n_risk / total n)
    ax_a = fig.add_subplot(gs[0, 0])
    rows = m["followup_support"]
    nodes = ["N0", "N1", "N2plus"]
    node_lab = ["N0", "N1\n(1–3 nodes)", "N2+\n(≥4 nodes)"]
    mat = np.zeros((len(AGES), len(nodes)))
    ann = [["" for _ in nodes] for _ in AGES]
    for r in rows:
        i = AGES.index(r["age_grp"])
        j = nodes.index(r["nodal"])
        mat[i, j] = r["n_risk_at_5y"]
        if r["supported_5y"]:
            ann[i][j] = f"{r['n_risk_at_5y']} / {r['n']}"
        else:
            extra = f"*\n(max {r['max_followup']:.2f} yr)" if r["n_risk_at_5y"] == 0 else "*"
            ann[i][j] = f"{r['n_risk_at_5y']} / {r['n']}{extra}"
    im = ax_a.imshow(mat, cmap="Blues", vmin=0, vmax=65, aspect="auto")
    ax_a.set_xticks(range(3))
    ax_a.set_xticklabels(node_lab, fontsize=7.5)
    ax_a.set_yticks(range(4))
    ax_a.set_yticklabels([f"{AGE_LAB[a]} yr" for a in AGES], fontsize=7.5)
    ax_a.set_xlabel("Pathologic nodal status")
    ax_a.set_ylabel("Age at diagnosis")
    for i in range(4):
        for j in range(3):
            tone = "#FFFFFF" if mat[i, j] >= 44 else "#000000"
            ax_a.text(j, i, ann[i][j], ha="center", va="center", fontsize=6.8, color=tone, fontweight="bold" if mat[i, j] < 10 else "normal")
    add_panel_title(ax_a, "A", "SCAN-B distant recurrence (at risk at 5 yr / N)")
    ax_a.grid(False)
    for sp in ax_a.spines.values():
        sp.set_visible(True)
        sp.set_color("#000000")
        sp.set_linewidth(0.7)
    ax_a.tick_params(length=0)
    cbar = fig.colorbar(im, ax=ax_a, fraction=0.055, pad=0.025)
    cbar.ax.tick_params(labelsize=6.6, width=0.5, length=2)
    cbar.outline.set_linewidth(0.5)
    cbar.set_label("At risk at 5 yr", fontsize=7.0, labelpad=2)

    # Panel B: Illustrative WHO 2023 6-country crossover ages across N0 / N1 / N2+
    ax_b = fig.add_subplot(gs[0, 1])
    countries = ["CHN", "USA", "GBR", "CAN", "SWE", "JPN"]
    names = {"CHN": "China", "USA": "United States", "GBR": "United Kingdom", "CAN": "Canada", "SWE": "Sweden", "JPN": "Japan"}
    who = m["who_2023_lifetable_transport"]["countries"]
    yb = np.arange(len(countries))
    n0_v = [who[c]["inversion_age_5to10y"]["N0"] for c in countries]
    n1_v = [who[c]["inversion_age_5to10y"]["N1_1to3"] for c in countries]
    n2_v = [who[c]["inversion_age_5to10y"]["N2plus_4plus"] for c in countries]

    for yi, a0, a2 in zip(yb, n0_v, n2_v):
        ax_b.plot([a0, a2], [yi, yi], color="#A0AEC0", lw=1.4, zorder=1)
    ax_b.scatter(n0_v, yb, color=C_DTH, s=34, zorder=3, label="N0 (node-negative)")
    ax_b.scatter(n1_v, yb + 0.25, color=C_AMBER, marker="s", s=26, zorder=3, label="N1 (1–3 nodes)")
    ax_b.scatter(n2_v, yb, color=C_REC, marker="^", s=34, zorder=3, label="N2+ (≥4 nodes)")
    for yi, a0, a2 in zip(yb, n0_v, n2_v):
        ax_b.annotate(f"{a0:.1f}", (a0, yi), xytext=(-5.5, 0), textcoords="offset points", ha="right", va="center", fontsize=6.6, color=C_DTH)
        ax_b.annotate(f"{a2:.1f}", (a2, yi), xytext=(5.5, 0), textcoords="offset points", ha="left", va="center", fontsize=6.6, color=C_REC)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([names[c] for c in countries], fontsize=7.5)
    ax_b.set_xlim(58.5, 78.6)
    ax_b.set_ylim(-0.55, 5.55)
    ax_b.set_xlabel("All-cause mortality crossover age (5–10 yr)")
    add_panel_title(ax_b, "B", "WHO 2023 all-cause life-table benchmark")
    ax_b.legend(frameon=False, fontsize=6.4, loc="upper left", bbox_to_anchor=(0.0, 1.00))
    style_ax(ax_b)

    save_and_render(fig, "Figure_5")


def fig_s1(m, cif_df):
    fig = plt.figure(figsize=(W, 102 * MM))
    gs = gridspec.GridSpec(2, 1, height_ratios=[3.2, 1.08], hspace=0.36, left=0.14, right=0.96, top=0.88, bottom=0.05)
    ax = fig.add_subplot(gs[0, 0])
    sub = cif_df[(cif_df.cohort == "SCANB") & (cif_df.endpoint == "DRFI")]
    for age in AGES:
        g = sub[sub.group == age].sort_values("time")
        ax.plot(g.time, g.cif1 * 100, color=AGE_COLOR[age], lw=1.6, ls="-")
        ax.plot(g.time, g.cif2 * 100, color=AGE_COLOR[age], lw=1.4, ls="--")
    s_dr_old = m["cif_audits"]["scanb_drfi_5y"]["by_age"][">75"]
    ax.annotate(f">75 yr death: {s_dr_old['cif2']*100:.1f}%", xy=(4.95, s_dr_old["cif2"]*100),
                xytext=(3.20, 38.0), fontsize=7.0, fontweight="bold", color=AGE_COLOR[">75"],
                arrowprops=dict(arrowstyle="-", color=AGE_COLOR[">75"], lw=0.65))
    ax.annotate(f">75 yr distant rec: {s_dr_old['cif1']*100:.1f}%", xy=(4.95, s_dr_old["cif1"]*100),
                xytext=(3.45, 13.5), fontsize=6.8, color=AGE_COLOR[">75"],
                arrowprops=dict(arrowstyle="-", color=AGE_COLOR[">75"], lw=0.65))
    ax.set_xlim(0, 5.0)
    ax.set_ylim(0, 44)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xlabel("Years after 5-year landmark")
    ax.set_ylabel("Cumulative incidence (%)")
    add_panel_title(ax, "S1", "SCAN-B (n = 2,764): 5-year post-landmark distant recurrence vs competing death")
    handles = [plt.Line2D([0], [0], color=AGE_COLOR[a], lw=1.7, label=f"{AGE_LAB[a]} yr") for a in AGES]
    handles += [
        plt.Line2D([0], [0], color="#000000", lw=1.6, ls="-", label="Distant recurrence"),
        plt.Line2D([0], [0], color="#000000", lw=1.4, ls="--", label="Competing death"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=7.0, ncol=3, loc="upper left")
    style_ax(ax)
    ax_tbl = fig.add_subplot(gs[1, 0])
    add_risk_table(ax_tbl, sub, [0, 1, 2, 3, 4, 5], 5.0, lbl_offset=-0.12)
    save_and_render(fig, "Figure_S1", supplement=True)


def fig_s2(m):
    fig, axes = plt.subplots(1, 2, figsize=(W, 86 * MM))
    # Panel A: Mature 2010-2013 SCAN-B sensitivity
    ax = axes[0]
    mat = m["sensitivity_mature_2010_2013"]["by_age"]
    x = np.arange(len(AGES))
    w = 0.35
    rec = [mat[a]["cif1"] * 100 for a in AGES]
    dth = [mat[a]["cif2"] * 100 for a in AGES]
    ax.bar(x - w / 2, rec, w, color=C_REC, label="Any recurrence")
    ax.bar(x + w / 2, dth, w, color=C_DTH, label="Competing death")
    for i in range(len(AGES)):
        ax.text(x[i] - w / 2, rec[i] + 0.8, f"{rec[i]:.1f}%", ha="center", va="bottom", fontsize=6.6, color=C_REC)
        ax.text(x[i] + w / 2, dth[i] + 0.8, f"{dth[i]:.1f}%", ha="center", va="bottom", fontsize=6.6, color=C_DTH, fontweight="bold" if i == 3 else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{AGE_LAB[a]}\n(n={mat[a]['n']})" for a in AGES])
    ax.set_ylim(0, 44)
    ax.set_xlabel("Age at diagnosis (years)")
    ax.set_ylabel("5-year cumulative incidence (%)")
    add_panel_title(ax, "A", "SCAN-B mature 2010–2013 cohort (n = 1,646)")
    ax.legend(frameon=False, fontsize=7.0, loc="upper left")
    style_ax(ax)

    # Panel B: WHO 2019 vs 2023 sensitivity
    ax = axes[1]
    countries = ["CHN", "USA", "GBR", "CAN", "SWE", "JPN"]
    names = {"CHN": "China", "USA": "United States", "GBR": "United Kingdom", "CAN": "Canada", "SWE": "Sweden", "JPN": "Japan"}
    who = m["who_2023_lifetable_transport"]["countries"]
    yb = np.arange(len(countries))
    v23 = [who[c]["inversion_age_5to10y"]["N0"] for c in countries]
    v19 = [who[c]["inversion_age_5to10y_2019"]["N0"] for c in countries]
    ax.scatter(v19, yb + 0.12, color=C_SLATE, marker="o", s=30, label="WHO 2019 (pre-pandemic)")
    ax.scatter(v23, yb - 0.12, color=C_DTH, marker="D", s=30, label="WHO 2023")
    for yi, a23 in zip(yb, v23):
        ax.text(a23 + 0.28, yi - 0.12, f"{a23:.1f}", ha="left", va="center", fontsize=6.6, color=C_DTH)
    ax.set_yticks(yb)
    ax.set_yticklabels([names[c] for c in countries], fontsize=7.5)
    ax.set_xlim(60.5, 72.0)
    ax.set_xlabel("Node-negative 5-to-10-yr all-cause crossover age (yr)")
    add_panel_title(ax, "B", "WHO 2019 vs 2023 life-table stability")
    ax.legend(frameon=False, fontsize=6.8, loc="lower right")
    style_ax(ax)

    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.17, top=0.86, wspace=0.38)
    save_and_render(fig, "Figure_S2", supplement=True)


def main():
    m, cif_df, spline_df = load_all()
    fig1(m, cif_df, spline_df)
    fig2(m)
    fig3(m)
    fig4(m)
    fig5(m)
    fig_s1(m, cif_df)
    fig_s2(m)


if __name__ == "__main__":
    main()
