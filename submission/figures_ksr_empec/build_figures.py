"""build_figures.py  Figs. 1 to 6 of the Empirical Economics manuscript, from files of record only.

Same drawing code as submission/figures_ksr_jlea/build_figures.py. Changes: files are named
Fig1 to Fig6 in the order the article cites them (the simulation, JLEA Figure 6, is Fig. 1;
JLEA Figures 1 to 5 are Figs. 2 to 6), and two-panel figures letter their panels a and b.

Inputs (repository): KSR/_records/levels_by_tc.csv, levels_gap.csv, horizon_exposure.csv;
  KSR/published/uspto_par_table1.csv; KSR/_datescan and KSR/_datescan_full
  (eventstudy_*.csv, datescan_*.csv); KSR/ksr_breakdown_bisect_evals.csv.
Outputs: Fig1 to Fig6 as 300-dpi PNG and vector PDF, beside this script.
Colors: blue for the more exposed arts, orange for the less exposed arts, checked with the
  palette validator; identity is also carried by line style and direct labels, because the
  orange is below 3:1 contrast on white.
Run from the repository folder:  python submission\\figures_ksr_empec\\build_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
K = os.path.join(ROOT, "KSR")
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "lines.linewidth": 2.0, "figure.dpi": 100, "savefig.dpi": 300})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, "%s.%s" % (name, ext)), bbox_inches="tight")
    plt.close(fig)


def halves_x(h):
    return np.array([int(s[:4]) + (0.0 if s.endswith("H1") else 0.5) + 0.25 for s in h])


def fig1():
    lv = pd.read_csv(os.path.join(K, "_records", "levels_by_tc.csv"))
    gp = pd.read_csv(os.path.join(K, "_records", "levels_gap.csv"))
    x = halves_x(lv["half"])
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.5, 5.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.12})
    a.plot(x, 100 * lv["allow_treated"], color=BLUE, marker="o", ms=3.5)
    a.plot(x, 100 * lv["allow_control"], color=ORANGE, marker="s", ms=3.5, ls=(0, (5, 2)))
    a.text(x[-1] + 0.1, 100 * lv["allow_treated"].iloc[-1], "More exposed arts\n(TC 3600, 3700)", color=INK, va="center", fontsize=8)
    a.text(x[-1] + 0.1, 100 * lv["allow_control"].iloc[-1], "Less exposed arts\n(TC 1600, 1700)", color=INK, va="center", fontsize=8)
    a.set_ylabel("Granted, percent of disposed")
    a.set_ylim(48, 82)
    b.plot(x, 100 * gp["all"], color=INK, marker="o", ms=3.5)
    b.set_ylabel("Gap, points")
    b.set_ylim(4, 14)
    b.set_xlabel("Half-year of filing")
    b.set_xticks(range(2001, 2011))
    b.set_xlim(2000.9, 2012.7)
    for ax in (a, b):
        ax.axvspan(2002.25, 2010.5, color="#f3f3f3", zorder=0)
    a.text(2002.35, 80.3, "Window of the standard design", color=MUTED, fontsize=7.5, va="top")
    save(fig, "Fig2")


def es(folder, g):
    d = pd.read_csv(os.path.join(K, folder, "eventstudy_%s.csv" % g))
    d = d[d["outcome"] == "allowance_rate"].sort_values("k")
    return d


def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.3), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, g, title in zip(axes, ["uspc_class", "art_unit"], ["a  Clustered on class", "b  Clustered on art unit"]):
        full, trim = es("_datescan_full", g), es("_datescan", g)
        xf = 2007.75 + full["k"] / 4.0 + 0.125
        ax.fill_between(xf, 100 * (full["coef"] - 1.96 * full["se"]), 100 * (full["coef"] + 1.96 * full["se"]), color=BLUE, alpha=0.15, lw=0)
        ax.plot(xf, 100 * full["coef"], color=BLUE, marker="o", ms=2.5, lw=1.6, label="Lead window from 2001Q1")
        xt = 2007.75 + trim["k"] / 4.0 + 0.125
        ax.plot(xt, 100 * trim["coef"], color=INK, lw=1.2, ls=(0, (4, 2)), label="Lead window from 2002Q2")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvline(2003.875, color=MUTED, lw=0.8, ls=":")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Quarter of filing")
        ax.set_xticks(range(2001, 2011, 2))
    axes[0].set_ylabel("Coefficient, percentage points")
    axes[0].text(2004.0, 4.1, "Reference cohort", color=MUTED, fontsize=7, va="top")
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(0.0, 0.0))
    save(fig, "Fig3")


def fig3():
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.3), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, g, title in zip(axes, ["uspc_class", "art_unit"], ["a  Clustered on class", "b  Clustered on art unit"]):
        for folder, color, ls, lab in [("_datescan", INK, (0, (4, 2)), "Lead window from 2002Q2"), ("_datescan_full", BLUE, "-", "Lead window from 2001Q1")]:
            d = pd.read_csv(os.path.join(K, folder, "datescan_%s.csv" % g))
            d = d[(d["outcome"] == "allowance_rate") & (d["variant"] == "single schedule")]
            x = pd.to_datetime(d["date"])
            xx = x.dt.year + (x.dt.month - 1) / 12.0
            ax.plot(xx, d["dQ"], color=color, ls=ls, lw=1.8, label=lab)
        ax.axhline(st.f.ppf(0.95, 1, 429 if g == "uspc_class" else 304), color=MUTED, lw=0.8)
        for dd, lab in [(2006 + 5.8 / 12, "Certiorari"), (2007 + 4 / 12, "Decision"), (2007 + 9.3 / 12, "Guidelines")]:
            ax.axvline(dd, color=MUTED, lw=0.8, ls=":")
            ax.text(dd, 43.5, lab, rotation=90, fontsize=7, color=MUTED, va="top", ha="right")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Candidate date")
        ax.set_xticks(range(2004, 2010))
        ax.set_ylim(0, 44)
    axes[0].set_ylabel("Fit criterion above its minimum")
    axes[0].text(2004.0, 4.5, "Nominal\n95 percent\nthreshold", color=MUTED, fontsize=7, ha="left", va="bottom")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    save(fig, "Fig4")


def fig4():
    ev = pd.read_csv(os.path.join(K, "ksr_breakdown_bisect_evals.csv"))
    bd = pd.read_csv(os.path.join(K, "ksr_breakdown_bisect.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, stub, title in zip(axes, ["cohorth_class_allowance_rate", "cohorth_artunit_allowance_rate"], ["a  Clustered on class", "b  Clustered on art unit"]):
        for variant, color, ls, lab in [("datescan", INK, (0, (4, 2)), "Lead window from 2002Q2"), ("datescanfull", BLUE, "-", "Lead window from 2001Q1")]:
            d = ev[(ev["variant"] == variant) & (ev["stub"] == stub) & (ev["target"] == "paper")][["Mbar", "lb", "ub"]]
            r1 = bd[(bd["variant"] == variant) & (bd["stub"] == stub) & (bd["target"] == "paper")].iloc[0]
            d = pd.concat([d, pd.DataFrame({"Mbar": [1.0], "lb": [float(r1["lb_Mbar1"])], "ub": [float(r1["ub_Mbar1"])]})]).sort_values("Mbar")
            ax.plot(d["Mbar"], 100 * d["ub"], color=color, ls=ls, lw=1.8, label=lab)
            ax.plot(d["Mbar"], 100 * d["lb"], color=color, ls=ls, lw=1.8)
            b = float(bd[(bd["variant"] == variant) & (bd["stub"] == stub) & (bd["target"] == "paper")]["breakdown"].iloc[0])
            ax.plot([b], [0], marker="o", ms=5, color=color, mec="white", mew=1.2, zorder=5)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Violation allowed, as a multiple of the\nlargest pre-period step")
        ax.set_xlim(0, 1.02)
    axes[0].set_ylabel("Robust 95 percent interval,\npercentage points")
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    axes[1].text(0.98, -47, "Dots mark the breakdown value", color=MUTED, fontsize=7, ha="right")
    save(fig, "Fig5")


def fig5():
    lv = pd.read_csv(os.path.join(K, "_records", "levels_by_tc.csv")).set_index("half")
    ex = pd.read_csv(os.path.join(K, "_records", "horizon_exposure.csv")).set_index("half")
    hs = [h for h in lv.index if h <= "2006H2"]
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for acol, ecol, color, mk, ls, lab in [("allow_treated", "more_after_decision", BLUE, "o", "-", "More exposed arts"),
                                           ("allow_control", "less_after_decision", ORANGE, "s", (0, (5, 2)), "Less exposed arts")]:
        x, y = 100 * ex.loc[hs, ecol], 100 * lv.loc[hs, acol]
        ax.plot(x, y, color=color, marker=mk, ms=4.5, ls=ls)
        ax.text(x.iloc[-1] + 2, y.iloc[-1], lab, color=INK, va="center", fontsize=8)
        for h, dy in (("2001H1", 1.6), ("2003H2", 1.6), ("2005H1", 1.6)):
            ax.annotate(h, (x[h], y[h]), xytext=(5, 6), textcoords="offset points",
                        ha="left", fontsize=7, color=MUTED)
    ax.set_xlabel("Share of the filing cohort disposed after April 30, 2007, percent")
    ax.set_ylabel("Granted, percent of disposed")
    ax.set_xlim(-3, 128)
    ax.set_xticks(range(0, 101, 20))
    ax.set_ylim(48, 82)
    save(fig, "Fig6")


def fig6():
    d = pd.read_csv(os.path.join(K, "_records", "simulation.csv"))
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.5, 5.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    a.plot(d["date"], 100 * d["more_exposed"], color=BLUE, ls="-")
    a.plot(d["date"], 100 * d["less_exposed"], color=ORANGE, ls=(0, (5, 2)))
    a.text(d["date"].iloc[-1] + 0.15, 100 * d["more_exposed"].iloc[-1], "Shorter lag", color=INK, va="center", fontsize=8)
    a.text(d["date"].iloc[-1] + 0.15, 100 * d["less_exposed"].iloc[-1], "Longer lag", color=INK, va="center", fontsize=8)
    a.set_ylabel("Simulated grant rate, percent")
    b.plot(d["date"], 100 * d["gap"], color=INK)
    b.axhline(8.0, color=MUTED, lw=0.8, ls=":")
    b.text(2001.2, 8.15, "Gap at every date of disposition", color=MUTED, fontsize=7, va="bottom")
    b.set_ylabel("Gap, points")
    b.set_xlabel("Filing quarter")
    for ax in (a, b):
        ax.axvspan(2002.25, 2010.5, color="0.93", zorder=0)
        ax.set_xlim(2001, 2012.2)
    save(fig, "Fig1")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6()
    print("wrote Fig1 to Fig6 (png, pdf) in " + HERE)
