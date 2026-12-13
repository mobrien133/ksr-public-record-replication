#!/usr/bin/env python3
"""
ksr_02_panel.py  —  KSR (2007) diagnostics + two-clock panel build (Phase 2, rev B)
===================================================================================

PURPOSE
    Turn ksr_app_level.csv (Phase 1) into the two panels the KSR test needs.
    Contract framing predicts an asymmetry the two clocks are built to expose:
      DEMAND clock (falsification): filings by tech_area x entity x FILING-quarter.
        KSR is a court act -> filings should NOT diverge by exposure after 2007Q2.
      EXAM clock (manipulation check / cost of performance): allowance rate, OA
        rounds, pendency by tech_area x EXAMINER-FIRST-ACTION quarter. Examiner
        applied KSR 2007-04-30 -> should bend, hardest in business methods (705),
        least in the unpredictable bio/chem arts.

REV B CHANGES (from the first real diagnostics)
    * EXAM anchor = earliest of (first_oa_date, allowance_date), NOT first_oa_date
      alone -> first-action allowances (grants with no rejection) are no longer
      dropped from the allowance rate. Apps with no examiner action at all stay
      demand-only.
    * EXAM window trimmed to [EXAM_FROM, EXAM_TO] = 2004..2015 to drop tiny-n
      stray-date tails seen in the first teaser.
    * --exclude-national-stage robustness switch (national stage ~15%, not a clean
      domestic filing decision).
    * Demand panel carries recession_era (2008Q3..2009Q2) so the estimator can
      fence the crisis window; KSR demand inference is the pre-recession window.
    * Dudas-era agency-wide allowance decline is common across tiers -> differenced
      out by the HIGH-vs-LOW contrast; named here only so the levels are read right.

DESIGN DECISIONS / CONVENTIONS (locked)
    * TECH-AREA MAP editable below: Technology Center off art-unit prefix, business
      methods carved out by USPC 705 / G06Q, bio/chem (16xx/17xx) the LOW control.
    * EXPOSURE tier (HIGH biz-meth / LOW bio-chem / MED rest) keys the headline DiD.
    * Allowance rate = granted/(granted+abandoned), app-level, clean Phase-1 flags.
    * House style: locked docstring, auto-locate, vectorized, results to text+CSV,
      --diagnose-only stop, read-only on input.

USAGE
    python ksr_02_panel.py --diagnose-only
    python ksr_02_panel.py
    python ksr_02_panel.py --exclude-national-stage
"""

import os
import argparse
import numpy as np
import pandas as pd

IN_CSV     = "ksr_app_level.csv"
DEMAND_CSV = "ksr_demand_panel.csv"
EXAM_CSV   = "ksr_exam_panel.csv"
DIAG_TXT   = "ksr_panel_diagnostics.txt"
KSR_Q      = "2007Q2"
BILSKI_Q   = "2008Q4"
REC_FROM, REC_TO = "2008Q3", "2009Q2"      # recession fence (demand clock)
EXAM_FROM, EXAM_TO = 2004, 2015            # trim stray-date tails

USECOLS = ["app_number", "filing_year", "filing_quarter", "uspc_class",
           "is_business_method", "small_entity", "art_unit", "national_stage",
           "granted", "abandoned", "first_oa_date", "allowance_date",
           "n_office_actions", "n_rce", "pendency_days"]

# ============================ EDITABLE TECH-AREA MAP =========================
TC_MAP = {
    "16": ("Bio_OrganicChem",       "LOW"),
    "17": ("Chem_Materials",        "LOW"),
    "21": ("Computer_Arch_SW",      "MED"),
    "24": ("Networks_Security",     "MED"),
    "26": ("Communications",        "MED"),
    "28": ("Semiconductor_Elec",    "MED"),
    "36": ("Transport_Construct_Commerce", "MED"),
    "37": ("Mechanical_Medical",    "MED"),
}
BM_AREA, BM_TIER = "BusinessMethods", "HIGH"
DEFAULT_AREA, DEFAULT_TIER = "Other_Unclassified", "MED"
# ============================================================================


def qkey(q):
    if not isinstance(q, str) or "Q" not in q:
        return -1
    y, k = q.split("Q")
    return int(y) * 10 + int(k)


def to_quarter(dates):
    """Series of ISO date strings -> 'YYYYQn' (or '')."""
    s = dates.fillna("").astype("string")
    yr = s.str[:4]
    mo = pd.to_numeric(s.str[5:7], errors="coerce")
    q = ((mo - 1) // 3 + 1).astype("Int64").astype("string")
    out = yr + "Q" + q
    return out.where(s.str.len() >= 10, "")


def earliest_date(df, cols):
    sent = "9999-99-99"
    sub = df[cols].fillna("").astype("string")
    mask = sub.apply(lambda c: c.str.len() >= 10)
    sub = sub.where(mask, sent)
    m = sub.min(axis=1)
    return m.where(m != sent, "")


def assign_area(df):
    au2 = df["art_unit"].astype("string").str.replace(r"\D", "", regex=True).str[:2]
    area = au2.map(lambda x: TC_MAP.get(x, (DEFAULT_AREA, DEFAULT_TIER))[0])
    tier = au2.map(lambda x: TC_MAP.get(x, (DEFAULT_AREA, DEFAULT_TIER))[1])
    bm = df["is_business_method"].fillna(0).astype(int) == 1
    df["tech_area"] = area.mask(bm, BM_AREA).astype("category")
    df["exposure"] = pd.Categorical(tier.mask(bm, BM_TIER),
                                    categories=["LOW", "MED", "HIGH"], ordered=True)
    return df


def diagnostics(df, out):
    def w(s=""):
        print(s); out.append(s)
    n = len(df)
    w("KSR PHASE 2 DIAGNOSTICS (rev B)"); w("=" * 60)
    w(f"rows: {n:,}")
    w("\nfiling_year:")
    for y, c in df["filing_year"].value_counts().sort_index().items():
        w(f"   {y}: {c:,}")
    blank = (df["uspc_class"].astype("string").str.len().fillna(0) == 0).mean()
    w(f"\nuspc_class blank: {100*blank:.1f}%")
    w(f"business-method (705/G06Q): {int(df['is_business_method'].sum()):,} "
      f"({100*df['is_business_method'].mean():.2f}%)")
    w(f"small_entity: {100*df['small_entity'].mean():.1f}%   "
      f"national_stage: {100*df['national_stage'].mean():.1f}%")
    g, a = df['granted'].mean(), df['abandoned'].mean()
    w(f"disposition: granted {100*g:.1f}%  abandoned {100*a:.1f}%  "
      f"neither {100*(1-g-a):.1f}%")
    foa = df['first_oa_date'].astype('string').str.len().fillna(0) > 0
    anc = df['exam_anchor'].str.len() > 0
    w(f"first_oa_date present: {100*foa.mean():.1f}%   "
      f"exam-anchor present (OA or allowance): {100*anc.mean():.1f}%")
    w(f"mean OA rounds: {df['n_office_actions'].mean():.2f}   "
      f"mean RCEs: {df['n_rce'].mean():.2f}   "
      f"median pendency: {pd.to_numeric(df['pendency_days'], errors='coerce').median():.0f} d")
    w("\narea x exposure:")
    for (t, ar), c in df.groupby(["exposure", "tech_area"], observed=True).size().items():
        w(f"   [{t}] {ar}: {c:,}")
    return anc


def teaser(df, anc, out):
    def w(s=""):
        print(s); out.append(s)
    w("\n" + "=" * 60); w("DESCRIPTIVE TEASER"); w("=" * 60)
    ex = df[anc].copy()
    ex["ay"] = ex["exam_anchor"].str[:4].astype(int)
    ex = ex[(ex["ay"] >= EXAM_FROM) & (ex["ay"] <= EXAM_TO)]
    res = ex[(ex["granted"] == 1) | (ex["abandoned"] == 1)]
    w("\nAllowance rate by exposure x examiner-first-action year:")
    piv = (res.groupby(["ay", "exposure"], observed=True)["granted"]
           .mean().mul(100).round(1).unstack("exposure"))
    w(piv.to_string())
    w("  HIGH-LOW: " + ", ".join(
        f"{int(y)}:{(piv.loc[y,'HIGH']-piv.loc[y,'LOW']):+.1f}"
        for y in piv.index if not pd.isna(piv.loc[y].get('HIGH')) and not pd.isna(piv.loc[y].get('LOW'))))
    w("  (KSR 2007; In re Bilski 2008Q4 -> 2007Q2..2008Q3 is the clean KSR-only band)")
    w("\nFilings by exposure x filing year:")
    fil = df.groupby(["filing_year", "exposure"], observed=True).size().unstack("exposure")
    w(fil.to_string())
    w("  (recession 2008Q3..2009Q2 hits the cyclical HIGH art; read KSR pre-crisis)")


def build_panels(df, anc):
    dem = (df.groupby(["tech_area", "exposure", "small_entity", "filing_quarter"],
                      observed=True).size().rename("n_filings").reset_index())
    dem["qkey"] = dem["filing_quarter"].map(qkey)
    dem["post_ksr"] = (dem["qkey"] >= qkey(KSR_Q)).astype(int)
    dem["recession_era"] = ((dem["qkey"] >= qkey(REC_FROM)) &
                            (dem["qkey"] <= qkey(REC_TO))).astype(int)
    dem = dem[dem["qkey"] > 0].sort_values(["tech_area", "small_entity", "qkey"])
    dem.to_csv(DEMAND_CSV, index=False)

    ex = df[anc].copy()
    ex["aq"] = to_quarter(ex["exam_anchor"])
    ex["ay"] = ex["exam_anchor"].str[:4].astype(int)
    ex = ex[(ex["ay"] >= EXAM_FROM) & (ex["ay"] <= EXAM_TO)]
    res = ex[(ex["granted"] == 1) | (ex["abandoned"] == 1)]
    g = res.groupby(["tech_area", "exposure", "aq"], observed=True)
    exam = g.agg(n=("granted", "size"), n_granted=("granted", "sum"),
                 allowance_rate=("granted", "mean"),
                 mean_oa_rounds=("n_office_actions", "mean"),
                 mean_pendency=("pendency_days",
                                lambda s: pd.to_numeric(s, errors="coerce").mean())
                 ).reset_index().rename(columns={"aq": "anchor_quarter"})
    exam["qkey"] = exam["anchor_quarter"].map(qkey)
    exam["post_ksr"] = (exam["qkey"] >= qkey(KSR_Q)).astype(int)
    exam["bilski_era"] = (exam["qkey"] >= qkey(BILSKI_Q)).astype(int)
    exam = exam[exam["qkey"] > 0].sort_values(["tech_area", "qkey"])
    exam.to_csv(EXAM_CSV, index=False)
    return dem, exam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diagnose-only", action="store_true")
    ap.add_argument("--exclude-national-stage", action="store_true")
    ap.add_argument("--in-csv", default=IN_CSV)
    args = ap.parse_args()
    if not os.path.exists(args.in_csv):
        raise SystemExit(f"input not found: {args.in_csv}")

    print(f"[load] {args.in_csv} ...")
    df = pd.read_csv(args.in_csv, usecols=USECOLS,
                     dtype={"uspc_class": "string", "art_unit": "string",
                            "first_oa_date": "string", "allowance_date": "string",
                            "filing_quarter": "string"})
    for c in ("is_business_method", "small_entity", "national_stage",
              "granted", "abandoned", "n_office_actions", "n_rce", "filing_year"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    if args.exclude_national_stage:
        df = df[df["national_stage"] == 0].copy()
        print(f"[filter] national stage excluded -> {len(df):,} rows")
    df["exam_anchor"] = earliest_date(df, ["first_oa_date", "allowance_date"])
    df = assign_area(df)

    out = []
    anc = diagnostics(df, out)
    teaser(df, anc, out)
    with open(DIAG_TXT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    print(f"\n[diag] -> {DIAG_TXT}")
    if args.diagnose_only:
        return
    dem, exam = build_panels(df, anc)
    print(f"[panel] demand -> {DEMAND_CSV} ({len(dem):,} cells)")
    print(f"[panel] exam   -> {EXAM_CSV} ({len(exam):,} cells)")


if __name__ == "__main__":
    main()