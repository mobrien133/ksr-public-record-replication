#!/usr/bin/env python3
"""
ksr_03_estimate.py  —  KSR (2007) event-study estimation (Phase 3)
==================================================================

PURPOSE
    Estimate the two-clock KSR test directly off ksr_app_level.csv. The first
    real teaser showed the dramatic business-method allowance drop is the worst-
    confounded art (TC-3600 second-pair review, the In re Comiskey/Nuijten/Bilski
    101 ramp all hit 705 in 2006-2008 and are NOT KSR). So the CLEAN KSR headline
    is the predictable combination arts (MED) vs the unpredictable bio/chem arts
    (LOW), neither touched by that policy; business methods are a confounded,
    Bilski-fenced SECONDARY reported with appropriate caution (705 is ~one class,
    so it is clustered on art unit, not class).

WHAT IT ESTIMATES
    EXAM clock (manipulation check / cost of performance), cells = group x
      examiner-first-action quarter, weighted by cell n, clustered on group:
        - allowance_rate            (WLS feols; pp effect on grant probability)
        - mean_oa_rounds            (WLS feols; "harder")
        - mean_log_pendency         (WLS feols; "slower")
      timed on the examiner clock because KSR moved examiner behavior on
      2007-04-30; event time in years, ref = 2006 (last full pre-KSR year);
      pooled split into the clean KSR band (2007Q2..2008Q3) and post-Bilski.
    DEMAND clock (falsification), cells = group x filing quarter:
        - n_filings                 (fepois / PPML)
      pre-recession KSR band vs recession vs post; predicted ~flat across
      exposure, since a court act should not move the filing decision.

    Two contrasts:
      [headline] predictable (MED) vs unpredictable (LOW), grouped/clustered on
                 uspc_class (many classes both sides -> valid CRV).
      [secondary] business methods (HIGH) vs unpredictable (LOW), grouped/
                 clustered on art_unit (705 ~ one class; art units give clusters),
                 with the post-2008Q4 Bilski window fenced.

DESIGN DECISIONS / CONVENTIONS (locked)
    * group_tier = modal exposure within the grouping unit; USPC 705 forced HIGH.
      Within-group tier purity is reported. Blank-class apps drop from the class
      contrast (they are mostly never-examined early abandonments).
    * Single common date (2007Q2) + two groups => Sun-Abraham == TWFE, as in
      Essay 3; no staggered-DiD machinery needed.
    * Headline CIs come from these PPML/WLS fits; event-study coef+se are written
      per outcome to *_eventstudy.csv for Rambachan-Roth HonestDiD in RStudio.
    * House style: locked docstring, auto-locate, results to text+CSV, read-only
      on input. pyfixest 0.50.1.

USAGE
    python ksr_03_estimate.py
    python ksr_03_estimate.py --exclude-national-stage
"""

import os
import re
import argparse
import numpy as np
import pandas as pd
import pyfixest as pf

IN_CSV   = "ksr_app_level.csv"
RES_TXT  = "ksr_phase3_results.txt"
KSR_Q    = "2007Q2"
CERT_Q   = "2006Q3"          # first full quarter after cert grant (June 26, 2006)
DECISION_Q   = "2007Q2"      # KSR decided Apr 30, 2007 (550 U.S. 398)
GUIDE2007_Q  = "2007Q4"      # initial agency guidance, 72 FR 57526 (Oct 10, 2007)
UPDATE2010_Q = "2010Q3"      # agency update, 75 FR 53643 (Sept 1, 2010)
UPDATE2024_Q = "2024Q1"      # agency update, 89 FR 14449 (Feb 27, 2024) — needs recent data
REF_YEAR = 2006
EXAM_FROM, EXAM_TO = 2003, 2025   # examinations present through the 2026 pull (disposition censored late)
DEM_FROM, DEM_TO   = 2001, 2023   # filings reliable only to ~2023: pre-grant publication lag (~18mo) undercounts 2024+

USECOLS = ["filing_year", "filing_quarter", "uspc_class", "is_business_method",
           "small_entity", "art_unit", "national_stage", "granted", "abandoned",
           "first_oa_date", "allowance_date", "n_office_actions", "pendency_days"]

TC_MAP = {"16": "LOW", "17": "LOW", "21": "MED", "24": "MED", "26": "MED",
          "28": "MED", "36": "MED", "37": "MED"}


def qkey(q):
    if not isinstance(q, str) or "Q" not in q:
        return -1
    y, k = q.split("Q"); return int(y) * 10 + int(k)


def to_quarter(s):
    s = s.fillna("").astype("string")
    mo = pd.to_numeric(s.str[5:7], errors="coerce")
    q = ((mo - 1) // 3 + 1).astype("Int64").astype("string")
    return (s.str[:4] + "Q" + q).where(s.str.len() >= 10, "")


def earliest(df, cols):
    sent = "9999-99-99"
    sub = df[cols].fillna("").astype("string")
    sub = sub.where(sub.apply(lambda c: c.str.len() >= 10), sent)
    m = sub.min(axis=1)
    return m.where(m != sent, "")


def load(args):
    df = pd.read_csv(args.in_csv, usecols=USECOLS,
                     dtype={"uspc_class": "string", "art_unit": "string",
                            "first_oa_date": "string", "allowance_date": "string",
                            "filing_quarter": "string"})
    for c in ("is_business_method", "small_entity", "national_stage", "granted",
              "abandoned", "n_office_actions", "filing_year"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    if args.exclude_national_stage:
        df = df[df["national_stage"] == 0].copy()
    df["au2"] = df["art_unit"].astype("string").str.replace(r"\D", "", regex=True).str[:2]
    df["tier"] = build_tier(df, getattr(args, "treated_tcs", "ALL"))
    df["exam_anchor"] = earliest(df, ["first_oa_date", "allowance_date"])
    df["anchor_quarter"] = to_quarter(df["exam_anchor"])
    df["anchor_year"] = pd.to_numeric(df["exam_anchor"].str[:4], errors="coerce")
    df["pendency"] = pd.to_numeric(df["pendency_days"], errors="coerce")
    return df


def build_tier(df, treated_tcs):
    """Assign predictability tier. 'ALL' reproduces the headline (every non-bio/chem,
    non-business-method art unit is predictable/MED). A comma list of TC prefixes
    (e.g. '36,37') restricts the predictable/treated set and drops the rest to OTHER,
    so the predictable/unpredictable boundary can be stress-tested."""
    if str(treated_tcs).upper() == "ALL":
        tier = df["au2"].map(TC_MAP).fillna("MED")
    else:
        keep = {t.strip() for t in str(treated_tcs).split(",") if t.strip()}
        tier = pd.Series("OTHER", index=df.index, dtype="object")
        tier[df["au2"].isin({"16", "17"})] = "LOW"
        tier[df["au2"].isin(keep)] = "MED"
    tier = pd.Series(tier, index=df.index, dtype="object")
    tier[df["is_business_method"] == 1] = "HIGH"
    return tier.astype("string")


def group_tier(df, gcol):
    """modal tier per grouping unit; 705 forced HIGH for uspc_class."""
    mode = (df.groupby(gcol, observed=True)["tier"]
            .agg(lambda s: s.value_counts().idxmax()))
    if gcol == "uspc_class" and "705" in mode.index:
        mode.loc["705"] = "HIGH"
    purity = (df.groupby(gcol, observed=True)["tier"]
              .agg(lambda s: s.value_counts(normalize=True).max()).mean())
    return mode, purity


def es_table(model, kind="treated"):
    """pull i(event_year, treated) coef+se into a tidy event-time frame."""
    t = model.tidy().reset_index()
    t = t[t["Coefficient"].astype(str).str.contains(":treated")]
    t["event_year"] = t["Coefficient"].astype(str).str.extract(r"::?(\d{4})").astype(float)
    out = t[["event_year", "Estimate", "Std. Error"]].dropna().sort_values("event_year")
    out.columns = ["event_year", "coef", "se"]
    return out


def export_es(model, stub, break_year=2007):
    """Write betahat (event_year, coef, se, period) and the full sigma vcov
    submatrix over the i(event_year,treated) coefficients, ordered by event year
    — the two inputs HonestDiD needs (sigma off-diagonals included). period splits
    pre/post at break_year so local windows centered on a later event split there."""
    names = list(model._coefnames)
    V = np.asarray(model._vcov)
    co = np.asarray(model.coef().values)
    idx = sorted((int(re.search(r"(\d{4})", nm).group(1)), i)
                 for i, nm in enumerate(names) if ":treated" in nm)
    order = [i for _, i in idx]
    yrs = [y for y, _ in idx]
    sub = V[np.ix_(order, order)]
    pd.DataFrame({"event_year": yrs, "coef": co[order],
                  "se": np.sqrt(np.diag(sub)),
                  "period": ["pre" if y < break_year else "post" for y in yrs]}
                 ).to_csv(f"ksr_es_{stub}_betahat.csv", index=False)
    pd.DataFrame(sub).to_csv(f"ksr_es_{stub}_sigma.csv", index=False, header=False)


def export_cs(cell, gcol, qcol, keepcols, path):
    """Write a Callaway-Sant'Anna-ready panel from a class-quarter cell frame:
    integer unit id (clsid), contiguous period index (tnum), and first-treatment
    period (gname = period index of 2007Q2 for treated classes, 0 for the
    never-treated unpredictable control)."""
    d = cell.copy()
    d["qk2"] = d[qcol].map(qkey)
    order = sorted(d["qk2"].unique())
    tmap = {q: i + 1 for i, q in enumerate(order)}
    d["tnum"] = d["qk2"].map(tmap)
    g = tmap.get(qkey("2007Q2"))
    if g is None:
        g = min((tmap[q] for q in order if q >= qkey("2007Q2")), default=max(tmap.values()))
    d["gname"] = np.where(d["treated"] == 1, g, 0)
    d["clsid"] = pd.factorize(d[gcol].astype(str))[0] + 1
    d[["clsid", gcol, qcol, "tnum", "gname", "treated"] + keepcols].to_csv(path, index=False)


def run_exam(df, name, gcol, treated_tier, w):
    sub = df[(df["tier"].isin([treated_tier, "LOW"])) &
             (df["anchor_quarter"] != "") &
             (df["anchor_year"].between(EXAM_FROM, EXAM_TO)) &
             ((df["granted"] == 1) | (df["abandoned"] == 1)) &
             (df[gcol].astype("string").str.len() > 0)].copy()
    mode, purity = group_tier(sub, gcol)
    sub["gtier"] = sub[gcol].map(mode)
    sub = sub[sub["gtier"].isin([treated_tier, "LOW"])]
    sub["treated"] = (sub["gtier"] == treated_tier).astype(int)
    sub["logpend"] = np.log(sub["pendency"].where(sub["pendency"] > 0))

    n_treat = sub.loc[sub["treated"] == 1, gcol].nunique()
    n_ctrl  = sub.loc[sub["treated"] == 0, gcol].nunique()
    w(f"\n### EXAM clock — {name}  (treated={treated_tier} vs LOW)")
    w(f"   grouping={gcol}  clusters: treated={n_treat} control={n_ctrl}  "
      f"mean within-group tier purity={purity:.2f}  apps={len(sub):,}")
    if n_treat < 2:
        w("   ! <2 treated clusters; event study skipped, descriptive only.")

    cell = (sub.groupby([gcol, "anchor_quarter", "treated"], observed=True)
            .agg(n=("granted", "size"), allowance_rate=("granted", "mean"),
                 mean_oa_rounds=("n_office_actions", "mean"),
                 mean_log_pendency=("logpend", "mean")).reset_index())
    cell["event_year"] = cell["anchor_quarter"].str[:4].astype(int)
    cell["qk"] = cell["anchor_quarter"].map(qkey)
    cell["interim"] = ((cell["qk"] >= qkey(CERT_Q)) & (cell["qk"] <= qkey("2007Q1"))).astype(int)
    cell["ksr_clean"] = ((cell["qk"] >= qkey("2007Q2")) & (cell["qk"] <= qkey("2008Q3"))).astype(int)
    cell["post_bilski"] = (cell["qk"] >= qkey("2008Q4")).astype(int)

    if gcol == "uspc_class" and treated_tier == "MED":
        export_cs(cell, gcol, "anchor_quarter",
                  ["n", "allowance_rate", "mean_oa_rounds", "mean_log_pendency"],
                  "ksr_cs_panel_exam.csv")

    for out in ("allowance_rate", "mean_oa_rounds", "mean_log_pendency"):
        try:
            m = pf.feols(f"{out} ~ i(event_year, treated, ref={REF_YEAR}) | {gcol} + anchor_quarter",
                         data=cell, weights="n", vcov={"CRV1": gcol})
            es = es_table(m)
            export_es(m, f"{name}_{out}")
            mp = pf.feols(f"{out} ~ treated:interim + treated:ksr_clean + treated:post_bilski | {gcol} + anchor_quarter",
                          data=cell, weights="n", vcov={"CRV1": gcol})
            tp = mp.tidy()
            iv = tp.loc[tp.index.str.contains("interim")].iloc[0]
            ck = tp.loc[tp.index.str.contains("ksr_clean")].iloc[0]
            pb = tp.loc[tp.index.str.contains("post_bilski")].iloc[0]
            w(f"   [{out}] cert-to-decision ({CERT_Q}-2007Q1) ATT = {iv['Estimate']:+.4f} "
              f"(se {iv['Std. Error']:.4f}, p {iv['Pr(>|t|)']:.3f})")
            w(f"        KSR-clean band ATT = {ck['Estimate']:+.4f} "
              f"(se {ck['Std. Error']:.4f}, p {ck['Pr(>|t|)']:.3f})  |  "
              f"post-Bilski = {pb['Estimate']:+.4f} (se {pb['Std. Error']:.4f})")
            pre = es[es["event_year"] < 2007]
            w(f"        pre-trend (leads {list(pre['event_year'].astype(int))}): "
              + ", ".join(f"{c:+.3f}" for c in pre['coef']))
        except Exception as e:
            w(f"   [{out}] estimation error: {e}")


def run_demand(df, name, gcol, treated_tier, w):
    sub = df[(df["tier"].isin([treated_tier, "LOW"])) &
             (df["filing_year"].between(DEM_FROM, DEM_TO)) &
             (df[gcol].astype("string").str.len() > 0)].copy()
    mode, _ = group_tier(sub, gcol)
    sub["gtier"] = sub[gcol].map(mode)
    sub = sub[sub["gtier"].isin([treated_tier, "LOW"])]
    sub["treated"] = (sub["gtier"] == treated_tier).astype(int)

    cell = (sub.groupby([gcol, "filing_quarter", "treated"], observed=True)
            .size().rename("n_filings").reset_index())
    cell["event_year"] = cell["filing_quarter"].str[:4].astype(int)
    cell["qk"] = cell["filing_quarter"].map(qkey)
    cell["interim"] = ((cell["qk"] >= qkey(CERT_Q)) & (cell["qk"] <= qkey("2007Q1"))).astype(int)
    cell["ksr_pre_rec"] = ((cell["qk"] >= qkey("2007Q2")) & (cell["qk"] <= qkey("2008Q2"))).astype(int)
    cell["recession"] = ((cell["qk"] >= qkey("2008Q3")) & (cell["qk"] <= qkey("2009Q2"))).astype(int)
    cell["post"] = (cell["qk"] >= qkey("2009Q3")).astype(int)

    if gcol == "uspc_class" and treated_tier == "MED":
        export_cs(cell, gcol, "filing_quarter", ["n_filings"], "ksr_cs_panel_demand.csv")

    n_treat = cell.loc[cell["treated"] == 1, gcol].nunique()
    w(f"\n### DEMAND clock — {name}  (treated={treated_tier} vs LOW)  "
      f"treated clusters={n_treat}")
    try:
        m = pf.fepois(f"n_filings ~ i(event_year, treated, ref={REF_YEAR}) | {gcol} + filing_quarter",
                      data=cell, vcov={"CRV1": gcol})
        es_table(m)
        export_es(m, f"{name}_filings")
        mp = pf.fepois(
            f"n_filings ~ treated:interim + treated:ksr_pre_rec + treated:recession + treated:post | {gcol} + filing_quarter",
            data=cell, vcov={"CRV1": gcol})
        tp = mp.tidy()
        for lab in ("interim", "ksr_pre_rec", "recession", "post"):
            r = tp.loc[tp.index.str.contains(lab)].iloc[0]
            w(f"   filings {lab:>11}: {r['Estimate']:+.4f} log-pts "
              f"(se {r['Std. Error']:.4f}, p {r['Pr(>|t|)']:.3f})")
        w(f"   (interim = cert-to-decision {CERT_Q}-2007Q1: cert-grant anticipation test;"
          f" ksr_pre_rec ~ 0 => filing shrugged at the court)")
    except Exception as e:
        w(f"   demand estimation error: {e}")


def per_area_paths(df, w):
    ex = df[(df["anchor_quarter"] != "") & (df["anchor_year"].between(EXAM_FROM, EXAM_TO)) &
            ((df["granted"] == 1) | (df["abandoned"] == 1))].copy()
    ex["area"] = ex["au2"].map({"16": "Bio", "17": "Chem", "21": "CompArch",
                                "24": "Networks", "26": "Comms", "28": "Semi",
                                "36": "Transp/Comm", "37": "Mech/Med"}).fillna("Other")
    ex.loc[ex["is_business_method"] == 1, "area"] = "BizMeth(705)"
    piv = (ex.groupby([ex["anchor_year"].astype(int), "area"], observed=True)["granted"]
           .mean().mul(100).round(1).unstack("area"))
    w("\n### Per-area allowance rate by examiner-first-action year")
    w("   (resolve whether the predictable-arts move is concentrated or flat-but-705)")
    w(piv.to_string())
    piv.to_csv("ksr_per_area_allowance.csv")


def run_placebo(df, gcol, placebo_q, w):
    """Assign a fake treatment at placebo_q on the clean pre-certiorari window
    (anchor/filing quarter <= 2005Q4, before the June 2006 cert grant) and run the
    same predictable-vs-unpredictable DiD. A design that does not manufacture effects
    returns a placebo ATT near zero; any residual reflects the documented mild
    differential pre-trend (which the headline HonestDiD already accommodates)."""
    pq = qkey(placebo_q)
    end = qkey("2005Q4")
    w(f"\n### PLACEBO date {placebo_q}  (clean pre-cert window <= 2005Q4) — predictable vs unpredictable")

    def _treated(sub):
        mode, _ = group_tier(sub, gcol)
        sub = sub.assign(gtier=sub[gcol].map(mode))
        sub = sub[sub["gtier"].isin(["MED", "LOW"])].copy()
        sub["treated"] = (sub["gtier"] == "MED").astype(int)
        return sub

    ex = df[(df["tier"].isin(["MED", "LOW"])) & (df["anchor_quarter"] != "") &
            (df["anchor_quarter"].map(qkey) <= end) &
            ((df["granted"] == 1) | (df["abandoned"] == 1)) &
            (df[gcol].astype("string").str.len() > 0)].copy()
    ex = _treated(ex)
    cell = (ex.groupby([gcol, "anchor_quarter", "treated"], observed=True)
            .agg(n=("granted", "size"), allowance_rate=("granted", "mean")).reset_index())
    cell["pbo_post"] = (cell["anchor_quarter"].map(qkey) >= pq).astype(int)
    try:
        m = pf.feols(f"allowance_rate ~ treated:pbo_post | {gcol} + anchor_quarter",
                     data=cell, weights="n", vcov={"CRV1": gcol})
        r = m.tidy().iloc[0]
        w(f"   [allowance] placebo ATT = {r['Estimate']:+.4f} "
          f"(se {r['Std. Error']:.4f}, p {r['Pr(>|t|)']:.3f})  (expect ~0)")
    except Exception as e:
        w(f"   allowance placebo error: {e}")

    fl = df[(df["tier"].isin(["MED", "LOW"])) & (df["filing_quarter"].notna()) &
            (df["filing_quarter"].astype("string").str.len() > 0) &
            (df["filing_quarter"].map(qkey) <= end) &
            (df[gcol].astype("string").str.len() > 0)].copy()
    fl = _treated(fl)
    cf = (fl.groupby([gcol, "filing_quarter", "treated"], observed=True)
          .size().rename("n_filings").reset_index())
    cf["pbo_post"] = (cf["filing_quarter"].map(qkey) >= pq).astype(int)
    try:
        mf = pf.fepois(f"n_filings ~ treated:pbo_post | {gcol} + filing_quarter",
                       data=cf, vcov={"CRV1": gcol})
        rf = mf.tidy().iloc[0]
        w(f"   [filings]   placebo ATT = {rf['Estimate']:+.4f} log-pts "
          f"(se {rf['Std. Error']:.4f}, p {rf['Pr(>|t|)']:.3f})  "
          f"(pre-existing growth trend => read against event-study, not pooled)")
    except Exception as e:
        w(f"   filings placebo error: {e}")


def run_event_decomp(df, gcol, treated_tier, w, baseline_through_cert=False):
    """Court-vs-agency horse race on the examiner clock. Partitions the post-baseline
    period into the court windows (cert anticipation; a short decision-only window
    after the Apr-2007 opinion but before the Oct-2007 initial guidance) and the
    agency windows (post-72-FR-57526 initial guidance; post-75-FR-53643 2010 update).
    The thesis predicts the examiner effect loads on the agency operationalizations,
    not the bare court decision. With the full 2001-2026 ingest the 2024 update
    (89 FR 14449) is now in range, but its window is disposition-censored to fast
    movers; the printed disposition-share diagnostic flags how much. With
    baseline_through_cert=True the cert anticipation window is folded into the
    pre-treatment baseline (justified because cert is a non-event), giving the
    interim-inclusive specification reported as Table 1 Panel B."""
    sub = df[(df["tier"].isin([treated_tier, "LOW"])) &
             (df["anchor_quarter"] != "") &
             (df["anchor_year"].between(EXAM_FROM, EXAM_TO)) &
             ((df["granted"] == 1) | (df["abandoned"] == 1)) &
             (df[gcol].astype("string").str.len() > 0)].copy()
    mode, _ = group_tier(sub, gcol)
    sub["gtier"] = sub[gcol].map(mode)
    sub = sub[sub["gtier"].isin([treated_tier, "LOW"])].copy()
    sub["treated"] = (sub["gtier"] == treated_tier).astype(int)
    sub["logpend"] = np.log(sub["pendency"].where(sub["pendency"] > 0))
    cell = (sub.groupby([gcol, "anchor_quarter", "treated"], observed=True)
            .agg(n=("granted", "size"), allowance_rate=("granted", "mean"),
                 mean_log_pendency=("logpend", "mean")).reset_index())
    qk = cell["anchor_quarter"].map(qkey)
    if baseline_through_cert:
        cell["cert"] = 0   # fold cert anticipation into baseline — cert is a non-event
    else:
        cell["cert"] = ((qk >= qkey("2006Q3")) & (qk <= qkey("2007Q1"))).astype(int)
    cell["decision"]   = ((qk >= qkey("2007Q2")) & (qk <= qkey("2007Q3"))).astype(int)
    cell["guide2007"]  = ((qk >= qkey("2007Q4")) & (qk <= qkey("2010Q2"))).astype(int)
    cell["update2010"] = ((qk >= qkey("2010Q3")) & (qk <= qkey("2023Q4"))).astype(int)
    cell["update2024"] = (qk >= qkey("2024Q1")).astype(int)
    n_t = cell.loc[cell["treated"] == 1, gcol].nunique()
    n_c = cell.loc[cell["treated"] == 0, gcol].nunique()
    suffix = "_certbase" if baseline_through_cert else ""
    base_lab = ("baseline<=2007Q1 (cert folded in; Panel B)" if baseline_through_cert
                else "baseline<=2006Q2 | cert 2006Q3-2007Q1 (court)")
    w(f"\n### COURT-vs-AGENCY decomposition — {treated_tier} vs LOW  (grouping={gcol}, "
      f"treated={n_t} control={n_c}){'  [interim-inclusive]' if baseline_through_cert else ''}")
    w(f"   {base_lab} | decision 2007Q2-Q3 (court, pre-guidance)")
    w("   | guide2007 2007Q4-2010Q2 (agency 72 FR 57526) | update2010 2010Q3-2023Q4 (agency 75 FR 53643)")
    w("   | update2024 2024Q1+ (agency 89 FR 14449)")

    # disposition-share diagnostic, computed BEFORE the disposed-only filter:
    # a low share means that window's allowance/pendency are selection-censored to fast movers.
    base = df[(df["tier"].isin([treated_tier, "LOW"])) & (df["anchor_quarter"] != "") &
              (df[gcol].astype("string").str.len() > 0)].copy()
    bqk = base["anchor_quarter"].map(qkey)
    base["disposed"] = ((base["granted"] == 1) | (base["abandoned"] == 1)).astype(int)
    wins = {"cert": ("2006Q3", "2007Q1"), "decision": ("2007Q2", "2007Q3"),
            "guide2007": ("2007Q4", "2010Q2"), "update2010": ("2010Q3", "2023Q4"),
            "update2024": ("2024Q1", "2025Q4")}
    w("   disposition share by window (low => allowance/pendency censored to fast movers):")
    disp = {}
    for lab, (lo, hi) in wins.items():
        msk = (bqk >= qkey(lo)) & (bqk <= qkey(hi))
        if int(msk.sum()) > 0:
            disp[lab] = round(100 * base.loc[msk, "disposed"].mean())
            w(f"       {lab:>11}: {disp[lab]:.0f}% disposed "
              f"(first-actioned n={int(msk.sum()):,})")

    terms = (["cert"] if not baseline_through_cert else []) + \
            ["decision", "guide2007", "update2010"]
    if cell["update2024"].sum() > 0:
        terms.append("update2024")
    rhs = " + ".join(f"treated:{t}" for t in terms)
    coef_rows = []
    for out in ("allowance_rate", "mean_log_pendency"):
        try:
            m = pf.feols(f"{out} ~ {rhs} | {gcol} + anchor_quarter",
                         data=cell, weights="n", vcov={"CRV1": gcol})
            tp = m.tidy()
            w(f"   [{out}]")
            for lab in terms:
                r = tp.loc[tp.index.str.contains(lab)].iloc[0]
                tag = "court " if lab in ("cert", "decision") else "AGENCY"
                flag = "  [censored]" if lab == "update2024" else ""
                w(f"       {lab:>11} ({tag}): {r['Estimate']:+.4f} "
                  f"(se {r['Std. Error']:.4f}, p {r['Pr(>|t|)']:.3f}){flag}")
                coef_rows.append({"window": lab, "outcome": out,
                                  "actor": "court" if lab in ("cert", "decision") else "agency",
                                  "coef": float(r["Estimate"]), "se": float(r["Std. Error"]),
                                  "p": float(r["Pr(>|t|)"]), "disposed": disp.get(lab, 100),
                                  "censored": int(lab == "update2024")})
        except Exception as e:
            w(f"   [{out}] decomposition error: {e}")
    if coef_rows:
        pd.DataFrame(coef_rows).to_csv(f"ksr_decomp_coefs{suffix}.csv", index=False)
        w(f"   [decomp coefs] -> ksr_decomp_coefs{suffix}.csv")


def run_local(df, gcol, treated_tier, lo, hi, ref, center, label, stub, w):
    """Local identification of a single event: a tight anchor-year window with its
    OWN pre-period, so the effect is measured against the years just before the event
    rather than the 2006 baseline. Reports the local lead path (the parallel-trends
    check that matters here) and a local pooled post-vs-pre ATT; exports HonestDiD
    inputs split at the event year."""
    sub = df[(df["tier"].isin([treated_tier, "LOW"])) & (df["anchor_quarter"] != "") &
             (df["anchor_year"].between(lo, hi)) &
             ((df["granted"] == 1) | (df["abandoned"] == 1)) &
             (df[gcol].astype("string").str.len() > 0)].copy()
    mode, _ = group_tier(sub, gcol)
    sub["gtier"] = sub[gcol].map(mode)
    sub = sub[sub["gtier"].isin([treated_tier, "LOW"])].copy()
    sub["treated"] = (sub["gtier"] == treated_tier).astype(int)
    sub["logpend"] = np.log(sub["pendency"].where(sub["pendency"] > 0))
    sub["yr"] = sub["anchor_year"].astype(int)
    cell = (sub.groupby([gcol, "yr", "treated"], observed=True)
            .agg(n=("granted", "size"), allowance_rate=("granted", "mean"),
                 mean_log_pendency=("logpend", "mean")).reset_index())
    cell["post"] = (cell["yr"] >= center).astype(int)
    cens = "  [censored]" if center >= 2024 else ""
    w(f"\n### LOCAL event study — {label}  (anchor {lo}-{hi}, ref={ref}, break={center}){cens}")
    for out in ("allowance_rate", "mean_log_pendency"):
        try:
            m = pf.feols(f"{out} ~ i(yr, treated, ref={ref}) | {gcol} + yr",
                         data=cell, weights="n", vcov={"CRV1": gcol})
            es = es_table(m)
            export_es(m, f"{stub}_{out}", break_year=center)
            leads = es[es["event_year"] < center]
            lags = es[es["event_year"] >= center]
            w(f"   [{out}] leads " +
              ", ".join(f"{int(r.event_year)}={r.coef:+.3f}" for r in leads.itertuples()) +
              "  ||  post " +
              ", ".join(f"{int(r.event_year)}={r.coef:+.3f}" for r in lags.itertuples()))
            mp = pf.feols(f"{out} ~ treated:post | {gcol} + yr",
                          data=cell, weights="n", vcov={"CRV1": gcol})
            r = mp.tidy().iloc[0]
            w(f"        local post ATT = {r['Estimate']:+.4f} "
              f"(se {r['Std. Error']:.4f}, p {r['Pr(>|t|)']:.3f})")
        except Exception as e:
            w(f"   [{out}] local error: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", default=IN_CSV)
    ap.add_argument("--exclude-national-stage", action="store_true")
    ap.add_argument("--ref", type=int, default=2006,
                    help="event-study reference year; use 2005 for a clean pre-cert-grant base")
    ap.add_argument("--treated-tcs", default="ALL",
                    help="predictable/treated art-unit TC prefixes, e.g. '36,37' or '21,24,36,37'; "
                         "'ALL' = headline (every non-bio/chem, non-business-method unit)")
    ap.add_argument("--placebo", default=None,
                    help="also run a placebo-date DiD at YYYYQk on the pre-cert window, e.g. 2004Q3")
    ap.add_argument("--event-decomp", action="store_true",
                    help="run the court-vs-agency window decomposition on the examiner clock")
    ap.add_argument("--local-events", action="store_true",
                    help="run tight-window local event studies around the decision, 2010, and 2024 events")
    ap.add_argument("--baseline-through-cert", action="store_true",
                    help="also run the interim-inclusive decomposition (cert folded into baseline; Table 1 Panel B)")
    args = ap.parse_args()
    global REF_YEAR
    REF_YEAR = args.ref
    if not os.path.exists(args.in_csv):
        raise SystemExit(f"input not found: {args.in_csv}")
    print(f"[load] {args.in_csv} ...  (event-study reference year = {REF_YEAR})")
    df = load(args)

    lines = []
    def w(s=""):
        print(s); lines.append(s)
    w("KSR PHASE 3 — EVENT-STUDY ESTIMATION"); w("=" * 60)
    w(f"rows={len(df):,}  national_stage_excluded={args.exclude_national_stage}  "
      f"treated_tcs={args.treated_tcs}  ref={REF_YEAR}")

    per_area_paths(df, w)
    # headline: predictable vs unpredictable, class-clustered
    run_exam(df, "predictable_vs_unpredictable", "uspc_class", "MED", w)
    run_demand(df, "predictable_vs_unpredictable", "uspc_class", "MED", w)
    # secondary: business methods vs unpredictable, art-unit-clustered, Bilski-fenced
    run_exam(df, "businessmethods_vs_unpredictable", "art_unit", "HIGH", w)
    run_demand(df, "businessmethods_vs_unpredictable", "art_unit", "HIGH", w)

    if args.placebo:
        run_placebo(df, "uspc_class", args.placebo, w)
    if args.event_decomp or args.baseline_through_cert:
        run_event_decomp(df, "uspc_class", "MED", w)
        if args.baseline_through_cert:
            run_event_decomp(df, "uspc_class", "MED", w, baseline_through_cert=True)
    if args.local_events:
        run_local(df, "uspc_class", "MED", 2004, 2010, 2006, 2007,
                  "decision+2007 guidance (72 FR 57526)", "local_decision", w)
        run_local(df, "uspc_class", "MED", 2007, 2014, 2009, 2010,
                  "2010 update (75 FR 53643)", "local_update2010", w)
        run_local(df, "uspc_class", "MED", 2021, 2025, 2022, 2024,
                  "2024 update (89 FR 14449)", "local_update2024", w)

    with open(RES_TXT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\n[results] -> {RES_TXT}")
    print("[eventstudy] per-outcome coef+se -> ksr_es_*.csv  (for HonestDiD in R)")


if __name__ == "__main__":
    main()