#!/usr/bin/env python3
"""
ksr_05_truncation_probe.py
Does the panel's start at filing year 2001 bend the pre-period of the KSR
examination estimates?

WHY THIS RUN EXISTS
  ksr_01_ingest.py keeps applications FILED 2001 or later, because the bulk
  archive starts there. ksr_03_estimate.py dates each application at its FIRST
  ACTION and keeps first actions from 2003 on. So a first action in 2003 can
  only belong to an application that waited less than about three years, one
  in 2004 less than about four, and so on. Applications filed before 2001 and
  first-actioned in 2003 to 2006 existed and are not in the panel. The
  manuscript does not say so.

  The outcome is log TOTAL pendency (filing to disposition), which contains the
  wait to first action. If the two arms have different wait distributions, the
  missing long waits are removed unevenly, and the treated-minus-control gap in
  the early years is bent by the sample and not by examination. The early
  years are the leads: 2004 and 2005 for the 2007 rung, 2003 to 2005 for the
  full-sample series. HonestDiD scales every bound to the largest lead
  movement, so a bent lead moves every breakdown.

  The filing-cohort design of Appendix B assigns by filing quarter and is not
  exposed to this. This probe concerns the first-action design only.

WHAT IT REPORTS
  A. MEASUREMENT. For each first-action year 2003 to 2012 and each arm: the
     count, the quartiles of the wait to first action, the longest wait the
     panel could contain (first-action date minus 2001-01-01), and the share
     of a later, untruncated reference cohort whose wait exceeds that ceiling.
     That share is the benchmark for how much of the early cohort is missing.
     It is a benchmark and not a measurement, because wait distributions
     change over time; two reference cohorts are reported so the dependence
     shows. The implied shift in mean log pendency, by arm and in the gap, is
     computed by applying the same ceiling to the reference cohort.
  B. A SAMPLE THAT IS NOT TRUNCATED. Keep only applications whose wait to
     first action is at most L days. With L = 730 every first action from
     2003-01-01 is fully observed; with L = 1095, every one from 2004-01-01.
     The 2007 local rung (2004 to 2010, reference 2006) and the full-sample
     leads are re-estimated on those samples. The restriction conditions on a
     wait that the queue channel can itself move, so these are robustness
     rows and not replacements for the estimates of record.
  C. RETENTION. The share of each arm kept under each L, by year, so a reader
     can see whether the restricted sample is itself shifting.

LOCKED DESIGN DECISIONS
  1. READ-ONLY on the panel. Everything written goes to --out-dir, default
     the folder _truncation beside this script, inside the repository.
  2. TIER AND CELL CONSTRUCTION MIRROR ksr_03_estimate.py run_exam and
     run_local: art-unit prefix 36, 37 treated and 16, 17 control, business
     methods excluded, disposed applications only, non-blank class, modal
     tier per class computed on the estimation sample, cells weighted by n,
     standard errors clustered on class.
  3. NOTHING IS BELIEVED UNTIL TWO GATES PASS. The sample must count
     3,667,653 applications in 311 treated and 133 control classes, and the
     unrestricted 2007 rung must reproduce the estimates of record, +0.1110
     (0.0210) on log pendency and -0.0393 (0.0127) on allowance, to 0.0005.
     If either gate fails the script stops before the restricted runs.
  4. No fallback. If pyfixest refuses a fit the script stops.
  5. Not resumable: one streaming read and a few small regressions. The run
     prints the elapsed time of the read so the cost is measured, not guessed.
  6. HonestDiD inputs for the restricted 2007 rung are exported in the same
     layout ksr_03_estimate.py uses, under stubs trunc730_ and trunc1095_,
     for ksr_06_honestdid_bisect.R to pick up.

USAGE (single line each, no caret continuation):
  python ksr_05_truncation_probe.py --selftest
  python ksr_05_truncation_probe.py --in-csv "E:\\Storage\\Google Drive\\Dissertation\\KSR\\ksr_app_level.csv"

OUTPUT (in KSR\\_truncation):
  truncation_summary.txt, truncation_by_year.csv, truncation_estimates.csv,
  ksr_es_trunc<L>_local_decision_<outcome>_betahat.csv and _sigma.csv
ASCII only.
"""

import argparse
import os
import re
import sys
import time

import numpy as np
import pandas as pd

PANEL_START = pd.Timestamp("2001-01-01")
EXAM_FROM, EXAM_TO = 2003, 2025
EXPECT_APPS, EXPECT_T, EXPECT_C = 3667653, 311, 133
RECORD = {"mean_log_pendency": (0.1110, 0.0210), "allowance_rate": (-0.0393, 0.0127)}
CEILINGS = (730, 1095)
REFERENCE_COHORTS = ((2008, 2009), (2011, 2012))
USECOLS = ["filing_date", "uspc_class", "is_business_method", "art_unit",
           "granted", "abandoned", "first_oa_date", "allowance_date",
           "pendency_days"]


# --------------------------------------------------------------------------
# sample construction, mirroring ksr_03_estimate.py
# --------------------------------------------------------------------------
def reduce_chunk(df):
    """Apply the run_exam row filters that do not need the whole sample."""
    for c in ("is_business_method", "granted", "abandoned"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    au2 = df["art_unit"].astype("string").str.replace(r"\D", "", regex=True).str[:2]
    tier = pd.Series("OTHER", index=df.index, dtype="object")
    tier[au2.isin(["16", "17"]).fillna(False)] = "LOW"
    tier[au2.isin(["36", "37"]).fillna(False)] = "MED"
    tier[df["is_business_method"] == 1] = "HIGH"
    df["tier"] = tier
    fo = df["first_oa_date"].fillna("").astype("string")
    al = df["allowance_date"].fillna("").astype("string")
    sent = "9999-99-99"
    fo = fo.where(fo.str.len() >= 10, sent)
    al = al.where(al.str.len() >= 10, sent)
    anchor = fo.where(fo <= al, al)
    anchor = anchor.where(anchor != sent, "")
    df["anchor"] = anchor
    cls = df["uspc_class"].astype("string").fillna("")
    keep = (df["tier"].isin(["MED", "LOW"]) & (anchor != "") &
            ((df["granted"] == 1) | (df["abandoned"] == 1)) & (cls.str.len() > 0))
    out = df.loc[keep, ["filing_date", "uspc_class", "tier", "anchor", "granted",
                        "pendency_days"]].copy()
    out["uspc_class"] = out["uspc_class"].astype("string")
    return out


def finish_sample(s):
    s = s.copy()
    s["anchor_dt"] = pd.to_datetime(s["anchor"].astype(str).str[:10], errors="coerce")
    s["filing_dt"] = pd.to_datetime(s["filing_date"].astype(str).str[:10], errors="coerce")
    s["yr"] = s["anchor_dt"].dt.year
    s = s[s["yr"].between(EXAM_FROM, EXAM_TO)].copy()
    s["yr"] = s["yr"].astype(int)
    s["fa_lag"] = (s["anchor_dt"] - s["filing_dt"]).dt.days.astype(float)
    pend = pd.to_numeric(s["pendency_days"], errors="coerce")
    s["logpend"] = np.log(pend.where(pend > 0))
    s["granted"] = s["granted"].astype(int)
    return s


def assign_treated(sub):
    """Modal tier per class on the sample handed in, as group_tier does."""
    mode = sub.groupby("uspc_class", observed=True)["tier"].agg(
        lambda x: x.value_counts().idxmax())
    sub = sub.copy()
    sub["gtier"] = sub["uspc_class"].map(mode)
    sub = sub[sub["gtier"].isin(["MED", "LOW"])].copy()
    sub["treated"] = (sub["gtier"] == "MED").astype(int)
    return sub


def year_cells(sub):
    cell = (sub.groupby(["uspc_class", "yr", "treated"], observed=True)
            .agg(n=("granted", "size"), allowance_rate=("granted", "mean"),
                 mean_log_pendency=("logpend", "mean")).reset_index())
    return cell


def fit_local(sub, lo, hi, ref, brk):
    """run_local of ksr_03_estimate.py: returns dict per outcome."""
    import pyfixest as pf
    w = assign_treated(sub[sub["yr"].between(lo, hi)])
    cell = year_cells(w)
    cell["post"] = (cell["yr"] >= brk).astype(int)
    res = {}
    for out in ("mean_log_pendency", "allowance_rate"):
        m = pf.feols("%s ~ i(yr, treated, ref=%d) | uspc_class + yr" % (out, ref),
                     data=cell, weights="n", vcov={"CRV1": "uspc_class"})
        names = list(m._coefnames)
        V = np.asarray(m._vcov)
        co = np.asarray(m.coef().values)
        idx = sorted((int(re.search(r"(\d{4})", nm).group(1)), i)
                     for i, nm in enumerate(names) if ":treated" in nm)
        order = [i for _, i in idx]
        yrs = [y for y, _ in idx]
        sig = V[np.ix_(order, order)]
        mp = pf.feols("%s ~ treated:post | uspc_class + yr" % out,
                      data=cell, weights="n", vcov={"CRV1": "uspc_class"})
        r = mp.tidy().iloc[0]
        res[out] = {"years": yrs, "coef": co[order], "se": np.sqrt(np.diag(sig)),
                    "sigma": sig, "att": float(r["Estimate"]),
                    "att_se": float(r["Std. Error"]),
                    "n_apps": int(len(w)), "n_t": int(w.loc[w.treated == 1, "uspc_class"].nunique()),
                    "n_c": int(w.loc[w.treated == 0, "uspc_class"].nunique())}
    return res


# --------------------------------------------------------------------------
# part A: how much of each early cohort is missing
# --------------------------------------------------------------------------
def ceiling_days(anchor_dt, year):
    """Longest wait the panel could hold for a first action on this calendar
    day moved into the given year: that date minus 2001-01-01."""
    doy = anchor_dt.dt.dayofyear.clip(upper=365)
    moved = pd.to_datetime(pd.Series(year, index=anchor_dt.index).astype(str)
                           + "-01-01") + pd.to_timedelta(doy - 1, unit="D")
    return (moved - PANEL_START).dt.days.astype(float)


def measurement(s):
    s = assign_treated(s)
    rows = []
    for y in range(2003, 2013):
        for arm in (0, 1):
            d = s[(s["yr"] == y) & (s["treated"] == arm)]
            if len(d) == 0:
                continue
            q = d["fa_lag"].quantile([0.25, 0.5, 0.75, 0.9]).values / 365.25
            row = {"first_action_year": y, "treated": arm, "n": len(d),
                   "wait_p25_yr": q[0], "wait_p50_yr": q[1], "wait_p75_yr": q[2],
                   "wait_p90_yr": q[3], "wait_max_yr": d["fa_lag"].max() / 365.25,
                   "ceiling_midyear_yr": (pd.Timestamp("%d-07-01" % y) - PANEL_START).days / 365.25,
                   "mean_log_pendency": d["logpend"].mean()}
            for (a, b) in REFERENCE_COHORTS:
                ref = s[s["yr"].between(a, b) & (s["treated"] == arm)]
                if len(ref) == 0:
                    continue
                ceil = ceiling_days(ref["anchor_dt"], y)
                gone = ref["fa_lag"] > ceil
                tag = "ref%d_%d" % (a, b)
                row["missing_share_" + tag] = float(gone.mean())
                row["logpend_shift_" + tag] = float(
                    ref.loc[~gone, "logpend"].mean() - ref["logpend"].mean())
            rows.append(row)
    return pd.DataFrame(rows)


def gap_bias(tab):
    """Implied shift in the treated-minus-control gap, per year and reference."""
    out = []
    for y, d in tab.groupby("first_action_year"):
        if set(d["treated"]) != {0, 1}:
            continue
        t = d[d.treated == 1].iloc[0]
        c = d[d.treated == 0].iloc[0]
        row = {"first_action_year": int(y)}
        for (a, b) in REFERENCE_COHORTS:
            tag = "ref%d_%d" % (a, b)
            k = "logpend_shift_" + tag
            if k in d.columns:
                row["gap_shift_" + tag] = float(t[k] - c[k])
                row["missing_t_" + tag] = float(t["missing_share_" + tag])
                row["missing_c_" + tag] = float(c["missing_share_" + tag])
        out.append(row)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def analyse(s, out_dir, w, gates=True):
    os.makedirs(out_dir, exist_ok=True)
    full = assign_treated(s)
    n_apps = len(full)
    n_t = full.loc[full.treated == 1, "uspc_class"].nunique()
    n_c = full.loc[full.treated == 0, "uspc_class"].nunique()
    w("sample: %d applications, %d treated and %d control classes" % (n_apps, n_t, n_c))
    if gates:
        ok = (abs(n_apps - EXPECT_APPS) <= 0.001 * EXPECT_APPS
              and n_t == EXPECT_T and n_c == EXPECT_C)
        w("GATE 1 (3,667,653 applications; 311 and 133 classes): %s" % ("PASS" if ok else "FAIL"))
        if not ok:
            w("stopped: the tier replication does not match the estimator.")
            return 2

    base = fit_local(s, 2004, 2010, 2006, 2007)
    est_rows = []

    def record(label, res):
        for out, r in res.items():
            est_rows.append({"sample": label, "outcome": out, "att": r["att"],
                             "att_se": r["att_se"], "n_apps": r["n_apps"],
                             "n_treated_classes": r["n_t"], "n_control_classes": r["n_c"],
                             **{"b%d" % y: c for y, c in zip(r["years"], r["coef"])},
                             **{"se%d" % y: c for y, c in zip(r["years"], r["se"])}})
            w("  [%s] %-18s ATT %+.4f (%.4f)  path %s" % (
                label, out, r["att"], r["att_se"],
                ", ".join("%d %+.3f" % (y, c) for y, c in zip(r["years"], r["coef"]))))

    w("\nB. THE 2007 RUNG (first actions 2004 to 2010, reference 2006)")
    record("of_record_all_waits", base)
    if gates:
        ok = all(abs(base[o]["att"] - RECORD[o][0]) <= 0.0005 and
                 abs(base[o]["att_se"] - RECORD[o][1]) <= 0.0005 for o in RECORD)
        w("GATE 2 (reproduces +0.1110 (0.0210) and -0.0393 (0.0127)): %s"
          % ("PASS" if ok else "FAIL"))
        if not ok:
            w("stopped: the unrestricted rung does not reproduce the record.")
            pd.DataFrame(est_rows).to_csv(os.path.join(out_dir, "truncation_estimates.csv"), index=False)
            return 3

    for L in CEILINGS:
        r = fit_local(s[s["fa_lag"] <= L], 2004, 2010, 2006, 2007)
        record("wait_le_%d_days" % L, r)
        for out, rr in r.items():
            stub = os.path.join(out_dir, "ksr_es_trunc%d_local_decision_%s" % (L, out))
            pd.DataFrame({"event_year": rr["years"], "coef": rr["coef"], "se": rr["se"],
                          "period": ["pre" if y < 2007 else "post" for y in rr["years"]]}
                         ).to_csv(stub + "_betahat.csv", index=False)
            pd.DataFrame(rr["sigma"]).to_csv(stub + "_sigma.csv", index=False, header=False)

    w("\nB2. LEADS FROM 2003 (first actions 2003 to 2010, reference 2006)")
    record("from2003_all_waits", fit_local(s, 2003, 2010, 2006, 2007))
    record("from2003_wait_le_730_days", fit_local(s[s["fa_lag"] <= 730], 2003, 2010, 2006, 2007))

    w("\nA. HOW MUCH OF EACH EARLY COHORT THE PANEL CANNOT CONTAIN")
    tab = measurement(s)
    for L in CEILINGS:
        kept = (full.assign(k=(full["fa_lag"] <= L).astype(float))
                .groupby(["yr", "treated"])["k"].mean())
        tab["kept_share_wait_le_%d" % L] = [
            float(kept.get((int(r.first_action_year), int(r.treated)), np.nan))
            for r in tab.itertuples()]
    tab.to_csv(os.path.join(out_dir, "truncation_by_year.csv"), index=False)
    gb = gap_bias(tab)
    cols = [c for c in tab.columns if c.startswith(("first", "treated", "n", "wait_p50",
                                                    "wait_p90", "wait_max", "ceiling"))]
    w(tab[cols].round(3).to_string(index=False))
    w("\nImplied shift in the treated-minus-control gap in mean log pendency if the")
    w("reference cohort's waits had applied (positive = gap biased upward that year):")
    w(gb.round(4).to_string(index=False))
    w("\nC. Share of each arm kept under each ceiling is in truncation_by_year.csv")
    pd.DataFrame(est_rows).to_csv(os.path.join(out_dir, "truncation_estimates.csv"), index=False)
    return 0


def run(in_csv, out_dir, chunk):
    lines = []

    def w(x=""):
        print(x)
        lines.append(x)
    t0 = time.time()
    parts = []
    seen = 0
    for ch in pd.read_csv(in_csv, usecols=USECOLS, chunksize=chunk, dtype="string"):
        seen += len(ch)
        parts.append(reduce_chunk(ch))
        print("  read %d rows, kept %d" % (seen, sum(len(p) for p in parts)), flush=True)
    s = finish_sample(pd.concat(parts, ignore_index=True))
    w("ksr_05_truncation_probe.py  input %s" % in_csv)
    w("rows read %d; read and filter took %.1f minutes" % (seen, (time.time() - t0) / 60))
    import pyfixest
    w("pyfixest %s" % pyfixest.__version__)
    rc = analyse(s, out_dir, w)
    w("total %.1f minutes" % ((time.time() - t0) / 60))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "truncation_summary.txt"), "w", encoding="ascii",
              errors="replace") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote %s" % os.path.join(out_dir, "truncation_summary.txt"))
    return rc


# --------------------------------------------------------------------------
# self-test: a planted truncation the probe must find and the ceiling must remove
# --------------------------------------------------------------------------
def synthetic(seed, truncate=True, n_cls=60, per=260):
    """No treatment effect anywhere. Control waits are long and treated waits
    short, so cutting the panel at 2001 removes control's long waits from the
    early first-action years and bends the early gap."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_cls):
        arm = int(c < n_cls // 2)
        au = "3612" if arm else "1612"
        cls_fx = rng.normal(0, 0.05)
        # filings run 1994 to 2014 so the 2011-2012 reference cohort is fed
        # from both sides; a filing series that stopped in 2010 would leave
        # that cohort holding only long waits and overstate the benchmark.
        filed = pd.Timestamp("1994-01-01") + pd.to_timedelta(
            rng.integers(0, 365 * 21, size=per * 21), unit="D")
        mean_wait = 420.0 if arm else 900.0
        wait = rng.gamma(shape=3.0, scale=mean_wait / 3.0, size=len(filed))
        tail = rng.gamma(shape=4.0, scale=120.0, size=len(filed)) * np.exp(cls_fx)
        anchor = filed + pd.to_timedelta(wait.round(), unit="D")
        d = pd.DataFrame({
            "filing_date": filed.strftime("%Y-%m-%d"),
            "uspc_class": str(100 + c), "is_business_method": 0, "art_unit": au,
            "granted": (rng.random(len(filed)) < 0.6).astype(int),
            "first_oa_date": anchor.strftime("%Y-%m-%d"), "allowance_date": "",
            "pendency_days": (wait + tail).round()})
        d["abandoned"] = 1 - d["granted"]
        rows.append(d)
    df = pd.concat(rows, ignore_index=True)
    if truncate:
        df = df[df["filing_date"] >= "2001-01-01"].copy()
    return df.astype("string")


def selftest():
    fails = []

    def check(cond, msg):
        print(("  ok    " if cond else "  FAIL  ") + msg)
        if not cond:
            fails.append(msg)

    quiet = lambda *_a, **_k: None
    for seed in (11, 12, 13):
        cut = finish_sample(reduce_chunk(synthetic(seed, True)))
        whole = finish_sample(reduce_chunk(synthetic(seed, False)))
        b_cut = fit_local(cut, 2004, 2010, 2006, 2007)["mean_log_pendency"]
        b_whole = fit_local(whole, 2004, 2010, 2006, 2007)["mean_log_pendency"]
        b_ceil = fit_local(cut[cut["fa_lag"] <= 1095], 2004, 2010, 2006, 2007)["mean_log_pendency"]
        lead_cut = b_cut["coef"][0]
        lead_whole, se_whole = b_whole["coef"][0], b_whole["se"][0]
        lead_ceil, se_ceil = b_ceil["coef"][0], b_ceil["se"][0]
        check(abs(lead_whole) < 3 * se_whole,
              "seed %d: no truncation, 2004 lead is noise (%+.3f, se %.3f)" % (seed, lead_whole, se_whole))
        check(lead_cut > 0.05 and lead_cut > 4 * b_cut["se"][0],
              "seed %d: truncation at 2001 bends the 2004 lead (%+.3f)" % (seed, lead_cut))
        check(abs(lead_ceil) < 3 * se_ceil,
              "seed %d: the 1095-day ceiling removes the bend (%+.3f, se %.3f)" % (seed, lead_ceil, se_ceil))
        # the benchmark missing share against the truth, control arm, 2004
        tab = measurement(cut)
        est = float(tab[(tab.first_action_year == 2004) & (tab.treated == 0)]["missing_share_ref2011_2012"].iloc[0])
        w4 = assign_treated(whole)
        w4 = w4[(w4.yr == 2004) & (w4.treated == 0)]
        truth = float((w4["filing_dt"] < PANEL_START).mean())
        check(abs(est - truth) < 0.03,
              "seed %d: benchmark missing share %.3f against true %.3f" % (seed, est, truth))
        gb = gap_bias(tab)
        g4 = float(gb[gb.first_action_year == 2004]["gap_shift_ref2011_2012"].iloc[0])
        check(g4 > 0.02, "seed %d: implied gap shift in 2004 is positive (%+.3f)" % (seed, g4))
    # the ceiling function itself
    a = pd.Series(pd.to_datetime(["2011-07-01"]))
    check(abs(float(ceiling_days(a, 2003).iloc[0]) - (pd.Timestamp("2003-07-01") - PANEL_START).days) <= 1,
          "ceiling for a 1 July first action moved to 2003 is 2003-07-01 minus 2001-01-01")
    # gates fire on a wrong sample
    rc = analyse(finish_sample(reduce_chunk(synthetic(11, True))), os.path.join(
        os.environ.get("TEMP", "/tmp"), "ksr05_selftest"), quiet, gates=True)
    check(rc == 2, "gate 1 stops a sample that is not the estimator's (returned %d)" % rc)
    print("SELF-TEST %s" % ("PASSED" if not fails else "FAILED: %d" % len(fails)))
    return 1 if fails else 0


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", default=None)
    ap.add_argument("--out-dir", default=os.path.join(here, "_truncation"))
    ap.add_argument("--chunk", type=int, default=1000000)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    if not a.in_csv:
        sys.exit("--in-csv is required unless --selftest is given")
    if not os.path.exists(a.in_csv):
        sys.exit("input not found: %s" % a.in_csv)
    sys.exit(run(a.in_csv, a.out_dir, a.chunk))


if __name__ == "__main__":
    main()
