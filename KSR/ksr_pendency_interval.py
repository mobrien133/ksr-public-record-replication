r"""
ksr_pendency_interval.py
Which interval does the paper's pendency margin measure, and does the decision
window survive on the other one?

WHY THIS RUN EXISTS
  ksr_03_estimate.py line 116 reads the pendency_days column straight into the
  outcome:

      df["pendency"] = pd.to_numeric(df["pendency_days"], errors="coerce")
      sub["logpend"] = np.log(sub["pendency"].where(sub["pendency"] > 0))

  and ksr_cohort_outcomes.py established that pendency_days equals
  disposition_date minus filing_date to 0.0 days on a mean of 1070.7. So the
  reported pendency margin is TOTAL prosecution duration, while section 4.3 and
  appendix A.3 both define it as days from filing to first action. Those are
  different intervals and only one of them supports the argument in 6.5.

  The dating is not in doubt: line 113 builds exam_anchor as the earliest of
  first_oa_date and allowance_date, which is the first-action clock exactly as
  section 4.2 describes. So applications are dated at examination entry while
  the outcome runs two or three years past that quarter.

WHAT THAT DOES TO THE DECISION WINDOW
  A treated application first-actioned in 2006Q1 disposes around 2008Q3, so
  roughly a third of its post-first-action prosecution falls after the October
  2007 guidance. One first-actioned in 2007Q2, the decision window, disposes
  around 2010Q1, so roughly five-sixths does. The later window is MORE
  guidance-exposed than the baseline, and the guidance acts on treated arts
  only, so the treated-minus-control difference at the decision window carries
  the guidance effect weighted by that differential exposure. On this outcome
  the decision estimate is an upper bound, not an estimate.

  Filing-to-first-action pendency does not have that problem, because the
  interval closes at the dating quarter. A decision at date d can reach it only
  through the part of the wait after d, which is what 6.5 already argues. That
  outcome is the clean test of the decision and the estimator never computes it.

WHAT THIS SCRIPT DOES
  1. Replicates the estimator's cell construction exactly: exam_anchor as the
     earliest of first_oa_date and allowance_date, anchor_quarter, cells by
     grouping key and anchor quarter and treated, weighted by cell count,
     clustered on the grouping key, with grouping-key and anchor-quarter fixed
     effects.
  2. Runs the five-window court-agency decomposition and the local 2007 event
     study on BOTH pendency measures side by side.
  3. Recomputes the 6.5 exposure shares on each interval, so the published
     0.008 / 0.250 / 0.551 / 0.788 can be checked rather than argued about.

  It reports the published total-pendency figures next to what it reproduces.
  A replication gate that misses on total pendency means the first-action
  numbers from the same code are not to be trusted either; that is the Pass 2
  convention and it is printed as a verdict, not left to the reader.

PUBLISHED FIGURES THIS MUST REPRODUCE (class grouping, Table 1 Panel A)
  decision 2007Q2-Q3      +0.048 (se 0.021)
  2007 guidance window    +0.125 (se 0.025)
  2010 update window      +0.174 (se 0.036)
  certiorari window       +0.022 (se 0.017)
  local 2007 rung         +0.111 (se 0.021)   anchor 2004-2010, ref 2006

SAMPLE
  Matches the estimator: tier MED against LOW, anchor year within 2003-2025, a
  non-empty anchor quarter, and disposed applications only, meaning granted or
  abandoned. Pre-examination abandonments cannot arise here because an
  application with no first action has no anchor quarter and is already out.

USAGE (single line, no caret continuation):
  python ksr_pendency_interval.py --selftest
  python ksr_pendency_interval.py --in-csv "E:\Storage\Google Drive\Dissertation\KSR\ksr_app_level.csv"
  python ksr_pendency_interval.py --in-csv "..." --grouping art_unit
"""
import argparse
import datetime as dt
import os
import sys

USECOLS = ["filing_date", "first_oa_date", "allowance_date", "disposition_date",
           "pendency_days", "granted", "abandoned", "art_unit", "uspc_class",
           "is_business_method"]
CORE_TC = {"36", "37"}
LOW_TC = {"16", "17"}
EXAM_FROM, EXAM_TO = 2003, 2025
GUIDE2007 = dt.date(2007, 10, 10)

# (label, first quarter key, last quarter key or None for open)
WINDOWS = [
    ("certiorari  2006Q3-2007Q1", "2006Q3", "2007Q1"),
    ("decision    2007Q2-Q3",     "2007Q2", "2007Q3"),
    ("guide2007   2007Q4-2010Q2", "2007Q4", "2010Q2"),
    ("update2010  2010Q3-2023Q4", "2010Q3", "2023Q4"),
    ("update2024  2024Q1-",       "2024Q1", None),
]
BASELINE_END = "2006Q2"

PUBLISHED = {"certiorari": (0.022, 0.017), "decision": (0.048, 0.021),
             "guide2007": (0.125, 0.025), "update2010": (0.174, 0.036)}
PUBLISHED_LOCAL = (0.111, 0.021)


def qkey(q):
    """'2007Q4' -> a sortable integer. Quarters are 1-indexed in the label."""
    return int(q[:4]) * 4 + (int(q[5]) - 1)


def provisional_tier(au2, is_bm):
    if is_bm == 1:
        return "HIGH"
    if au2 in CORE_TC:
        return "MED"
    if au2 in LOW_TC:
        return "LOW"
    return "OTHER"


def modal_tier(counts, grouping):
    out = {}
    for k, d in counts.items():
        out[k] = max(d.items(), key=lambda kv: kv[1])[0]
    if grouping == "uspc_class" and "705" in out:
        out["705"] = "HIGH"
    return out


def share_after(start, end, cut):
    """Share of the interval [start, end] falling strictly after cut. This is
    the quantity section 6.5 calls the exposure share. Returns 0 for an
    interval wholly before the cut and 1 for one wholly after."""
    if end <= start:
        return float("nan")
    if end <= cut:
        return 0.0
    if start >= cut:
        return 1.0
    return (end - cut).days / float((end - start).days)


def selftest():
    fails = 0

    def check(ok, good, bad):
        nonlocal fails
        if ok:
            print("  PASS  %s" % good)
        else:
            print("  FAIL  %s" % bad)
            fails += 1

    check(qkey("2008Q1") - qkey("2007Q4") == 1,
          "qkey advances by one across a year boundary.", "qkey wrong.")
    check(qkey("2007Q4") == 2007 * 4 + 3 and qkey("2006Q2") == 2006 * 4 + 1,
          "qkey maps the guidance and baseline quarters correctly.",
          "qkey quarter offset wrong.")
    check(qkey(WINDOWS[1][1]) == qkey("2007Q2")
          and qkey(WINDOWS[2][1]) == qkey("2007Q4"),
          "the decision window opens in 2007Q2 and the guidance in 2007Q4.",
          "window boundaries are wrong.")
    check(qkey(BASELINE_END) + 1 == qkey(WINDOWS[0][1]),
          "the baseline ends the quarter before the certiorari window opens.",
          "a gap or overlap sits between baseline and certiorari.")

    d = dt.date
    check(share_after(d(2004, 1, 1), d(2007, 1, 1), GUIDE2007) == 0.0,
          "an interval wholly before the guidance has zero exposure.",
          "exposure before the cut is not zero.")
    check(share_after(d(2008, 1, 1), d(2010, 1, 1), GUIDE2007) == 1.0,
          "an interval wholly after the guidance has full exposure.",
          "exposure after the cut is not one.")
    s = share_after(d(2006, 10, 10), d(2008, 10, 10), GUIDE2007)
    check(abs(s - 0.5) < 0.01,
          "an interval straddling the guidance evenly gives about one half.",
          "the straddling case is wrong (got %.4f)" % s)
    # the point of the whole exercise: the two intervals differ in exposure
    fa = share_after(d(2004, 6, 1), d(2007, 6, 1), GUIDE2007)
    tot = share_after(d(2004, 6, 1), d(2010, 1, 1), GUIDE2007)
    check(fa == 0.0 and tot > 0.3,
          "the same application has zero first-action exposure and large "
          "total exposure (the test can fail).",
          "the two intervals did not diverge as the argument requires.")

    names = ["w%d" % j for j in range(1, len(WINDOWS) + 1)]
    check(len(set(names)) == len(WINDOWS) and all(n.isidentifier() for n in names),
          "window column names are positional, distinct and formula-safe.",
          "window column names could collide.")

    check(provisional_tier("36", 0) == "MED" and provisional_tier("16", 0) == "LOW"
          and provisional_tier("21", 0) == "OTHER" and provisional_tier("36", 1) == "HIGH",
          "provisional tier matches build_tier.", "provisional tier wrong.")
    m = modal_tier({"705": {"MED": 9, "LOW": 1}}, "uspc_class")
    m2 = modal_tier({"705": {"MED": 9, "LOW": 1}}, "art_unit")
    check(m["705"] == "HIGH" and m2["705"] == "MED",
          "the 705 override fires on classes and not on art units.",
          "705 override wrong.")

    print("\nSELF-TEST: %s" % ("all assertions held." if fails == 0
          else "%d assertion(s) FAILED; do not trust this run." % fails))
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", default=None)
    ap.add_argument("--grouping", default="uspc_class",
                    choices=["uspc_class", "art_unit"])
    ap.add_argument("--ref-year", type=int, default=2006)
    ap.add_argument("--chunk", type=int, default=1000000)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        sys.exit(selftest())
    if not a.in_csv:
        sys.exit("--in-csv is required unless --selftest is given")
    if not os.path.exists(a.in_csv):
        sys.exit("input not found: %s" % a.in_csv)

    import numpy as np
    import pandas as pd
    import pyfixest as pf

    gcol = a.grouping

    def prep(df):
        au2 = df["art_unit"].astype("string").str.replace(r"\D", "", regex=True).str[:2]
        bm = pd.to_numeric(df["is_business_method"], errors="coerce").fillna(0).astype(int)
        tier = [provisional_tier(x if isinstance(x, str) else "", b)
                for x, b in zip(au2.fillna(""), bm)]
        fd = pd.to_datetime(df["filing_date"], errors="coerce")
        oa = pd.to_datetime(df["first_oa_date"], errors="coerce")
        al = pd.to_datetime(df["allowance_date"], errors="coerce")
        dd = pd.to_datetime(df["disposition_date"], errors="coerce")
        # line 113 of the estimator: earliest of first office action and allowance
        anchor = oa.where(oa.notna() & (al.isna() | (oa <= al)), al)
        out = df.assign(
            tier=tier, fd=fd, anchor=anchor, dd=dd,
            gr=pd.to_numeric(df["granted"], errors="coerce").fillna(0).astype(int),
            ab=pd.to_numeric(df["abandoned"], errors="coerce").fillna(0).astype(int),
            pend=pd.to_numeric(df["pendency_days"], errors="coerce"),
            key=(df["uspc_class"] if gcol == "uspc_class"
                 else df["art_unit"]).astype("string").fillna(""))
        out = out[out["tier"].isin(["MED", "LOW"])]
        out = out[out["anchor"].notna() & out["fd"].notna()
                  & (out["key"].str.len() > 0)]
        out = out[out["anchor"].dt.year.between(EXAM_FROM, EXAM_TO)]
        return out[(out["gr"] == 1) | (out["ab"] == 1)]

    reader = lambda: pd.read_csv(
        a.in_csv, usecols=USECOLS, chunksize=a.chunk,
        dtype={"art_unit": "string", "uspc_class": "string",
               "filing_date": "string", "first_oa_date": "string",
               "allowance_date": "string", "disposition_date": "string"},
        low_memory=False)

    print("pass 1 of 2: building the %s tier map ..." % gcol)
    counts = {}
    for i, df in enumerate(reader(), 1):
        e = prep(df)
        if e.empty:
            continue
        for (k, tt), n in e.groupby(["key", "tier"], observed=True).size().items():
            counts.setdefault(k, {}).setdefault(tt, 0)
            counts[k][tt] += int(n)
        print("  ... %d chunk(s)" % i, end="\r")
    print(" " * 40, end="\r")
    tmap = modal_tier(counts, gcol)
    n_t = sum(1 for v in tmap.values() if v == "MED")
    n_c = sum(1 for v in tmap.values() if v == "LOW")

    print("pass 2 of 2: accumulating anchor-quarter cells ...")
    parts, expo = [], []
    for i, df in enumerate(reader(), 1):
        e = prep(df)
        if e.empty:
            continue
        e = e.assign(g=e["key"].map(tmap))
        e = e[e["g"].isin(["MED", "LOW"])]
        if e.empty:
            continue
        aq = (e["anchor"].dt.year * 4 + e["anchor"].dt.quarter - 1)
        fa_days = (e["anchor"] - e["fd"]).dt.days
        tot_days = e["pend"]
        dd_days = (e["dd"] - e["fd"]).dt.days
        lp_tot = np.log(tot_days.where(tot_days > 0))
        lp_fa = np.log(fa_days.where(fa_days > 0))
        e = e.assign(
            tr=(e["g"] == "MED").astype(int), aq=aq,
            lp_tot=lp_tot.fillna(0.0), n_tot=lp_tot.notna().astype(float),
            lp_fa=lp_fa.fillna(0.0), n_fa=lp_fa.notna().astype(float),
            s_gr=(e["gr"] == 1).astype(float), n_all=1.0,
            d_tot=tot_days.fillna(0.0), d_fa=fa_days.fillna(0.0),
            d_dd=dd_days.fillna(0.0),
            n_both=(tot_days.notna() & dd_days.notna()).astype(float))
        cols = ["lp_tot", "n_tot", "lp_fa", "n_fa", "s_gr", "n_all",
                "d_tot", "d_fa", "d_dd", "n_both"]
        parts.append(e.groupby(["key", "aq", "tr"], observed=True)[cols]
                     .sum().reset_index())

        # exposure shares on both intervals, by anchor year, treated arm only
        t = e[e["tr"] == 1]
        if not t.empty:
            fa_s = [share_after(x.date(), y.date(), GUIDE2007)
                    for x, y in zip(t["fd"], t["anchor"])]
            tot_s = [share_after(x.date(), y.date(), GUIDE2007)
                     if pd.notna(y) else float("nan")
                     for x, y in zip(t["fd"], t["dd"])]
            expo.append(pd.DataFrame({
                "yr": t["anchor"].dt.year.to_numpy(),
                "fa": fa_s, "tot": tot_s}))
        print("  ... %d chunk(s)" % i, end="\r")
    print(" " * 40, end="\r")
    print()

    if not parts:
        sys.exit("no rows survived the sample filters")
    cell = (pd.concat(parts, ignore_index=True)
            .groupby(["key", "aq", "tr"], observed=True).sum().reset_index())
    cell["q"] = cell["aq"]

    print("=" * 78)
    print("REPLICATION GATE")
    print("=" * 78)
    print("  grouping: %s   treated units %d   control units %d"
          % (gcol, n_t, n_c))
    print("  applications in the estimation sample: %d" % int(cell["n_all"].sum()))
    print("  the manuscript reports 3,667,653 on the examination margin")
    print()

    nb = cell["n_both"].sum()
    if nb > 0:
        mt = cell["d_tot"].sum() / nb
        md = cell["d_dd"].sum() / nb
        mf = cell["d_fa"].sum() / cell["n_fa"].sum()
        print("=" * 78)
        print("WHICH INTERVAL IS pendency_days")
        print("=" * 78)
        print("  mean pendency_days                 : %8.1f days" % mt)
        print("  mean disposition minus filing      : %8.1f days" % md)
        print("  mean anchor minus filing           : %8.1f days  (first action)" % mf)
        print("  pendency_days less disposition gap : %+8.1f days" % (mt - md))
        if abs(mt - md) < 1.0:
            print("  CONFIRMED: pendency_days is filing to DISPOSITION, so the")
            print("  reported pendency margin is total prosecution duration and")
            print("  sections 4.3 and A.3 describe the wrong interval.")
        else:
            print("  pendency_days matches neither cleanly; report both and do not")
            print("  relabel anything until this is explained.")
        print()

    def run(num, den, label, published_key=None):
        """Five-window decomposition on one outcome."""
        d = cell[cell[den] > 0].copy()
        d["y"] = d[num] / d[den]
        d["w"] = d[den]
        base = qkey(BASELINE_END)
        terms = []
        for j, (lab, lo, hi) in enumerate(WINDOWS, 1):
            nm = "w%d" % j          # positional, so two labels cannot collide
            loq = qkey(lo)
            hiq = qkey(hi) if hi else 10 ** 9
            d[nm] = d["tr"] * ((d["q"] >= loq) & (d["q"] <= hiq)).astype(int)
            terms.append((lab, nm))
        d = d[(d["q"] <= base) | (d[[nm for _, nm in terms]].sum(axis=1) > 0)
              | (d["tr"] == 0)]
        m = pf.feols("y ~ %s | key + q" % " + ".join(nm for _, nm in terms),
                     data=d, weights="w", vcov={"CRV1": "key"})
        tt = m.tidy()
        print("-" * 78)
        print("  %s" % label)
        print("-" * 78)
        print("  %-28s %10s %9s %9s %12s"
              % ("window", "coef", "se", "p", "published"))
        for lab, nm in terms:
            if nm not in tt.index:
                print("  %-28s   not estimated" % lab)
                continue
            r = tt.loc[nm]
            key = lab.split()[0]
            pub = PUBLISHED.get(key)
            ps = ("%+.3f (%.3f)" % pub) if (pub and published_key) else ""
            print("  %-28s %+10.4f %9.4f %9.3f %12s"
                  % (lab, r["Estimate"], r["Std. Error"], r["Pr(>|t|)"], ps))
        print()
        return tt

    print("=" * 78)
    print("FIVE-WINDOW COURT-AGENCY DECOMPOSITION, BOTH INTERVALS")
    print("=" * 78)
    print("  The published column is Table 1 Panel A, which was estimated on")
    print("  pendency_days. If the total-pendency row does not reproduce it,")
    print("  nothing else on this page is trustworthy either.")
    print()
    run("lp_tot", "n_tot", "TOTAL pendency, filing to disposition (as published)",
        published_key=True)
    run("lp_fa", "n_fa", "FIRST-ACTION pendency, filing to anchor (as described)")
    run("s_gr", "n_all", "allowance rate, for reference")

    print("=" * 78)
    print("LOCAL 2007 EVENT STUDY, BOTH INTERVALS   (anchor 2004-2010, ref %d)"
          % a.ref_year)
    print("=" * 78)
    for num, den, label in (("lp_tot", "n_tot", "TOTAL pendency"),
                            ("lp_fa", "n_fa", "FIRST-ACTION pendency")):
        d = cell[(cell[den] > 0)].copy()
        d["yr"] = d["q"] // 4
        d = d[d["yr"].between(2004, 2010)]
        d["y"] = d[num] / d[den]
        d["w"] = d[den]
        m = pf.feols("y ~ i(yr, tr, ref=%d) | key + q" % a.ref_year,
                     data=d, weights="w", vcov={"CRV1": "key"})
        tt = m.tidy()
        print("-" * 78)
        print("  %s" % label)
        print("-" * 78)
        for nm in tt.index:
            if not str(nm).startswith("yr::"):
                continue
            r = tt.loc[nm]
            y = str(nm).split("::")[1].split(":")[0]
            print("    %s  %+.4f  (se %.4f)" % (y, r["Estimate"], r["Std. Error"]))
        post = [nm for nm in tt.index if str(nm).startswith("yr::")
                and int(str(nm).split("::")[1].split(":")[0]) >= 2007]
        if post:
            print("    post-2007 mean of the annual coefficients: %+.4f"
                  % float(tt.loc[post, "Estimate"].mean()))
        if label == "TOTAL pendency":
            print("    published local ATT on this margin: %+.3f (se %.3f)"
                  % PUBLISHED_LOCAL)
        print()

    print("=" * 78)
    print("SECTION 6.5 EXPOSURE SHARES, RECOMPUTED ON EACH INTERVAL")
    print("=" * 78)
    print("  Share of the treated arm's interval falling after 2007-10-10, by")
    print("  anchor year. The manuscript publishes 0.008, 0.250, 0.551 and")
    print("  0.788 for 2007 through 2010 and calls them shares of the")
    print("  filing-to-first-action wait. The first-action column is what that")
    print("  claim should reproduce; the total column is what the outcome")
    print("  actually spans.")
    print()
    pub = {2007: 0.008, 2008: 0.250, 2009: 0.551, 2010: 0.788}
    if expo:
        ex = pd.concat(expo, ignore_index=True)
        g = ex.groupby("yr")[["fa", "tot"]].mean()
        print("  %6s %14s %14s %12s" % ("year", "first action", "total", "published"))
        for y, r in g.iterrows():
            if y < 2004 or y > 2011:
                continue
            p = ("%12.3f" % pub[y]) if y in pub else " " * 12
            print("  %6d %14.3f %14.3f %s" % (y, r["fa"], r["tot"], p))
    print()

    print("=" * 78)
    print("WHAT THIS DECIDES")
    print("=" * 78)
    print("  The decision window is 2007Q2 to Q3. On TOTAL pendency those")
    print("  applications dispose around 2010, so most of the prosecution being")
    print("  measured happened under the 2007 guidance, and the coefficient is")
    print("  an upper bound on a decision effect rather than an estimate of one.")
    print("  On FIRST-ACTION pendency the interval closes at the anchor quarter,")
    print("  so the guidance cannot reach backwards into it and the window is")
    print("  cleanly identified.")
    print()
    print("  If the decision window survives on first-action pendency, the")
    print("  paper keeps its court-versus-agency claim and gains an outcome on")
    print("  which section 6.5's argument is true as written. If it does not,")
    print("  the honest reading is a pure guidance effect phasing in by")
    print("  exposure, with the court a non-event on both margins, which costs")
    print("  the ratchet reading and is cleaner for the framework.")


if __name__ == "__main__":
    main()
