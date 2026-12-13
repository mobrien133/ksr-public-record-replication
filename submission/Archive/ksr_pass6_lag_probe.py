r"""
ksr_pass6_lag_probe.py
Measures the filing-to-first-action lag, which decides how section 2.3's
"the break dates to the action" should be read on the pendency margin.

THE QUESTION
  Pendency is days from filing to first action, and each observation is dated
  at the FIRST ACTION (exam_anchor = earliest of first_oa_date, allowance_date;
  ksr_03_estimate.py line 113). So an application first-actioned in quarter t
  accrued its entire pendency BEFORE t.

  A guidance issued at t therefore cannot lengthen the pendency of anything
  already actioned at t. It can only act through two channels:

    (a) the tail of the wait. For an application filed in 2005 and
        first-actioned in 2008, only the post-October-2007 slice of its wait
        was spent under the new standard.
    (b) the queue. Harder first actions mean fewer dispositions per
        examiner-hour, so the applications that reach first action later are
        older ones drawn from a lengthening backlog.

  Both are real and (b) is arguably the more interesting mechanism, but the
  manuscript describes a per-application cost effect and dates the break to the
  action. If the median lag is two to three years, the observed build from
  +0.053 in 2007 to +0.147 in 2010 is partly mechanical: each successive cohort
  has a larger share of its wait exposed to the new standard, so a rising path
  is what a one-time cost shift PRODUCES on this outcome, not evidence of an
  effect that grew.

  That does not undo the result. It changes what the result is evidence for,
  and it predicts the shape the paper observes, which is a point in its favour
  once stated.

WHAT THIS REPORTS
  1. Median and quartile lag, in years, by first-action year, treated and
     control separately. Controls matter: if the control lag is similar, the
     differential is not driven by differing exposure windows.
  2. For each first-action-year cohort, the share of its pendency interval
     falling AFTER 2007-10-10. This is the exposure share, and it should rise
     monotonically across 2007 to 2010 if the build is mechanical.
  3. A COUNT CROSS-CHECK. The treated application count on the examination
     margin must land near 3,667,653, the figure the manuscript reports for
     --treated-tcs 36,37. If it does not, this script's tier replication is
     wrong and nothing else it prints should be believed.

LOCKED DESIGN DECISIONS
  1. READ-ONLY and streaming. The panel is 2.1 GB; it is read in chunks and
     never loaded whole, and nothing is written except the report.
  2. TIER LOGIC IS REPLICATED, NOT IMPORTED, and is SUSPECT until the count
     cross-check passes. Version 1 of this script FAILED that check at 35.4%
     (2,368,734 against 3,667,653) because it treated tier as an
     application-level art-unit property. It is not. build_tier assigns a
     provisional tier per application, but group_tier then takes the MODAL
     tier per USPC CLASS and every application in that class inherits it, with
     705 forced to HIGH. run_exam also keeps only DISPOSED applications,
     (granted == 1) | (abandoned == 1). Version 2 replicates both steps, which
     needs two passes: one to build the class-to-tier map, one to accumulate.
     Two cross-checks now guard it: the application count (3,667,653) and the
     class counts (311 treated, 133 control).
  3. NO ESTIMATION. This is a descriptive probe. It settles a question about
     what the outcome measures; it does not re-estimate anything.

USAGE (single line, no caret continuation):
  python ksr_pass6_lag_probe.py --selftest
  python ksr_pass6_lag_probe.py --in-csv "E:\Storage\Google Drive\Dissertation\KSR\ksr_app_level.csv"
"""
import argparse
import os
import sys

GUIDANCE = "2007-10-10"   # 72 FR 57526
TREATED_TC = {"36", "37"}
CONTROL_TC = {"16", "17"}
YEARS = list(range(2003, 2015))

USECOLS = ["art_unit", "uspc_class", "is_business_method", "granted",
           "abandoned", "first_oa_date", "allowance_date", "pendency_days"]
EXAM_FROM, EXAM_TO = 2003, 2025


def provisional_tier(au2, is_bm):
    """Mirrors build_tier(df, "36,37"): LOW for 16/17, MED for the treated TC
    prefixes, OTHER for everything else, then HIGH wherever the business-method
    flag is set. HIGH is excluded from this contrast."""
    if is_bm == 1:
        return "HIGH"
    if au2 in TREATED_TC:
        return "MED"
    if au2 in CONTROL_TC:
        return "LOW"
    return "OTHER"


def modal_tier(counts):
    """Modal tier per class from a {class: {tier: n}} table, 705 forced HIGH.
    Mirrors group_tier."""
    out = {}
    for cls, d in counts.items():
        out[cls] = max(d.items(), key=lambda kv: kv[1])[0]
    if "705" in out:
        out["705"] = "HIGH"
    return out


def exposure_share(anchor_days, pend_days, guide_days):
    """Share of the [filing, first action] interval falling after the guidance.

    filing = anchor - pendency. Returns 0 if the whole interval precedes the
    guidance, 1 if it entirely follows it, else the fraction after.
    """
    if pend_days is None or pend_days <= 0:
        return None
    filed = anchor_days - pend_days
    if anchor_days <= guide_days:
        return 0.0
    if filed >= guide_days:
        return 1.0
    return (anchor_days - guide_days) / float(pend_days)


def selftest():
    fails = 0

    if (provisional_tier("36", 0) == "MED" and provisional_tier("16", 0) == "LOW"
            and provisional_tier("21", 0) == "OTHER"):
        print("  PASS  provisional tier: 36/37 MED, 16/17 LOW, others OTHER.")
    else:
        print("  FAIL  provisional tier mapping is wrong."); fails += 1

    if provisional_tier("36", 1) == "HIGH":
        print("  PASS  the business-method flag overrides to HIGH.")
    else:
        print("  FAIL  business-method override missing."); fails += 1

    m = modal_tier({"123": {"MED": 90, "OTHER": 10}, "705": {"MED": 99, "LOW": 1}})
    if m["123"] == "MED":
        print("  PASS  a class takes its modal tier, so minority art units follow it.")
    else:
        print("  FAIL  modal tier is wrong."); fails += 1
    if m["705"] == "HIGH":
        print("  PASS  class 705 is forced HIGH regardless of its mode.")
    else:
        print("  FAIL  705 override missing."); fails += 1

    m2 = modal_tier({"999": {"LOW": 7, "MED": 3}})
    if m2["999"] == "LOW":
        print("  PASS  the modal rule can return LOW (the test can fail).")
    else:
        print("  FAIL  modal rule never returns LOW."); fails += 1

    g = 1000
    # entirely before the guidance
    if exposure_share(900, 300, g) == 0.0:
        print("  PASS  an interval entirely before the guidance scores 0.")
    else:
        print("  FAIL  pre-guidance interval mis-scored."); fails += 1
    # entirely after
    if exposure_share(1500, 300, g) == 1.0:
        print("  PASS  an interval entirely after the guidance scores 1.")
    else:
        print("  FAIL  post-guidance interval mis-scored."); fails += 1
    # straddling: filed at 900, actioned at 1200, guidance at 1000 -> 200/300
    v = exposure_share(1200, 300, g)
    if v is not None and abs(v - (200 / 300.0)) < 1e-9:
        print("  PASS  a straddling interval scores its post-guidance fraction.")
    else:
        print("  FAIL  straddling interval scored %r." % v); fails += 1
    # the test must be able to fail
    if exposure_share(1200, 300, g) != 1.0:
        print("  PASS  the straddling case is distinguished from full exposure.")
    else:
        print("  FAIL  straddling and full exposure are not distinguished."); fails += 1
    if exposure_share(1200, 0, g) is None:
        print("  PASS  a nonpositive pendency returns None rather than dividing by zero.")
    else:
        print("  FAIL  nonpositive pendency not guarded."); fails += 1

    print("\nSELF-TEST: %s" % ("all assertions held." if fails == 0
          else "%d assertion(s) FAILED; do not trust this run." % fails))
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", default=None)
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

    guide = pd.Timestamp(GUIDANCE)

    def eligible(df):
        """The run_exam sample: provisional tier in MED/LOW, disposed, a
        first-action anchor inside the examination window, a nonempty class."""
        au2 = df["art_unit"].astype("string").str.replace(r"\D", "", regex=True).str[:2]
        bm = pd.to_numeric(df["is_business_method"], errors="coerce").fillna(0).astype(int)
        tier = [provisional_tier(x if isinstance(x, str) else "", b)
                for x, b in zip(au2.fillna(""), bm)]
        anchor = pd.to_datetime(df["first_oa_date"].fillna(df["allowance_date"]),
                                errors="coerce")
        gr = pd.to_numeric(df["granted"], errors="coerce").fillna(0).astype(int)
        ab = pd.to_numeric(df["abandoned"], errors="coerce").fillna(0).astype(int)
        cls = df["uspc_class"].astype("string").fillna("")
        out = df.assign(tier=tier, anchor=anchor, cls=cls,
                        pend=pd.to_numeric(df["pendency_days"], errors="coerce"))
        out = out[out["tier"].isin(["MED", "LOW"])]
        out = out[(gr.loc[out.index] == 1) | (ab.loc[out.index] == 1)]
        out = out[out["anchor"].notna() & (out["cls"].str.len() > 0)]
        out = out.assign(ay=out["anchor"].dt.year)
        return out[(out["ay"] >= EXAM_FROM) & (out["ay"] <= EXAM_TO)]

    # ---- pass 1: class -> tier counts --------------------------------------
    print("pass 1 of 2: building the class-to-tier map ...")
    counts = {}
    n = 0
    for df in pd.read_csv(a.in_csv, usecols=USECOLS, chunksize=a.chunk,
                          dtype={"art_unit": "string", "uspc_class": "string",
                                 "first_oa_date": "string",
                                 "allowance_date": "string"},
                          low_memory=False):
        n += 1
        e = eligible(df)
        if e.empty:
            continue
        for (c, tr), k in e.groupby(["cls", "tier"], observed=True).size().items():
            counts.setdefault(c, {}).setdefault(tr, 0)
            counts[c][tr] += int(k)
        print("  ... %d chunk(s)" % n, end="\r")
    print(" " * 40, end="\r")

    cls_tier = modal_tier(counts)
    n_treat_cls = sum(1 for v in cls_tier.values() if v == "MED")
    n_ctrl_cls = sum(1 for v in cls_tier.values() if v == "LOW")

    # ---- pass 2: lags and exposure -----------------------------------------
    print("pass 2 of 2: accumulating lags ...")
    lags, expo = {}, {}
    total = {"treated": 0, "control": 0}
    n = 0
    for df in pd.read_csv(a.in_csv, usecols=USECOLS, chunksize=a.chunk,
                          dtype={"art_unit": "string", "uspc_class": "string",
                                 "first_oa_date": "string",
                                 "allowance_date": "string"},
                          low_memory=False):
        n += 1
        e = eligible(df)
        if e.empty:
            continue
        g = e["cls"].map(cls_tier)
        e = e.assign(gtier=g)
        e = e[e["gtier"].isin(["MED", "LOW"])]
        if e.empty:
            continue
        e = e.assign(grp=np.where(e["gtier"] == "MED", "treated", "control"))
        for tier in ("treated", "control"):
            s0 = e[e["grp"] == tier]
            total[tier] += len(s0)
            s0 = s0[s0["pend"].notna() & (s0["pend"] > 0)]
            for y in YEARS:
                s = s0[s0["ay"] == y]
                if s.empty:
                    continue
                lags.setdefault((tier, y), []).append(s["pend"].to_numpy())
                ad = (s["anchor"] - guide).dt.days.to_numpy()
                pv = s["pend"].to_numpy()
                expo.setdefault((tier, y), []).append(
                    np.where(ad <= 0, 0.0, np.where(ad >= pv, 1.0, ad / pv)))
        print("  ... %d chunk(s)" % n, end="\r")
    print(" " * 40, end="\r")
    print()

    print("=" * 78)
    print("CROSS-CHECKS (this script is unreliable if either fails)")
    print("=" * 78)
    combined = total["treated"] + total["control"]
    print("  treated applications  : %s" % format(total["treated"], ","))
    print("  control applications  : %s" % format(total["control"], ","))
    print("  COMBINED, first action %d-%d : %s"
          % (EXAM_FROM, EXAM_TO, format(combined, ",")))
    print("  manuscript apps=            : 3,667,653")
    print()
    print("  NOTE. The manuscript's apps= figure is len(sub) in run_exam, which is")
    print("  the combined treated-and-control sample. Comparing treated alone")
    print("  against it was the defect in the previous two versions of this check.")
    print()
    print("  treated USPC classes : %d   manuscript: 311" % n_treat_cls)
    print("  control USPC classes : %d   manuscript: 133" % n_ctrl_cls)
    print("  class total          : %d   manuscript: 444" % (n_treat_cls + n_ctrl_cls))
    d = abs(combined - 3667653) / 3667653.0 if combined else 1.0
    print("  relative difference on applications : %.2f%%" % (100 * d))
    cls_ok = (n_treat_cls + n_ctrl_cls) == 444 and abs(n_treat_cls - 311) <= 1
    print()
    ok = (d <= 0.02) and cls_ok
    print("  VERDICT: %s" % ("replication matches; the tables below are usable."
          if ok else "does NOT match. Report the discrepancy, not the lags."))
    if cls_ok and n_treat_cls != 311:
        print("  A one-class difference with the class total intact is a tie-break")
        print("  in the modal rule, not a logic error; it moves ~0.2%% of classes.")
    print()

    print("=" * 78)
    print("FILING TO FIRST ACTION LAG, IN YEARS, BY FIRST-ACTION YEAR")
    print("=" * 78)
    print("  %-6s %-9s %10s %8s %8s %8s" % ("year", "tier", "n", "p25", "median", "p75"))
    for y in YEARS:
        for tier in ("treated", "control"):
            arrs = lags.get((tier, y))
            if not arrs:
                continue
            v = np.concatenate(arrs) / 365.25
            print("  %-6d %-9s %10s %8.2f %8.2f %8.2f"
                  % (y, tier, format(len(v), ","), np.percentile(v, 25),
                     np.median(v), np.percentile(v, 75)))
    print()
    print("=" * 78)
    print("SHARE OF THE PENDENCY INTERVAL FALLING AFTER 2007-10-10")
    print("=" * 78)
    print("  %-6s %-9s %10s %10s" % ("year", "tier", "n", "mean share"))
    for y in YEARS:
        for tier in ("treated", "control"):
            arrs = expo.get((tier, y))
            if not arrs:
                continue
            v = np.concatenate(arrs)
            print("  %-6d %-9s %10s %10.3f" % (y, tier, format(len(v), ","), float(np.mean(v))))
    print()
    print("  Compare against the estimated 2007 rung path:")
    print("    2007 +0.053   2008 +0.085   2009 +0.125   2010 +0.147")


if __name__ == "__main__":
    main()
