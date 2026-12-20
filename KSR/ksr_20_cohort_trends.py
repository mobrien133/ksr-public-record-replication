#!/usr/bin/env python3
"""
ksr_20_cohort_trends.py
K20. The filing-cohort event study for the grant rate with a linear trend for
the more exposed group, fitted on the lead window and extrapolated, on both
lead windows and under both groupings.

WHY THIS RUN EXISTS
  An Empirical Economics referee will hold the paper against Wooldridge (2025,
  Empir Econ 69:2545-2587), whose Section 8 and Walmart application show that
  group-specific linear trends can change an estimate completely when the
  pre-trend test fails. The full lead window fails that test here (Section
  5.2). The paper must report what the standard fix does to the estimate. The
  levels predict the answer: the gap widens from the 2001 cohorts to the
  cohorts of late 2002 to early 2004 and then narrows, so a line fitted to the
  leads extrapolates a gap that keeps widening, and the narrowing becomes a
  larger deviation, not a smaller one. The run tests that prediction; either
  result goes in the paper.

WHAT IT DOES
  1. Reads the cell file written by
       ksr_cohort_outcomes.py --dump-cells
     (key by filing quarter by arm, after the 95 percent completeness filter).
  2. GATE. Re-estimates the published two-period estimate on each window and
     grouping (y ~ tr:post | key + qi, weighted by disposed applications,
     clustered on the key) and stops unless it reproduces the record to four
     decimals: classes -0.0640 (0.0190) trimmed, -0.0483 (0.0180) full; art
     units -0.0650 (0.0199) trimmed, -0.0565 (0.0193) full.
  3. Re-estimates the event study without a trend and checks it against the
     record's lead test (classes chi-square 11.75 trimmed, 40.56 full; art
     units 10.08 and 32.10).
  4. Estimates the trend model
       y = a(key) + d(q) + c * tr * (k - ref) + sum_{k > ref} b(k) * tr * 1[k] + e
     The leads at or before the reference carry no dummy, so c is fitted on
     the lead window alone, and each b(k) is the deviation of the gap from
     the extrapolated line. This is the specification of the existing
     --detrend linear option in ksr_cohort_outcomes.py and the "lags only"
     estimator with cohort-specific linear trends in Wooldridge (2025, Section
     8), with one exposed group in place of several cohorts.
  5. Summarises the deviations for the fully exposed cohorts (k >= 0) as an
     application-weighted mean, the analogue of the two-period estimate, with
     a standard error from the cluster-robust covariance, and prints the
     trend slope per quarter and per year and every deviation.

LOCKED DESIGN DECISIONS
  1. Event 2007Q4 (the guidelines quarter, as in the published runs);
     reference k = -16; trimmed window k in [-22, 10]; full window k in
     [-32, 10], which the record truncates at k = -27; post ceiling k = 10,
     the quarter before the 2010 update. All as in the published runs.
  2. Grant rate only. Weights: disposed applications. Clusters: the key.
  3. No result is reported unless the gate in step 2 passes.
  4. Output to _records\\cohort_trends.txt and _records\\cohort_trends.csv.

USAGE (single line each):
  python ksr_20_cohort_trends.py --selftest
  python ksr_20_cohort_trends.py --cells-class "_records\\cells_uspc_class.csv.gz" --cells-artunit "_records\\cells_art_unit.csv.gz"
ASCII only.
"""

import argparse
import datetime as dt
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
E0 = 2007 * 4 + 3          # 2007Q4, qindex as in ksr_cohort_outcomes.py
REF = -16
KMAX = 10
WINDOWS = (("trimmed", -22), ("full", -32))
GATES = {  # (grouping, window): (estimate, se, cells, applications)
    ("uspc_class", "trimmed"): (-0.0640, 0.0190, 6438, 659005),
    ("uspc_class", "full"): (-0.0483, 0.0180, 8188, 831215),
    ("art_unit", "trimmed"): (-0.0650, 0.0199, 4948, 659005),
    ("art_unit", "full"): (-0.0565, 0.0193, 6151, 831215),
}
LEAD_CHI2 = {("uspc_class", "trimmed"): 11.75, ("uspc_class", "full"): 40.56,
             ("art_unit", "trimmed"): 10.08, ("art_unit", "full"): 32.10}


def window_frame(cells, kmin):
    d = cells.copy()
    d["k"] = d["qi"] - E0
    d = d[(d["k"] >= kmin) & (d["k"] <= KMAX) & (d["n_disp"] > 0)].copy()
    d["y"] = d["s_grant"] / d["n_disp"]
    d["w"] = d["n_disp"]
    d["key"] = d["key"].astype(str)
    return d


def two_period(pf, d):
    d2 = d[(d["k"] >= 0) | (d["k"] <= REF)].copy()
    d2["post"] = (d2["k"] >= 0).astype(int)
    m = pf.feols("y ~ tr:post | key + qi", data=d2, weights="w",
                 vcov={"CRV1": "key"})
    t = m.tidy()
    return (float(t["Estimate"].iloc[0]), float(t["Std. Error"].iloc[0]),
            len(d2), int(d2["w"].sum()))


def lead_chi2(pf, d):
    m = pf.feols("y ~ i(k, tr, ref=%d) | key + qi" % REF, data=d,
                 weights="w", vcov={"CRV1": "key"})
    names = list(m._coefnames)
    b = np.asarray(m.coef(), dtype=float)
    V = np.asarray(m._vcov, dtype=float)
    ix = []
    for j, nm in enumerate(names):
        try:
            k = int(nm[3:].split(":")[0]) if nm.startswith("k::") else None
        except ValueError:
            k = None
        if k is not None and k < REF:
            ix.append(j)
    bb, VV = b[ix], V[np.ix_(ix, ix)]
    return float(bb @ np.linalg.solve(VV, bb)), len(ix)


def trend_model(pf, d):
    dd = d.copy()
    dd["trend"] = dd["tr"] * (dd["k"] - REF)
    pk = sorted(x for x in dd["k"].unique() if x > REF)
    terms = ["trend"]
    for x in pk:
        nm = "d_m%d" % (-x) if x < 0 else "d_p%d" % x
        dd[nm] = dd["tr"] * (dd["k"] == x).astype(int)
        terms.append(nm)
    m = pf.feols("y ~ %s | key + qi" % " + ".join(terms), data=dd,
                 weights="w", vcov={"CRV1": "key"})
    names = list(m._coefnames)
    coef = m.coef()
    b = np.array([float(coef[nm]) for nm in names])
    V = np.asarray(m._vcov, dtype=float)
    kof = {}
    for x in pk:
        kof["d_m%d" % (-x) if x < 0 else "d_p%d" % x] = x
    rows = []
    for j, nm in enumerate(names):
        if nm in kof:
            rows.append((kof[nm], b[j], float(np.sqrt(V[j, j]))))
    jt = names.index("trend")
    trend = (b[jt], float(np.sqrt(V[jt, jt])))
    # application-weighted mean of the deviations for k >= 0, exposed arm
    wk = dd[(dd["tr"] == 1) & (dd["k"] >= 0)].groupby("k")["w"].sum()
    g = np.zeros(len(names))
    for j, nm in enumerate(names):
        if nm in kof and kof[nm] >= 0:
            g[j] = wk.get(kof[nm], 0.0)
    g = g / g.sum()
    mean_dev = float(g @ b)
    mean_se = float(np.sqrt(g @ V @ g))
    eq = np.array([1.0 if (nm in kof and kof[nm] >= 0) else 0.0 for nm in names])
    eq = eq / eq.sum()
    eq_dev, eq_se = float(eq @ b), float(np.sqrt(eq @ V @ eq))
    return trend, rows, (mean_dev, mean_se), (eq_dev, eq_se), len(dd)


def run(paths, out_txt, out_csv):
    import pyfixest as pf
    lines, recs = [], []

    def say(s=""):
        print(s)
        lines.append(s)

    say("# ksr_20_cohort_trends.py   run %s   pyfixest %s"
        % (dt.datetime.now().isoformat(timespec="seconds"), pf.__version__))
    ok = True
    for grouping, path in paths:
        cells = pd.read_csv(path, dtype={"key": str})
        if "grouping" in cells.columns and set(cells["grouping"]) != {grouping}:
            sys.exit("%s holds %s cells, expected %s"
                     % (path, set(cells["grouping"]), grouping))
        for wname, kmin in WINDOWS:
            d = window_frame(cells, kmin)
            say()
            say("=" * 74)
            say("%s, %s window (k from %d, data from %d, to %d)"
                % (grouping, wname, kmin, int(d["k"].min()), KMAX))
            say("=" * 74)
            if not ((d["k"] <= REF).any() and (d["k"] >= 0).any()):
                say("NOT ESTIMABLE: the cell file has no cohorts on one side of the event; "
                    "is it the full panel?")
                ok = False
                continue
            est, se, nc, na = two_period(pf, d)
            g = GATES[(grouping, wname)]
            passed = (round(est, 4) == g[0] and round(se, 4) == g[1]
                      and nc == g[2] and na == g[3])
            say("GATE two-period estimate %+.4f (%.4f) on %d cells, %d applications;"
                " record %+.4f (%.4f), %d, %d: %s"
                % (est, se, nc, na, g[0], g[1], g[2], g[3],
                   "PASS" if passed else "FAIL"))
            chi, q = lead_chi2(pf, d)
            cpass = abs(chi - LEAD_CHI2[(grouping, wname)]) < 0.01
            say("GATE lead test chi-square %.2f on %d leads; record %.2f: %s"
                % (chi, q, LEAD_CHI2[(grouping, wname)], "PASS" if cpass else "FAIL"))
            if not (passed and cpass):
                ok = False
                say("GATE FAILED: no trend result reported for this cell.")
                continue
            trend, rows, wmean, emean, n = trend_model(pf, d)
            say()
            say("Linear trend for the exposed group, fitted on k <= %d:" % REF)
            say("  slope %+.5f per quarter (%.5f), %+.4f per year"
                % (trend[0], trend[1], 4 * trend[0]))
            say("Deviation from the extrapolated trend, fully exposed cohorts (k >= 0):")
            say("  application-weighted mean %+.4f (%.4f)   [two-period estimate %+.4f]"
                % (wmean[0], wmean[1], est))
            say("  equal-weighted mean       %+.4f (%.4f)" % emean)
            say()
            say("  %5s %10s %9s" % ("k", "deviation", "se"))
            for k, b, s in sorted(rows):
                say("  %5d %+10.4f %9.4f" % (k, b, s))
                recs.append(dict(grouping=grouping, window=wname, k=k,
                                 deviation=b, se=s))
            recs.append(dict(grouping=grouping, window=wname, k="mean_w",
                             deviation=wmean[0], se=wmean[1]))
            recs.append(dict(grouping=grouping, window=wname, k="mean_eq",
                             deviation=emean[0], se=emean[1]))
            recs.append(dict(grouping=grouping, window=wname, k="slope_q",
                             deviation=trend[0], se=trend[1]))
            recs.append(dict(grouping=grouping, window=wname, k="two_period",
                             deviation=est, se=se))
    say()
    say("ALL GATES PASSED" if ok else "SOME GATES FAILED")
    os.makedirs(os.path.dirname(out_txt), exist_ok=True)
    with open(out_txt, "w", encoding="ascii", errors="replace") as fh:
        fh.write("\n".join(lines) + "\n" + ("EXIT 0" if ok else "EXIT 1") + "\n")
    pd.DataFrame(recs).to_csv(out_csv, index=False)
    return 0 if ok else 1


def selftest():
    """Synthetic cells: a gap that rises linearly in the leads and then stops.
    The trend model must recover the slope and report a deviation of the size
    the extrapolation implies."""
    try:
        import pyfixest as pf
    except Exception as e:
        print("SELF-TEST SKIPPED: pyfixest not importable (%s)" % e)
        return 1
    rng = np.random.default_rng(7)
    rows = []
    for key in range(40):
        tr = int(key < 20)
        for qi in range(E0 - 27, E0 + KMAX + 1):
            k = qi - E0
            slope = -0.004 if (tr and k <= REF) else 0.0
            gap = slope * (k - REF) if tr and k <= REF else 0.0
            y = 0.6 + 0.01 * key / 40 + 0.002 * (qi - E0) + gap + rng.normal(0, 0.002)
            n = 200
            rows.append(dict(key=str(key), qi=qi, tr=tr, n_disp=n, s_grant=y * n))
    cells = pd.DataFrame(rows)
    d = window_frame(cells, -32)
    trend, devs, wmean, emean, _ = trend_model(pf, d)
    fails = 0

    def check(c, msg):
        nonlocal fails
        print(("  PASS  " if c else "  FAIL  ") + msg)
        fails += (not c)

    check(abs(trend[0] - (-0.004)) < 0.0005, "the lead slope is recovered")
    # line through k = REF with slope -0.004 extrapolates to -0.004*(k-REF);
    # the truth is 0 after REF, so the deviation is +0.004*(k-REF)
    ks = np.arange(0, KMAX + 1)
    expect = float(np.mean(0.004 * (ks - REF)))
    check(abs(emean[0] - expect) < 0.003,
          "a gap that stops moving shows as a positive deviation of %.3f" % expect)
    check(all(abs(b - 0.004 * (k - REF)) < 0.004 for k, b, _ in devs if k >= 0),
          "every post deviation equals the extrapolation error")
    print("SELF-TEST %s" % ("PASSED" if not fails else "FAILED: %d" % fails))
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells-class", default=None)
    ap.add_argument("--cells-artunit", default=None)
    ap.add_argument("--out-txt", default=os.path.join(HERE, "_records", "cohort_trends.txt"))
    ap.add_argument("--out-csv", default=os.path.join(HERE, "_records", "cohort_trends.csv"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    paths = []
    if a.cells_class:
        paths.append(("uspc_class", a.cells_class))
    if a.cells_artunit:
        paths.append(("art_unit", a.cells_artunit))
    if not paths:
        sys.exit("give --cells-class and/or --cells-artunit")
    for _, p in paths:
        if not os.path.exists(p):
            sys.exit("not found: %s" % p)
    sys.exit(run(paths, a.out_txt, a.out_csv))


if __name__ == "__main__":
    main()
