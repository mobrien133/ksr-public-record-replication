"""ksr_12_levels.py  (K9)

Why: on the full lead window the filing-cohort allowance differential is not flat before
the reference cohort. The 2001Q1 to 2002Q1 cohorts sit 2 to 5 points below the 2003Q4
reference, so the differential rises, peaks at the reference, and then falls. The event
study cannot say which arm moved or where. This script prints the levels. No estimation.

Uses the panel builder of ksr_08_date_scan.py with art-unit grouping, so the sample is the
filing-cohort sample (pre-examination abandonments dropped, modal tier by art unit).

Prints and writes KSR/_records/levels.txt and KSR/_records/levels_*.csv:
  A. Allowance rate and mean log pendency by filing half-year, 2001H1 to 2010H1, for each
     Technology Center (1600, 1700, 3600, 3700) and each arm, with counts.
  B. The treated-minus-control gap by half-year, and the same gap with Technology Center
     3600 removed, with 3700 removed, with 1600 removed, and with 1700 removed.
  C. By three-digit work group: allowance in the early cohorts (2001Q1 to 2002Q1), the
     reference cohorts (2002Q2 to 2003Q4) and the late cohorts (2007Q4 to 2010Q2), the two
     changes, and counts. Sorted by the size of the early-to-reference change.
Gate: disposed applications in filing quarters 2002Q2 to 2010Q2 must equal 1,212,103
  (KSR/_records/cohort_counts_art_unit.txt).
Run from the repository folder (PowerShell), about 2 minutes:
  python KSR\\ksr_12_levels.py --in-csv "E:\\Storage\\Google Drive\\Dissertation\\KSR\\ksr_app_level.csv"
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("ds", os.path.join(HERE, "ksr_08_date_scan.py"))
ds = importlib.util.module_from_spec(spec)
sys.path.insert(0, HERE)
spec.loader.exec_module(ds)
kc = ds.kc
GATE = 1212103
Q = lambda y, q: y * 4 + q - 1          # quarter index used by the builder


def rate(x):
    n = x["n_disp"].sum()
    return (x["s_grant"].sum() / n if n > 0 else np.nan), int(n)


def lpend(x):
    n = x["n_lpend"].sum()
    return x["s_lpend"].sum() / n if n > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", required=True)
    ap.add_argument("--chunk", type=int, default=1000000)
    ap.add_argument("--no-gate", action="store_true", help="for the small sample file only")
    a = ap.parse_args()
    reader = lambda: pd.read_csv(
        a.in_csv, usecols=kc.USECOLS, chunksize=a.chunk,
        dtype={"art_unit": "string", "uspc_class": "string", "filing_date": "string",
               "first_oa_date": "string", "disposition_date": "string"}, low_memory=False)
    cell, oa, n_t, n_c = ds.build(reader, "art_unit")
    d = cell[(cell["qi"] >= Q(2001, 1)) & (cell["qi"] <= Q(2010, 2))].copy()
    d["key"] = d["key"].astype(str).str.replace(r"\D", "", regex=True)
    d["tc"] = d["key"].str[:2]
    d["wg"] = d["key"].str[:3]
    d["hy"] = (d["qi"] // 4).astype(int).astype(str) + "H" + ((d["qi"] % 4) // 2 + 1).astype(int).astype(str)
    out = []

    def w(s=""):
        print(s, flush=True)
        out.append(s)

    got = int(d.loc[d["qi"] >= Q(2002, 2), "n_disp"].sum())
    ok = a.no_gate or got == GATE
    w("ksr_12_levels.py  input %s" % a.in_csv)
    w("GATE disposed applications 2002Q2 to 2010Q2: %d against %d: %s"
      % (got, GATE, "skipped" if a.no_gate else ("PASS" if ok else "FAIL")))
    hys = sorted(d["hy"].unique())
    tcs = sorted(d["tc"].unique())

    w("\nA. ALLOWANCE RATE BY FILING HALF-YEAR (granted among disposed), then mean log pendency")
    w("  half   " + "".join("  TC%s00      n" % t for t in tcs) + "   more exp.  less exp.")
    rowsA = []
    for h in hys:
        x = d[d["hy"] == h]
        s = "  %s " % h
        rec = {"half": h}
        for t in tcs:
            r, n = rate(x[x["tc"] == t])
            s += "  %6.3f %7d" % (r, n)
            rec["allow_tc%s" % t], rec["n_tc%s" % t] = r, n
        rt, _ = rate(x[x["tr"] == 1])
        rc, _ = rate(x[x["tr"] == 0])
        rec["allow_treated"], rec["allow_control"] = rt, rc
        w(s + "     %6.3f     %6.3f" % (rt, rc))
        rowsA.append(rec)
    w("  mean log pendency")
    for h, rec in zip(hys, rowsA):
        x = d[d["hy"] == h]
        s = "  %s " % h
        for t in tcs:
            v = lpend(x[x["tc"] == t])
            rec["lpend_tc%s" % t] = v
            s += "  %6.3f        " % v
        rec["lpend_treated"], rec["lpend_control"] = lpend(x[x["tr"] == 1]), lpend(x[x["tr"] == 0])
        w(s + "     %6.3f     %6.3f" % (rec["lpend_treated"], rec["lpend_control"]))

    w("\nB. ALLOWANCE GAP, more exposed minus less exposed, by filing half-year")
    w("  (raw gap of pooled rates; not the regression, which has unit and quarter effects)")
    w("  half       all   no 3600   no 3700   no 1600   no 1700")
    rowsB = []
    for h in hys:
        x = d[d["hy"] == h]
        rec = {"half": h}
        s = "  %s " % h
        for lab, drop in [("all", None), ("no36", "36"), ("no37", "37"), ("no16", "16"), ("no17", "17")]:
            y = x if drop is None else x[x["tc"] != drop]
            g = rate(y[y["tr"] == 1])[0] - rate(y[y["tr"] == 0])[0]
            rec[lab] = g
            s += "  %+7.3f" % g
        w(s)
        rowsB.append(rec)

    w("\nC. BY WORK GROUP: allowance in early (2001Q1-2002Q1), reference (2002Q2-2003Q4) and")
    w("   late (2007Q4-2010Q2) filing cohorts; work groups with at least 500 disposed in each")
    per = {"early": (Q(2001, 1), Q(2002, 1)), "ref": (Q(2002, 2), Q(2003, 4)), "late": (Q(2007, 4), Q(2010, 2))}
    rowsC = []
    for g, x in d.groupby("wg"):
        rec = {"wg": g, "arm": "more" if x["tr"].mean() > 0.5 else "less"}
        for p, (lo, hi) in per.items():
            rec[p], rec["n_" + p] = rate(x[(x["qi"] >= lo) & (x["qi"] <= hi)])
        if min(rec["n_early"], rec["n_ref"], rec["n_late"]) >= 500:
            rec["ref_minus_early"] = rec["ref"] - rec["early"]
            rec["late_minus_ref"] = rec["late"] - rec["ref"]
            rowsC.append(rec)
    rowsC.sort(key=lambda r: -r["ref_minus_early"])
    w("  group arm    early     ref    late   ref-early  late-ref   n early    n ref   n late")
    for r in rowsC:
        w("  %s0  %-4s  %6.3f  %6.3f  %6.3f    %+7.3f   %+7.3f   %7d  %7d  %7d"
          % (r["wg"], r["arm"], r["early"], r["ref"], r["late"], r["ref_minus_early"],
             r["late_minus_ref"], r["n_early"], r["n_ref"], r["n_late"]))
    for arm in ("more", "less"):
        z = [r for r in rowsC if r["arm"] == arm]
        if z:
            wt = lambda k, nk: sum(r[k] * r[nk] for r in z) / sum(r[nk] for r in z)
            w("  %s exposed, weighted: early %.3f  ref %.3f  late %.3f"
              % (arm, wt("early", "n_early"), wt("ref", "n_ref"), wt("late", "n_late")))

    rec_dir = os.path.join(HERE, "_records")
    os.makedirs(rec_dir, exist_ok=True)
    pd.DataFrame(rowsA).to_csv(os.path.join(rec_dir, "levels_by_tc.csv"), index=False)
    pd.DataFrame(rowsB).to_csv(os.path.join(rec_dir, "levels_gap.csv"), index=False)
    pd.DataFrame(rowsC).to_csv(os.path.join(rec_dir, "levels_by_workgroup.csv"), index=False)
    with open(os.path.join(rec_dir, "levels.txt"), "w", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")
    print("wrote KSR/_records/levels.txt and three CSV files")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
