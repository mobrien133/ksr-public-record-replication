"""ksr_11_cohort_counts.py  (K7)

Counts for the data and design sections of the reframed KSR paper. No estimation.
Uses the panel builder of ksr_08_date_scan.py unchanged, so the sample is the date scan's.

Prints and writes, for each grouping:
  applications and disposed applications in the event-study window (k from KMIN to KMAX
  around 2007Q4, quarters at least 95 percent disposed), by arm; the number of units by arm
  that contribute a disposed application in the window; the filing quarters at each end;
  and the same counts for the two-period comparison (k <= -LAG against k >= 0).
Gate: the two-period disposed count must equal 659,005, the count in
  KSR/_records/cohort_class.txt.
Output: KSR/_records/cohort_counts_<grouping>.txt
Run from the repository folder (PowerShell), about 2 minutes each:
  python KSR\\ksr_11_cohort_counts.py --in-csv "E:\\Storage\\Google Drive\\Dissertation\\KSR\\ksr_app_level.csv"
  python KSR\\ksr_11_cohort_counts.py --in-csv "E:\\Storage\\Google Drive\\Dissertation\\KSR\\ksr_app_level.csv" --grouping art_unit
"""
import argparse
import importlib.util
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("ds", os.path.join(HERE, "ksr_08_date_scan.py"))
ds = importlib.util.module_from_spec(spec)
sys.path.insert(0, HERE)
spec.loader.exec_module(ds)
kc = ds.kc
GATE = 659005


def qlabel(qi):
    return "%dQ%d" % (qi // 4, qi % 4 + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", required=True)
    ap.add_argument("--grouping", default="uspc_class", choices=["uspc_class", "art_unit"])
    ap.add_argument("--chunk", type=int, default=1000000)
    ap.add_argument("--no-gate", action="store_true", help="for the small sample file only")
    a = ap.parse_args()
    reader = lambda: pd.read_csv(
        a.in_csv, usecols=kc.USECOLS, chunksize=a.chunk,
        dtype={"art_unit": "string", "uspc_class": "string", "filing_date": "string",
               "first_oa_date": "string", "disposition_date": "string"}, low_memory=False)
    cell, oa, n_t, n_c = ds.build(reader, a.grouping)
    byq = cell.groupby("qi", observed=True)[["n_all", "n_disp"]].sum()
    keep = set(byq.index[(byq["n_disp"] / byq["n_all"]) >= ds.MIN_DISPOSED])
    d = cell[cell["qi"].isin(keep)].copy()
    d["k"] = d["qi"] - ds.E0
    win = d[(d["k"] >= ds.KMIN) & (d["k"] <= ds.KMAX)]
    two = win[(win["k"] <= -ds.LAG) | (win["k"] >= 0)]
    out = []

    def w(s=""):
        print(s, flush=True)
        out.append(s)

    def block(name, x):
        w(name)
        w("  filing quarters %s to %s (%d quarters)" % (qlabel(int(x["qi"].min())), qlabel(int(x["qi"].max())), x["qi"].nunique()))
        for tr, lab in [(1, "more exposed"), (0, "less exposed")]:
            y = x[x["tr"] == tr]
            w("  %-13s applications %9d   disposed %9d   units with a disposed application %4d"
              % (lab, int(y["n_all"].sum()), int(y["n_disp"].sum()), int(y.loc[y["n_disp"] > 0, "key"].nunique())))
        w("  %-13s applications %9d   disposed %9d   cells with a disposed application %d"
          % ("both", int(x["n_all"].sum()), int(x["n_disp"].sum()), int((x["n_disp"] > 0).sum())))

    w("ksr_11_cohort_counts.py  grouping %s  input %s" % (a.grouping, a.in_csv))
    w("units in the tier map: %d more exposed, %d less exposed" % (n_t, n_c))
    w("window k in [%d, %d] around %s, reference k = %d, threshold %.2f"
      % (ds.KMIN, ds.KMAX, qlabel(ds.E0), -ds.LAG, ds.MIN_DISPOSED))
    block("EVENT-STUDY WINDOW", win)
    block("TWO-PERIOD COMPARISON (k <= %d against k >= 0)" % -ds.LAG, two)
    got = int(two["n_disp"].sum())
    ok = a.no_gate or got == GATE
    w("GATE two-period disposed count %d against %d: %s" % (got, GATE, "skipped" if a.no_gate else ("PASS" if ok else "FAIL")))
    p = os.path.join(HERE, "_records", "cohort_counts_%s.txt" % a.grouping)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")
    print("wrote " + p)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
