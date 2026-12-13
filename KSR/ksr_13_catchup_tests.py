"""ksr_13_catchup_tests.py  (K10)

Tests a sentence before the paper makes it. Section 5.4 of the JLEA manuscript reads the
one date result that survives every check (nothing before spring 2006) as the point at
which the exposed arts caught up with a decline already under way in the comparison arts.
That reading has implications the record can contradict. This script computes them, with
uncertainty from a cluster bootstrap that resamples units (art units or classes) within
each group. No regression is run.

Quantities, all on allowance among disposed applications by filing half-year, 2001H1 to
2010H1, filing-cohort sample (the builder of ksr_08_date_scan.py):

  A. Total decline from 2001H1 to each group's own lowest half-year, and the difference
     between the groups. "Caught up" predicts a difference near zero.
  B. The lag L (0 to 6 half-years) at which the exposed series best matches the comparison
     series shifted by L, judged by the standard deviation of the gap. A lead by the
     comparison arts predicts L > 0. The paper's wording on how long the lead is waits
     for this number.
  C. In the exposed arts alone: the mean half-year change across the cohorts with little
     exposure to the 2007 dates (2002H2 to 2004H1) against the mean change across the
     cohorts in which exposure rises (2004H1 to 2006H1). An effect of KSR predicts a
     faster decline in the second span. A decline already under way predicts no change.
     The same contrast for the comparison arts is printed for reference.
  D. The half-year at which each group is lowest, and how often the comparison arts reach
     their lowest point no later than the exposed arts.

Gate: disposed applications in filing quarters 2002Q2 to 2010Q2 must equal 1,212,103.
Check: the point estimates in A must reproduce KSR/_records/levels_by_tc.csv (art units).
Output: KSR/_records/catchup_tests_<grouping>.txt
Run from the repository folder (PowerShell), about 3 minutes each:
  python KSR\\ksr_13_catchup_tests.py --in-csv "E:\\Storage\\Google Drive\\Dissertation\\KSR\\ksr_app_level.csv" --grouping art_unit
  python KSR\\ksr_13_catchup_tests.py --in-csv "E:\\Storage\\Google Drive\\Dissertation\\KSR\\ksr_app_level.csv"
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
Q = lambda y, q: y * 4 + q - 1
HALVES = ["%dH%d" % (y, h) for y in range(2001, 2011) for h in (1, 2)][:19]
IDX = {h: i for i, h in enumerate(HALVES)}


def series(S, N):
    """S, N: units x halves arrays of grants and disposals. Returns the pooled rate."""
    return S.sum(axis=0) / N.sum(axis=0)


def stats(T, C):
    out = {}
    out["A_T"] = T[0] - T.min()
    out["A_C"] = C[0] - C.min()
    out["A_diff"] = out["A_T"] - out["A_C"]
    sds = [np.std(T[L:] - C[:len(C) - L], ddof=1) for L in range(0, 7)]
    out["B_L"] = int(np.argmin(sds))
    for L, v in enumerate(sds):
        out["B_sd%d" % L] = v
    dT, dC = np.diff(T), np.diff(C)
    a, b, c = IDX["2002H2"], IDX["2004H1"], IDX["2006H1"]
    out["C_T_early"] = dT[a:b].mean()      # changes 2003H1, 2003H2, 2004H1
    out["C_T_ramp"] = dT[b:c].mean()       # changes 2004H2 .. 2006H1
    out["C_T_diff"] = out["C_T_ramp"] - out["C_T_early"]
    out["C_C_early"] = dC[a:b].mean()
    out["C_C_ramp"] = dC[b:c].mean()
    out["C_C_diff"] = out["C_C_ramp"] - out["C_C_early"]
    out["D_T"] = int(T.argmin())
    out["D_C"] = int(C.argmin())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", required=True)
    ap.add_argument("--grouping", default="uspc_class", choices=["uspc_class", "art_unit"])
    ap.add_argument("--chunk", type=int, default=1000000)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--no-gate", action="store_true", help="for the small sample file only")
    a = ap.parse_args()
    reader = lambda: pd.read_csv(
        a.in_csv, usecols=kc.USECOLS, chunksize=a.chunk,
        dtype={"art_unit": "string", "uspc_class": "string", "filing_date": "string",
               "first_oa_date": "string", "disposition_date": "string"}, low_memory=False)
    cell, oa, n_t, n_c = ds.build(reader, a.grouping)
    d = cell[(cell["qi"] >= Q(2001, 1)) & (cell["qi"] <= Q(2010, 2))].copy()
    got = int(d.loc[d["qi"] >= Q(2002, 2), "n_disp"].sum())
    ok = a.no_gate or got == GATE
    d["hy"] = (d["qi"] // 4).astype(int).astype(str) + "H" + ((d["qi"] % 4) // 2 + 1).astype(int).astype(str)
    d["hi"] = d["hy"].map(IDX)
    arrs = {}
    for tr in (1, 0):
        x = d[d["tr"] == tr]
        keys = sorted(x["key"].astype(str).unique())
        ki = {k: i for i, k in enumerate(keys)}
        S = np.zeros((len(keys), 19))
        N = np.zeros((len(keys), 19))
        g = x.groupby([x["key"].astype(str), "hi"], observed=True)[["s_grant", "n_disp"]].sum().reset_index()
        for k, h, s, n in g.itertuples(index=False):
            S[ki[k], int(h)] = s
            N[ki[k], int(h)] = n
        arrs[tr] = (S, N)
    T, C = series(*arrs[1]), series(*arrs[0])
    pt = stats(T, C)
    rng = np.random.default_rng(a.seed)
    draws = []
    for _ in range(a.draws):
        it = rng.integers(0, arrs[1][0].shape[0], arrs[1][0].shape[0])
        ic = rng.integers(0, arrs[0][0].shape[0], arrs[0][0].shape[0])
        Tb = series(arrs[1][0][it], arrs[1][1][it])
        Cb = series(arrs[0][0][ic], arrs[0][1][ic])
        draws.append(stats(Tb, Cb))
    D = pd.DataFrame(draws)
    ci = lambda k: (D[k].quantile(0.025), D[k].quantile(0.975))
    out = []

    def w(s=""):
        print(s, flush=True)
        out.append(s)

    w("ksr_13_catchup_tests.py  grouping %s  input %s" % (a.grouping, a.in_csv))
    w("units: %d more exposed, %d less exposed; %d bootstrap draws resampling units within group; seed %d"
      % (arrs[1][0].shape[0], arrs[0][0].shape[0], a.draws, a.seed))
    w("GATE disposed applications 2002Q2 to 2010Q2: %d against %d: %s"
      % (got, GATE, "skipped" if a.no_gate else ("PASS" if ok else "FAIL")))
    w("series, more exposed: " + " ".join("%.3f" % v for v in T))
    w("series, less exposed: " + " ".join("%.3f" % v for v in C))
    lvp = os.path.join(HERE, "_records", "levels_by_tc.csv")
    if a.grouping == "art_unit" and os.path.exists(lvp) and not a.no_gate:
        lvl = pd.read_csv(lvp)
        dev = max(np.abs(T - lvl["allow_treated"].values).max(), np.abs(C - lvl["allow_control"].values).max())
        w("CHECK against levels_by_tc.csv: largest difference %.5f: %s" % (dev, "PASS" if dev < 5e-4 else "FAIL"))
        ok = ok and dev < 5e-4
    w("\nA. DECLINE FROM 2001H1 TO THE GROUP'S OWN LOWEST HALF-YEAR")
    for k, lab in [("A_T", "more exposed"), ("A_C", "less exposed"), ("A_diff", "difference")]:
        w("  %-13s %+.4f   95%% interval [%+.4f, %+.4f]" % ((lab, pt[k]) + ci(k)))
    w("\nB. LAG AT WHICH THE EXPOSED SERIES BEST MATCHES THE COMPARISON SERIES")
    w("  lag in half-years   sd of the gap   share of draws choosing this lag")
    for L in range(0, 7):
        w("  %d                   %.4f          %.3f" % (L, pt["B_sd%d" % L], (D["B_L"] == L).mean()))
    w("  point estimate of the lag: %d half-years; share of draws with lag of at least 1: %.3f; at least 4: %.3f"
      % (pt["B_L"], (D["B_L"] >= 1).mean(), (D["B_L"] >= 4).mean()))
    w("\nC. MEAN HALF-YEAR CHANGE, COHORTS BEFORE EXPOSURE (2002H2 TO 2004H1) AND AS EXPOSURE RISES (2004H1 TO 2006H1)")
    for g, lab in [("T", "more exposed"), ("C", "less exposed")]:
        w("  %-13s before %+.4f [%+.4f, %+.4f]   rising %+.4f [%+.4f, %+.4f]   rising minus before %+.4f [%+.4f, %+.4f]"
          % ((lab, pt["C_%s_early" % g]) + ci("C_%s_early" % g) + (pt["C_%s_ramp" % g],) + ci("C_%s_ramp" % g)
             + (pt["C_%s_diff" % g],) + ci("C_%s_diff" % g)))
    w("  An effect of KSR predicts a negative 'rising minus before' for the more exposed arts.")
    w("\nD. LOWEST HALF-YEAR")
    w("  more exposed: %s; less exposed: %s" % (HALVES[pt["D_T"]], HALVES[pt["D_C"]]))
    w("  share of draws in which the less exposed arts are lowest no later than the more exposed: %.3f"
      % (D["D_C"] <= D["D_T"]).mean())
    for g, lab in [("D_T", "more exposed"), ("D_C", "less exposed")]:
        vc = D[g].value_counts(normalize=True).sort_index()
        w("  %-13s " % lab + "  ".join("%s %.2f" % (HALVES[i], v) for i, v in vc.items() if v >= 0.01))
    p = os.path.join(HERE, "_records", "catchup_tests_%s.txt" % a.grouping)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")
    print("wrote " + p)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
