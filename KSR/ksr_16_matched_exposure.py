"""ksr_16_matched_exposure.py  (K12)

K11 showed two things. First, exposure measured at final disposition is far larger than
exposure measured at first action: a quarter of the exposed-arts applications filed in
2003H2 were disposed after the decision. Second, at any filing cohort the comparison arts
are more exposed than the exposed arts, because their applications take longer. A common
decline in allowance by date of disposal would therefore reach the comparison arts' filing
cohorts first, and a difference-in-differences by filing cohort would read the interval as
an effect on the exposed arts.

Point estimates from the K11 record files support that reading: one line relates cohort
allowance to the share of the cohort disposed after the date in both groups, and the gap
between the groups at matched exposure is flat. This script puts intervals on those
statements. No regression beyond a least-squares line through 12 points per group.

Sample: as ksr_15_horizon.py (filing-cohort sample, art-unit grouping). Cohorts 2001H1 to
2006H2, the cohorts in which exposure at disposition moves from near zero to near one.

  A. By half-year and group: allowance among disposed applications and the share disposed
     after each date (certiorari, decision, guidelines).
  B. For each date: the slope of allowance on exposure, common to both groups with group
     intercepts, then separately by group, and the difference in slopes (more exposed minus
     less exposed). A differential effect of the doctrine predicts a more negative slope in
     the more exposed arts. A common decline by date of disposal predicts equal slopes.
  C. For each date: the gap between the groups at matched exposure (0.1 to 0.9, linear
     interpolation), its mean, and its change from exposure 0.2 to exposure 0.8.
  D. For reference, the gap at matched filing cohort: mean of 2002H2 to 2004H1 against
     mean of 2006H1 to 2006H2, and the change.
  Intervals: 95 percent, 2,000 draws resampling art units within group.

Gate: finally disposed applications 2002Q2 to 2010Q2 must equal 1,212,103.
Check: the group series must reproduce KSR/_records/levels_by_tc.csv and
  KSR/_records/horizon_exposure.csv to 1e-6.
Output: KSR/_records/matched_exposure.txt and matched_exposure.csv
Run from the repository folder (PowerShell), a few minutes:
  python KSR\\ksr_16_matched_exposure.py --in-csv "E:\\Storage\\Google Drive\\Dissertation\\KSR\\ksr_app_level.csv"
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location("hz", os.path.join(HERE, "ksr_15_horizon.py"))
hz = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hz)
ds, kc = hz.ds, hz.kc
GATE = 1212103
Q = lambda y, q: y * 4 + q - 1
HALVES = hz.HALVES[:12]                    # 2001H1 to 2006H2
NAMES = [nm for nm, _ in hz.DATES]
GRID = np.round(np.arange(0.1, 0.91, 0.1), 1)
DRAWS, SEED = 2000, 20261212


def slopes(aM, eM, aL, eL):
    """Common slope with group intercepts; slope by group; difference more minus less."""
    y = np.r_[aM, aL]
    g = np.r_[np.ones(len(aM)), np.zeros(len(aL))]
    e = np.r_[eM, eL]
    b = np.linalg.lstsq(np.c_[np.ones_like(y), g, e], y, rcond=None)[0]
    r = y - np.c_[np.ones_like(y), g, e] @ b
    bm = np.polyfit(eM, aM, 1)[0]
    bl = np.polyfit(eL, aL, 1)[0]
    return b[2], bm, bl, bm - bl, 1 - r.var() / y.var()


def matched(aM, eM, aL, eL):
    """Gap (more minus less) at each grid exposure, by linear interpolation."""
    oM, oL = np.argsort(eM), np.argsort(eL)
    return np.interp(GRID, eM[oM], aM[oM]) - np.interp(GRID, eL[oL], aL[oL])


def stats(cube, idx):
    """cube[tr][col] is units x halves; idx[tr] selects units. Returns a dict of numbers."""
    s = {}
    for tr in (1, 0):
        n = cube[tr]["n_disp"][idx[tr]].sum(axis=0)
        s[("a", tr)] = cube[tr]["s_grant"][idx[tr]].sum(axis=0) / n
        for nm in NAMES:
            s[("e", nm, tr)] = cube[tr]["after_" + nm][idx[tr]].sum(axis=0) / cube[tr]["n_dated"][idx[tr]].sum(axis=0)
    out = {}
    for nm in NAMES:
        c, bm, bl, df, r2 = slopes(s[("a", 1)], s[("e", nm, 1)], s[("a", 0)], s[("e", nm, 0)])
        m = matched(s[("a", 1)], s[("e", nm, 1)], s[("a", 0)], s[("e", nm, 0)])
        out.update({nm + "_common": c, nm + "_more": bm, nm + "_less": bl, nm + "_diff": df, nm + "_r2": r2,
                    nm + "_gapmean": m.mean(), nm + "_gapchange": m[7] - m[1]})
        for t, v in zip(GRID, m):
            out["%s_gap%.1f" % (nm, t)] = v
    gap = s[("a", 1)] - s[("a", 0)]
    i = {h: k for k, h in enumerate(HALVES)}
    early = gap[i["2002H2"]:i["2004H1"] + 1].mean()
    late = gap[i["2006H1"]:i["2006H2"] + 1].mean()
    out.update({"cohort_early": early, "cohort_late": late, "cohort_change": late - early})
    return out, s


def selftest():
    e = np.linspace(0.02, 0.98, 12)
    aL = 0.70 - 0.18 * e
    aM = 0.78 - 0.18 * e
    c, bm, bl, df, r2 = slopes(aM, e, aL, e ** 0.7)          # same line, different timing
    aL2 = 0.70 - 0.18 * e ** 0.7
    c2, bm2, bl2, df2, r22 = slopes(aM, e, aL2, e ** 0.7)
    m = matched(aM, e, aL2, e ** 0.7)
    m3 = matched(0.78 - 0.24 * e, e, aL2, e ** 0.7)          # a differential effect of 6 points
    ok = (abs(bm + 0.18) < 1e-9 and abs(bl2 + 0.18) < 1e-9 and abs(df2) < 1e-9 and r22 > 0.999999
          and np.allclose(m, 0.08, atol=1e-3) and abs((m3[7] - m3[1]) + 0.036) < 2e-3)
    print("SELF-TEST %s" % ("PASS" if ok else "FAIL"), flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv")
    ap.add_argument("--chunk", type=int, default=1000000)
    ap.add_argument("--no-gate", action="store_true", help="synthetic test only")
    a = ap.parse_args()
    if not selftest():
        sys.exit(2)
    if not a.in_csv:
        sys.exit(0)
    reader = lambda: pd.read_csv(
        a.in_csv, usecols=kc.USECOLS, chunksize=a.chunk,
        dtype={"art_unit": "string", "uspc_class": "string", "filing_date": "string",
               "first_oa_date": "string", "disposition_date": "string"}, low_memory=False)
    counts = {}
    for df in reader():
        e = ds.prep(df, "art_unit")
        for (k, tt), n in e.groupby(["key", "tier"], observed=True).size().items():
            counts.setdefault(k, {}).setdefault(tt, 0)
            counts[k][tt] += int(n)
    print("first pass done", flush=True)
    tmap = kc.modal_tier(counts, "art_unit")
    cols = ["n_disp", "s_grant", "n_dated"] + ["after_" + nm for nm in NAMES]
    parts = []
    for i, df in enumerate(reader()):
        e = ds.prep(df, "art_unit")
        e = e.assign(g=e["key"].map(tmap))
        e = e[e["g"].isin(["MED", "LOW"])]
        e = e[(e["fdate"] >= "2001-01-01") & (e["fdate"] <= "2010-06-30")]
        if e.empty:
            continue
        e = e.assign(ddate=pd.to_datetime(e["disposition_date"], errors="coerce"),
                     tr=(e["g"] == "MED").astype(int))
        e = hz.measures(e).assign(hy=hz.half_of(e["fdate"]),
                                  qi=e["fdate"].dt.year * 4 + e["fdate"].dt.quarter - 1)
        parts.append(e.groupby(["key", "tr", "hy", "qi"], observed=True)[cols].sum().reset_index())
        print("  second pass, chunk %d" % (i + 1), flush=True)
    d = pd.concat(parts, ignore_index=True).groupby(["key", "tr", "hy", "qi"], observed=True)[cols].sum().reset_index()

    out = []

    def w(s=""):
        print(s, flush=True)
        out.append(s)

    got = int(d.loc[d["qi"] >= Q(2002, 2), "n_disp"].sum())
    ok = a.no_gate or got == GATE
    w("ksr_16_matched_exposure.py  input %s" % a.in_csv)
    w("GATE finally disposed applications 2002Q2 to 2010Q2: %d against %d: %s"
      % (got, GATE, "skipped" if a.no_gate else ("PASS" if ok else "FAIL")))
    units = {tr: sorted(d.loc[d["tr"] == tr, "key"].unique()) for tr in (0, 1)}
    cube = {}
    for tr in (0, 1):
        x = d[d["tr"] == tr].groupby(["key", "hy"], observed=True)[cols].sum()
        cube[tr] = {c: x[c].unstack("hy").reindex(index=units[tr], columns=HALVES).fillna(0.0).to_numpy() for c in cols}
    full = {tr: np.arange(len(units[tr])) for tr in (0, 1)}
    pt, s = stats(cube, full)

    ck = True
    if not a.no_gate:
        lv = pd.read_csv(os.path.join(HERE, "_records", "levels_by_tc.csv")).set_index("half")
        ex = pd.read_csv(os.path.join(HERE, "_records", "horizon_exposure.csv")).set_index("half")
        worst = max(np.abs(s[("a", 1)] - lv.loc[HALVES, "allow_treated"].to_numpy()).max(),
                    np.abs(s[("a", 0)] - lv.loc[HALVES, "allow_control"].to_numpy()).max(),
                    max(np.abs(s[("e", nm, tr)] - ex.loc[HALVES, "%s_after_%s" % (lab, nm)].to_numpy()).max()
                        for nm in NAMES for tr, lab in ((1, "more"), (0, "less"))))
        ck = worst < 1e-6
        w("CHECK series against levels_by_tc.csv and horizon_exposure.csv: largest difference %.2e: %s"
          % (worst, "PASS" if ck else "FAIL"))

    rng = np.random.default_rng(SEED)
    keys = list(pt.keys())
    bs = np.empty((DRAWS, len(keys)))
    for b in range(DRAWS):
        r, _ = stats(cube, {tr: rng.integers(0, len(units[tr]), len(units[tr])) for tr in (0, 1)})
        bs[b] = [r[k] for k in keys]
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    ci = {k: (lo[j], hi[j]) for j, k in enumerate(keys)}
    f = lambda k, m=1.0, fmt="%+.3f": (fmt + " [" + fmt + ", " + fmt + "]") % (m * pt[k], m * ci[k][0], m * ci[k][1])

    w("\nA. ALLOWANCE AND EXPOSURE AT DISPOSITION by filing half-year")
    w("  half    more exposed: allow  cert  decision  guidel.    less exposed: allow  cert  decision  guidel.")
    for j, h in enumerate(HALVES):
        w("  %s             " % h + "  ".join("%6.3f" % v for v in [s[("a", 1)][j]] + [s[("e", nm, 1)][j] for nm in NAMES])
          + "              " + "  ".join("%6.3f" % v for v in [s[("a", 0)][j]] + [s[("e", nm, 0)][j] for nm in NAMES]))

    w("\nB. SLOPE OF ALLOWANCE ON EXPOSURE AT DISPOSITION (2001H1 to 2006H2; 95 percent intervals,")
    w("   %d draws resampling art units within group, seed %d)" % (DRAWS, SEED))
    for nm in NAMES:
        w("  %-10s common %s   R2 %.3f" % (nm, f(nm + "_common"), pt[nm + "_r2"]))
        w("             more exposed %s   less exposed %s" % (f(nm + "_more"), f(nm + "_less")))
        w("             difference, more minus less %s" % f(nm + "_diff"))

    w("\nC. GAP AT MATCHED EXPOSURE, more exposed minus less exposed, percentage points")
    for nm in NAMES:
        w("  %-10s " % nm + "  ".join("%.1f:%5.1f" % (t, 100 * pt["%s_gap%.1f" % (nm, t)]) for t in GRID))
        w("             mean %s   change from exposure 0.2 to 0.8 %s"
          % (f(nm + "_gapmean", 100, "%+.2f"), f(nm + "_gapchange", 100, "%+.2f")))

    w("\nD. GAP AT MATCHED FILING COHORT, percentage points, for comparison")
    w("  mean 2002H2 to 2004H1 %s   mean 2006H1 to 2006H2 %s"
      % (f("cohort_early", 100, "%+.2f"), f("cohort_late", 100, "%+.2f")))
    w("  change %s" % f("cohort_change", 100, "%+.2f"))

    rec_dir = os.path.join(HERE, "_records")
    os.makedirs(rec_dir, exist_ok=True)
    pd.DataFrame([{"quantity": k, "estimate": pt[k], "lo95": ci[k][0], "hi95": ci[k][1]} for k in keys]).to_csv(
        os.path.join(rec_dir, "matched_exposure.csv"), index=False)
    with open(os.path.join(rec_dir, "matched_exposure.txt"), "w", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")
    print("wrote KSR/_records/matched_exposure.txt and matched_exposure.csv")
    sys.exit(0 if (ok and ck) else 1)


if __name__ == "__main__":
    main()
