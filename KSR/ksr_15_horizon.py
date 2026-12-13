"""ksr_15_horizon.py  (K11)

Tests two sentences of Section 5.1 of the JLEA manuscript before they are kept.

The manuscript measures a filing cohort's exposure to KSR by the share of its applications
first acted on after the date in question, and says that the cohorts filed in 2003 "were
examined almost entirely under the old standard", so that their falling allowance cannot
be the work of KSR. A referee will answer that an application first acted on in 2005 can
still be pending in 2007 and receive its later actions, and its final disposition, under
the new standard. First-action exposure understates that. This script measures it and
then asks whether the decline shows in outcomes that KSR cannot have touched.

Sample: the filing-cohort sample of ksr_08_date_scan.py, art-unit grouping (the filters
of prep() and the modal tier map), filing half-years 2001H1 to 2010H1. No regression.

  A. By filing half-year and group: among applications that reach a final disposition,
     the share disposed AFTER each of the three dates (certiorari 2006-06-26, decision
     2007-04-30, guidelines 2007-10-10). This is exposure measured at disposition.
  B. Fixed-horizon outcomes, for horizons of 24, 36 and 48 months from filing: of all
     applications in the cohort, the share allowed within the horizon, the share abandoned
     within it, and allowance among those disposed within it. A cohort is "clear" of a date
     at a horizon when its last filing day plus the horizon falls on or before that date,
     so no disposition counted can have come after it. Clear cohorts are marked.
  C. For each horizon: the change in each fixed-horizon measure from 2001H1 to the last
     cohort clear of certiorari, by group, and the difference between groups, with 95
     percent intervals from a bootstrap that resamples art units within group.

Caution printed with the output: a fixed horizon conditions on speed. If the queue
lengthens, fewer applications finish within the horizon and those that do are a different
mix, so the unconditional shares (allowed within H, abandoned within H, of all filed) are
the cleaner measures and "allowance among disposed within H" is reported for comparison.

Gate: finally disposed applications in filing quarters 2002Q2 to 2010Q2 must equal
  1,212,103.  Check: final allowance by half-year and group must reproduce
  KSR/_records/levels_by_tc.csv to 1e-6.  Disposed applications with no disposition date
  are counted and printed; they are in the gate and the check and out of parts A to C.
Output: KSR/_records/horizon.txt, horizon_exposure.csv, horizon_outcomes.csv

K14 option, --keep-preexam. The filing-cohort sample drops applications abandoned before
any rejection. That rule looks at the whole life of the application, so a statistic "within
24 months of filing" on that sample is conditioned on later information. With
--keep-preexam those applications stay in (the group map is unchanged, so the groups are
the same art units). The gate and the check against the levels file do not apply to the
wider sample and are replaced by a count of the applications added. Output goes to
horizon_all.txt, horizon_all_exposure.csv and horizon_all_outcomes.csv.
  python KSR\\ksr_15_horizon.py --keep-preexam --in-csv "E:\\Storage\\Google Drive\\Dissertation\\KSR\\ksr_app_level.csv"
Run from the repository folder (PowerShell), a few minutes (two passes over the panel):
  python KSR\\ksr_15_horizon.py --in-csv "E:\\Storage\\Google Drive\\Dissertation\\KSR\\ksr_app_level.csv"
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
DATES = [("cert", pd.Timestamp("2006-06-26")), ("decision", pd.Timestamp("2007-04-30")),
         ("guidelines", pd.Timestamp("2007-10-10"))]
HORIZONS = [24, 36, 48]
HALVES = ["%dH%d" % (y, h) for y in range(2001, 2011) for h in (1, 2)][:19]
DRAWS, SEED = 2000, 20261211


def half_of(fdate):
    return (fdate.dt.year.astype(int).astype(str) + "H"
            + ((fdate.dt.month - 1) // 6 + 1).astype(int).astype(str))


def half_end(h):
    y, k = int(h[:4]), int(h[5])
    return pd.Timestamp(y, 6, 30) if k == 1 else pd.Timestamp(y, 12, 31)


def clear(h, months, date):
    """True when every application filed in half-year h reaches the horizon by date."""
    return half_end(h) + pd.DateOffset(months=months) <= date


def measures(e):
    """Adds indicator columns to a frame with fdate, ddate (NaT if none), gr, ab."""
    disp = (e["gr"] == 1) | (e["ab"] == 1)
    dated = disp & e["ddate"].notna()
    out = {"n_all": 1.0, "n_disp": disp.astype(float),
           "s_grant": ((e["gr"] == 1) & disp).astype(float),
           "n_dated": dated.astype(float)}
    for nm, d in DATES:
        out["after_" + nm] = (dated & (e["ddate"] > d)).astype(float)
    for H in HORIZONS:
        lim = e["fdate"] + pd.DateOffset(months=H)
        within = dated & (e["ddate"] <= lim)
        out["d%d" % H] = within.astype(float)
        out["g%d" % H] = (within & (e["gr"] == 1)).astype(float)
    return e.assign(**out)


COLS = (["n_all", "n_disp", "s_grant", "n_dated"] + ["after_" + nm for nm, _ in DATES]
        + [c + str(H) for H in HORIZONS for c in ("d", "g")])


def prep_all(df, gcol):
    """ds.prep without its last filter: applications abandoned with no rejection stay in."""
    au2 = df["art_unit"].astype("string").str.replace(r"\D", "", regex=True).str[:2]
    bm = pd.to_numeric(df["is_business_method"], errors="coerce").fillna(0).astype(int)
    t = [kc.provisional_tier(x if isinstance(x, str) else "", b) for x, b in zip(au2.fillna(""), bm)]
    out = df.assign(
        tier=t,
        fdate=pd.to_datetime(df["filing_date"], errors="coerce"),
        oadate=pd.to_datetime(df["first_oa_date"], errors="coerce"),
        gr=pd.to_numeric(df["granted"], errors="coerce").fillna(0).astype(int),
        ab=pd.to_numeric(df["abandoned"], errors="coerce").fillna(0).astype(int),
        key=(df["uspc_class"] if gcol == "uspc_class" else df["art_unit"]).astype("string").fillna(""))
    out = out[out["tier"].isin(["MED", "LOW"])]
    return out[out["fdate"].notna() & (out["key"].str.len() > 0)]


def selftest():
    f = pd.DataFrame({
        "fdate": pd.to_datetime(["2003-01-15", "2003-01-15", "2003-01-15", "2003-06-30", "2004-07-01", "2003-02-01"]),
        "ddate": pd.to_datetime(["2005-01-15", "2006-06-27", None, "2007-04-30", "2008-07-01", None]),
        "gr": [1, 0, 0, 1, 1, 1], "ab": [0, 1, 0, 0, 0, 0]})
    m = measures(f)
    ok = (list(m["n_disp"]) == [1, 1, 0, 1, 1, 1]
          and list(m["n_dated"]) == [1, 1, 0, 1, 1, 0]             # disposed with no date: counted, not timed
          and list(m["after_cert"]) == [0, 1, 0, 1, 1, 0]
          and list(m["after_decision"]) == [0, 0, 0, 0, 1, 0]      # a disposition ON the date is not after it
          and list(m["d24"]) == [1, 0, 0, 0, 0, 0]                 # exactly 24 months counts as within
          and list(m["d48"]) == [1, 1, 0, 1, 1, 0]
          and list(m["g36"]) == [1, 0, 0, 0, 0, 0]
          and list(half_of(f["fdate"])) == ["2003H1"] * 4 + ["2004H2", "2003H1"]
          # 2003H1 ends 2003-06-30; plus 36 months is 2006-06-30, four days after certiorari
          and clear("2002H2", 36, DATES[0][1]) and not clear("2003H1", 36, DATES[0][1])
          and clear("2003H2", 24, DATES[0][1]) and not clear("2004H1", 24, DATES[0][1])
          and clear("2001H2", 48, DATES[0][1]) and not clear("2002H1", 48, DATES[0][1]))
    print("SELF-TEST %s" % ("PASS" if ok else "FAIL"), flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv")
    ap.add_argument("--chunk", type=int, default=1000000)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--keep-preexam", action="store_true",
                    help="K14: keep applications abandoned before any rejection")
    a = ap.parse_args()
    if not selftest():
        sys.exit(2)
    if a.selftest or not a.in_csv:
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
    parts = []
    for i, df in enumerate(reader()):
        e = prep_all(df, "art_unit") if a.keep_preexam else ds.prep(df, "art_unit")
        e = e.assign(g=e["key"].map(tmap))
        e = e[e["g"].isin(["MED", "LOW"])]
        e = e[(e["fdate"] >= "2001-01-01") & (e["fdate"] <= "2010-06-30")]
        if e.empty:
            continue
        e = e.assign(ddate=pd.to_datetime(e["disposition_date"], errors="coerce"),
                     tr=(e["g"] == "MED").astype(int))
        e = measures(e).assign(hy=half_of(e["fdate"]),
                               qi=e["fdate"].dt.year * 4 + e["fdate"].dt.quarter - 1)
        parts.append(e.groupby(["key", "tr", "hy", "qi"], observed=True)[COLS].sum().reset_index())
        print("  second pass, chunk %d" % (i + 1), flush=True)
    d = (pd.concat(parts, ignore_index=True)
         .groupby(["key", "tr", "hy", "qi"], observed=True)[COLS].sum().reset_index())

    out = []

    def w(s=""):
        print(s, flush=True)
        out.append(s)

    got = int(d.loc[d["qi"] >= Q(2002, 2), "n_disp"].sum())
    ok = got == GATE
    w("ksr_15_horizon.py  input %s" % a.in_csv)
    if a.keep_preexam:
        ok = got > GATE
        w("K14: applications abandoned before any rejection are KEPT. Disposed applications")
        w("2002Q2 to 2010Q2: %d, against %d in the filing-cohort sample: %d added (%.4f)"
          % (got, GATE, got - GATE, (got - GATE) / got))
    else:
        w("GATE finally disposed applications 2002Q2 to 2010Q2: %d against %d: %s"
          % (got, GATE, "PASS" if ok else "FAIL"))
    by = d.groupby(["tr", "hy"], observed=True)[COLS].sum()
    lv = pd.read_csv(os.path.join(HERE, "_records", "levels_by_tc.csv")).set_index("half")
    worst = 0.0
    for h in HALVES:
        for tr, col in ((1, "allow_treated"), (0, "allow_control")):
            r = by.loc[(tr, h)]
            worst = max(worst, abs(r["s_grant"] / r["n_disp"] - lv.loc[h, col]))
    ck = worst < 1e-6
    if a.keep_preexam:
        ck = True
        w("final grant rate differs from levels_by_tc.csv by up to %.4f (expected: wider sample)" % worst)
    else:
        w("CHECK final allowance against levels_by_tc.csv: largest difference %.2e: %s"
          % (worst, "PASS" if ck else "FAIL"))
    nd, nt = int(d["n_disp"].sum()), int(d["n_dated"].sum())
    w("disposed applications, 2001H1 to 2010H1: %d; with a disposition date: %d; without: %d (%.4f)"
      % (nd, nt, nd - nt, (nd - nt) / nd))

    w("\nA. EXPOSURE AT DISPOSITION: share of dated final dispositions that fall after each date")
    w("  half     more exposed: cert  decision  guidelines     less exposed: cert  decision  guidelines")
    rowsA = []
    for h in HALVES:
        rec = {"half": h}
        s = "  %s " % h
        for tr, lab in ((1, "more"), (0, "less")):
            r = by.loc[(tr, h)]
            s += "            "
            for nm, _ in DATES:
                v = r["after_" + nm] / r["n_dated"]
                rec["%s_after_%s" % (lab, nm)] = v
                s += "  %7.3f" % v
        w(s)
        rowsA.append(rec)

    w("\nB. FIXED-HORIZON OUTCOMES by filing half-year (shares of all applications in the cohort)")
    w("  c = cohort clear of certiorari at this horizon, d = clear of the decision, - = neither")
    rowsB = []
    for H in HORIZONS:
        w("  horizon %d months" % H)
        w("  half  clear   more: allowed  abandoned  allow|disp     less: allowed  abandoned  allow|disp")
        for h in HALVES:
            flag = "c" if clear(h, H, DATES[0][1]) else ("d" if clear(h, H, DATES[1][1]) else "-")
            rec = {"horizon": H, "half": h, "clear": flag}
            s = "  %s   %s   " % (h, flag)
            for tr, lab in ((1, "more"), (0, "less")):
                r = by.loc[(tr, h)]
                al, dn = r["g%d" % H] / r["n_all"], r["d%d" % H] / r["n_all"]
                cond = r["g%d" % H] / r["d%d" % H] if r["d%d" % H] > 0 else np.nan
                rec.update({lab + "_allowed": al, lab + "_abandoned": dn - al,
                            lab + "_allow_given_disp": cond, lab + "_n": int(r["n_all"])})
                s += "       %7.3f    %7.3f     %7.3f" % (al, dn - al, cond)
            w(s)
            rowsB.append(rec)

    w("\nC. CHANGE FROM 2001H1 TO THE LAST COHORT CLEAR OF CERTIORARI, percentage points")
    w("  (95 percent intervals: %d draws resampling art units within group, seed %d)" % (DRAWS, SEED))
    rng = np.random.default_rng(SEED)
    units = {tr: sorted(d.loc[d["tr"] == tr, "key"].unique()) for tr in (0, 1)}
    cube = {}
    for tr in (0, 1):
        x = d[d["tr"] == tr].groupby(["key", "hy"], observed=True)[COLS].sum()
        cube[tr] = {c: x[c].unstack("hy").reindex(index=units[tr], columns=HALVES).fillna(0.0).to_numpy()
                    for c in COLS}

    def change(tr, idx, H, last, kind):
        n = cube[tr]["n_all"][idx].sum(axis=0)
        dd = cube[tr]["d%d" % H][idx].sum(axis=0)
        gg = cube[tr]["g%d" % H][idx].sum(axis=0)

        def val(j):
            return {"allowed": gg[j] / n[j], "abandoned": (dd[j] - gg[j]) / n[j],
                    "allow|disp": gg[j] / dd[j]}[kind]
        return 100 * (val(last) - val(0))

    for H in HORIZONS:
        cl = [h for h in HALVES if clear(h, H, DATES[0][1])]
        last = HALVES.index(cl[-1])
        w("  horizon %d months, 2001H1 to %s (%d clear cohorts)" % (H, cl[-1], len(cl)))
        for kind in ("allowed", "abandoned", "allow|disp"):
            pt = [change(tr, np.arange(len(units[tr])), H, last, kind) for tr in (1, 0)]
            bs = np.empty((DRAWS, 3))
            for b in range(DRAWS):
                v = [change(tr, rng.integers(0, len(units[tr]), len(units[tr])), H, last, kind)
                     for tr in (1, 0)]
                bs[b] = [v[0], v[1], v[0] - v[1]]
            lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
            w("    %-10s  more exposed %+6.2f [%+6.2f, %+6.2f]   less exposed %+6.2f [%+6.2f, %+6.2f]"
              "   difference %+6.2f [%+6.2f, %+6.2f]"
              % (kind, pt[0], lo[0], hi[0], pt[1], lo[1], hi[1], pt[0] - pt[1], lo[2], hi[2]))

    w("\nCAUTION. A fixed horizon conditions on speed. Read 'allowed' and 'abandoned' (shares of")
    w("all applications filed) first; 'allow|disp' changes when the queue lengthens even if no")
    w("examiner decides any application differently.")
    rec_dir = os.path.join(HERE, "_records")
    os.makedirs(rec_dir, exist_ok=True)
    stem = "horizon_all" if a.keep_preexam else "horizon"
    pd.DataFrame(rowsA).to_csv(os.path.join(rec_dir, stem + "_exposure.csv"), index=False)
    pd.DataFrame(rowsB).to_csv(os.path.join(rec_dir, stem + "_outcomes.csv"), index=False)
    with open(os.path.join(rec_dir, stem + ".txt"), "w", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")
    print("wrote KSR/_records/%s.txt and two CSV files" % stem)
    sys.exit(0 if (ok and ck) else 1)


if __name__ == "__main__":
    main()
