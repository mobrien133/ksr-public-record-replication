"""ksr_19_dating_audit.py  (K13)

Audits the dates of final disposition behind Section 5.6 of the JLEA manuscript and
repeats the comparison at matched exposure under two other dating rules.

The panel dates a granted application by its grant date and an abandoned application by
its EARLIEST abandonment event (ksr_01_ingest.py), falling back to the status date when
there is no dated event. Two consequences:
  - the grant date is later than the notice of allowance, which is the examiner's act;
  - an application abandoned, revived and abandoned again is dated too early.

Sample: as ksr_16_matched_exposure.py (filing-cohort sample, art-unit grouping,
2001H1 to 2010H1 for the counts; 2001H1 to 2006H2 for the slopes).

  A. Counts by group: disposed; granted; granted with a notice-of-allowance date, and the
     median days from that notice to the grant; granted with an earlier abandonment event
     (revived, then granted); abandoned; abandoned with no dated abandonment event (status
     date used); abandoned with a first rejection or a notice of allowance dated AFTER
     the abandonment date (evidence that the earliest abandonment was not the last);
     allowed and not granted.
  B. The Section 5.6 comparison (decision date) under three rules, each with 95 percent
     bootstrap intervals over art units:
       base   the dates of record (must reproduce matched_exposure.csv);
       noa    granted applications dated by the notice of allowance when one is recorded;
       clean  as base, dropping abandoned applications flagged in A (no dated event, or a
              later first rejection or notice of allowance).

Gate: finally disposed applications 2002Q2 to 2010Q2 must equal 1,212,103.
Check: the base rule must reproduce KSR/_records/matched_exposure.csv to 1e-9.
Output: KSR/_records/dating_audit.txt and dating_audit.csv
Run from the repository folder (PowerShell), a few minutes:
  python KSR\\ksr_19_dating_audit.py --in-csv "E:\\Storage\\Google Drive\\Dissertation\\KSR\\ksr_app_level.csv"
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


me = load("me", "ksr_16_matched_exposure.py")
hz, ds, kc = me.hz, me.ds, me.kc
GATE = 1212103
Q = lambda y, q: y * 4 + q - 1
HALVES = me.HALVES
COLS = ["n_disp", "s_grant", "n_dated"] + ["after_" + nm for nm in me.NAMES]
KEYS = ["decision_more", "decision_less", "decision_diff", "decision_gapmean", "decision_gapchange"]
DRAWS, SEED = 2000, 20261213
EXTRA = ["allowance_date", "abandon_date"]


def variants(e):
    """e has fdate, ddate, gr, ab, oadate, noa, abd. Returns {rule: frame with ddate}."""
    flag = (e["ab"] == 1) & (e["abd"].isna() | (e["oadate"] > e["abd"]) | (e["noa"] > e["abd"]))
    noa = e.assign(ddate=e["ddate"].where(~((e["gr"] == 1) & e["noa"].notna()), e["noa"]))
    return {"base": e, "noa": noa, "clean": e[~flag]}, flag


def selftest():
    d = lambda x: pd.to_datetime(x)
    e = pd.DataFrame({
        "fdate": d(["2003-01-10"] * 5),
        "ddate": d(["2007-06-01", "2005-01-01", "2006-01-01", "2008-01-01", "2006-06-01"]),
        "gr": [1, 0, 0, 0, 1], "ab": [0, 1, 1, 1, 0],
        "oadate": d(["2005-01-01", "2004-01-01", "2006-06-01", "2005-01-01", None]),
        "noa": d(["2007-02-01", None, None, None, None]),
        "abd": d([None, "2005-01-01", "2006-01-01", None, None])})
    v, flag = variants(e)
    ok = (list(flag) == [False, False, True, True, False]            # later rejection; no dated event
          and list(v["noa"]["ddate"].dt.strftime("%Y-%m-%d")) == ["2007-02-01", "2005-01-01", "2006-01-01", "2008-01-01", "2006-06-01"]
          and len(v["clean"]) == 3
          and float(hz.measures(v["base"])["after_decision"].sum()) == 2.0
          and float(hz.measures(v["noa"])["after_decision"].sum()) == 1.0)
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
    usecols = list(dict.fromkeys(list(kc.USECOLS) + EXTRA))
    reader = lambda: pd.read_csv(
        a.in_csv, usecols=usecols, chunksize=a.chunk,
        dtype={"art_unit": "string", "uspc_class": "string", "filing_date": "string",
               "first_oa_date": "string", "disposition_date": "string",
               "allowance_date": "string", "abandon_date": "string"}, low_memory=False)
    counts = {}
    for df in reader():
        e = ds.prep(df, "art_unit")
        for (k, tt), n in e.groupby(["key", "tier"], observed=True).size().items():
            counts.setdefault(k, {}).setdefault(tt, 0)
            counts[k][tt] += int(n)
    print("first pass done", flush=True)
    tmap = kc.modal_tier(counts, "art_unit")
    parts = {r: [] for r in ("base", "noa", "clean")}
    tally = {}
    lags = {0: [], 1: []}
    for i, df in enumerate(reader()):
        e = ds.prep(df, "art_unit")
        e = e.assign(g=e["key"].map(tmap))
        e = e[e["g"].isin(["MED", "LOW"])]
        e = e[(e["fdate"] >= "2001-01-01") & (e["fdate"] <= "2010-06-30")]
        if e.empty:
            continue
        e = e.assign(ddate=pd.to_datetime(e["disposition_date"], errors="coerce"),
                     noa=pd.to_datetime(e["allowance_date"], errors="coerce"),
                     abd=pd.to_datetime(e["abandon_date"], errors="coerce"),
                     tr=(e["g"] == "MED").astype(int),
                     hy=hz.half_of(e["fdate"]),
                     qi=e["fdate"].dt.year * 4 + e["fdate"].dt.quarter - 1)
        v, flag = variants(e)
        gr, ab = e["gr"] == 1, e["ab"] == 1
        t = pd.DataFrame({
            "tr": e["tr"], "disposed": (gr | ab), "granted": gr,
            "granted_with_noa": gr & e["noa"].notna(),
            "granted_after_abandonment_event": gr & e["abd"].notna(),
            "abandoned": ab, "abandoned_no_dated_event": ab & e["abd"].isna(),
            "abandoned_later_rejection_or_noa": ab & e["abd"].notna() & ((e["oadate"] > e["abd"]) | (e["noa"] > e["abd"])),
            "abandoned_flagged": flag,
            "allowed_not_granted": (~gr) & e["noa"].notna()})
        for tr, row in t.groupby("tr").sum().iterrows():
            for k, val in row.items():
                tally[(int(tr), k)] = tally.get((int(tr), k), 0) + int(val)
        d = (e["ddate"] - e["noa"]).dt.days[gr & e["noa"].notna()]
        for tr in (0, 1):
            lags[tr].append(d[e.loc[d.index, "tr"] == tr].to_numpy())
        for r, fr in v.items():
            m = hz.measures(fr)
            parts[r].append(m.groupby(["key", "tr", "hy", "qi"], observed=True)[COLS].sum().reset_index())
        print("  second pass, chunk %d" % (i + 1), flush=True)

    out = []

    def w(s=""):
        print(s, flush=True)
        out.append(s)

    D = {r: pd.concat(p, ignore_index=True).groupby(["key", "tr", "hy", "qi"], observed=True)[COLS].sum().reset_index()
         for r, p in parts.items()}
    got = int(D["base"].loc[D["base"]["qi"] >= Q(2002, 2), "n_disp"].sum())
    ok = a.no_gate or got == GATE
    w("ksr_19_dating_audit.py  input %s" % a.in_csv)
    w("GATE finally disposed applications 2002Q2 to 2010Q2: %d against %d: %s"
      % (got, GATE, "skipped" if a.no_gate else ("PASS" if ok else "FAIL")))

    w("\nA. COUNTS, filing cohorts 2001H1 to 2010H1")
    w("  %-40s %14s %14s" % ("", "more exposed", "less exposed"))
    names = ["disposed", "granted", "granted_with_noa", "granted_after_abandonment_event", "abandoned",
             "abandoned_no_dated_event", "abandoned_later_rejection_or_noa", "abandoned_flagged", "allowed_not_granted"]
    for k in names:
        w("  %-40s %14d %14d" % (k, tally.get((1, k), 0), tally.get((0, k), 0)))
    for k, den in (("granted_with_noa", "granted"), ("granted_after_abandonment_event", "granted"),
                   ("abandoned_no_dated_event", "abandoned"), ("abandoned_later_rejection_or_noa", "abandoned"),
                   ("abandoned_flagged", "abandoned"), ("allowed_not_granted", "disposed")):
        w("  share %-34s %13.4f  %13.4f" % (k + " / " + den[:5], tally.get((1, k), 0) / max(tally.get((1, den), 0), 1),
                                              tally.get((0, k), 0) / max(tally.get((0, den), 0), 1)))
    med = {tr: (float(np.median(np.concatenate(lags[tr]))) if sum(len(x) for x in lags[tr]) else float("nan")) for tr in (0, 1)}
    w("  median days, notice of allowance to grant  %10.0f  %13.0f" % (med[1], med[0]))

    w("\nB. SECTION 5.6 COMPARISON, DECISION DATE, UNDER THREE DATING RULES")
    w("   (cohorts 2001H1 to 2006H2; 95 percent intervals, %d draws resampling art units within group, seed %d)" % (DRAWS, SEED))
    rows, ck = [], True
    for r in ("base", "noa", "clean"):
        d = D[r]
        units = {tr: sorted(d.loc[d["tr"] == tr, "key"].unique()) for tr in (0, 1)}
        cube = {}
        for tr in (0, 1):
            x = d[d["tr"] == tr].groupby(["key", "hy"], observed=True)[COLS].sum()
            cube[tr] = {c: x[c].unstack("hy").reindex(index=units[tr], columns=HALVES).fillna(0.0).to_numpy() for c in COLS}
        pt, _ = me.stats(cube, {tr: np.arange(len(units[tr])) for tr in (0, 1)})
        rng = np.random.default_rng(SEED)
        bs = np.empty((DRAWS, len(KEYS)))
        for b in range(DRAWS):
            rr, _ = me.stats(cube, {tr: rng.integers(0, len(units[tr]), len(units[tr])) for tr in (0, 1)})
            bs[b] = [rr[k] for k in KEYS]
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        if r == "base" and not a.no_gate:
            ref = pd.read_csv(os.path.join(HERE, "_records", "matched_exposure.csv")).set_index("quantity")["estimate"]
            worst = max(abs(pt[k] - ref[k]) for k in KEYS)
            ck = worst < 1e-9
            w("  CHECK base rule against matched_exposure.csv: largest difference %.2e: %s" % (worst, "PASS" if ck else "FAIL"))
        w("  %-6s slope more %+.3f [%+.3f, %+.3f]   slope less %+.3f [%+.3f, %+.3f]   difference %+.3f [%+.3f, %+.3f]"
          % (r, pt[KEYS[0]], lo[0], hi[0], pt[KEYS[1]], lo[1], hi[1], pt[KEYS[2]], lo[2], hi[2]))
        w("         gap at matched exposure: mean %+.2f [%+.2f, %+.2f]   change 0.2 to 0.8 %+.2f [%+.2f, %+.2f]"
          % (100 * pt[KEYS[3]], 100 * lo[3], 100 * hi[3], 100 * pt[KEYS[4]], 100 * lo[4], 100 * hi[4]))
        for j, k in enumerate(KEYS):
            rows.append({"rule": r, "quantity": k, "estimate": pt[k], "lo95": lo[j], "hi95": hi[j]})
    rec = os.path.join(HERE, "_records")
    os.makedirs(rec, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(rec, "dating_audit.csv"), index=False)
    with open(os.path.join(rec, "dating_audit.txt"), "w", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")
    print("wrote KSR/_records/dating_audit.txt and dating_audit.csv")
    sys.exit(0 if (ok and ck) else 1)


if __name__ == "__main__":
    main()
