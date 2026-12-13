#!/usr/bin/env python3
"""
ksr_08_date_scan.py
When did examination in the combination arts change? The paper assumes the
date. This asks the data for it, on the filing-cohort clock.

WHY THIS RUN EXISTS
  Appendix B regresses the filing-cohort event-study coefficients on each
  cohort's exposure to the October 10, 2007 guidance and tests that they lie
  on a line. On allowance the test rejects (F(30, 429) = 2.308, p = 0.0002
  under classes), and the record shows how: cohorts only 10 to 23 percent
  exposed to the guidance already carry coefficients about twice what a
  proportional response predicts. The decline runs AHEAD of the guidance's
  exposure schedule. That is the loose end the logs call "the unexplained
  allowance non-proportionality", and it bears on the paper's thesis, because
  a response that begins before the guidance cannot all be the guidance.

  Exposure to an event at date D is just the share of a filing cohort first
  actioned after D. Nothing about the estimator privileges October 10, 2007.
  So the same line can be fitted for any D, and the fit compared.

WHAT IT REPORTS, per outcome and grouping
  1. THE SCAN. For each month from 2004-01 to 2009-06, the GLS line of the
     event-study coefficients on exposure to that date: slope, its standard
     error, and the fit statistic F = Q/(n-2), the same statistic Appendix B
     calls the proportionality test. The best-fitting date is the one with
     the smallest Q.
  2. A CONFIDENCE SET FOR THE DATE. Dates whose Q lies within the 95 percent
     critical value of F(1, G-1) of the minimum. The date is a non-linear
     parameter and the coefficients are treated as normal with known
     covariance, so this is an approximation and is labelled as one. Read it
     for whether the three named dates fall inside or outside.
  3. THE THREE NAMED DATES side by side: certiorari (2006-06-26), the
     decision (2007-04-30), the guidance (2007-10-10).
  4. HORSE RACES. Two schedules in one fit, pairwise and all three, with each
     slope, its t statistic and the variance inflation factor. A schedule
     that keeps its slope when another is added is doing work of its own.
  5. The scan repeated with the 2010 update's exposure held as a nuisance
     regressor, because the art-unit allowance fit shows that schedule
     matters there.

LOCKED DESIGN DECISIONS
  1. THE EVENT STUDY IS THE ONE OF RECORD. Sample filters, tier map, cells,
     weights, window k in [-22, 10] around 2007Q4, reference k = -16,
     95 percent disposed threshold, clustering: all as ksr_cohort_outcomes.py
     at --queue-lag 16 --lead-from -22. Its helper functions are imported, not
     copied, so a change there reaches here.
  2. GATE. Under class grouping the allowance coefficients must reproduce the
     record at k = 0 (-0.0710, se 0.0147) and k = 10 (-0.0740, se 0.0192) to
     0.0005, and the line at the guidance date must reproduce slope -0.0601
     (se 0.0092) and F = 2.308 to 0.005. Under art units: -0.0770 (0.0192),
     -0.0706 (0.0207), slope -0.0856 (0.0155), F = 2.117. If the gate fails
     the script stops before the scan.
  3. THE INTERCEPT IS FREE AND IS NOT A TEST HERE. For early candidate dates
     the reference cohort is itself partly exposed, and a free intercept
     absorbs that. Appendix B's reading of the intercept as the decision's
     effect applies only at the guidance date and is not repeated for others.
  4. EXPOSURE IS MEASURED ON THE TREATED ARM among disposed applications with
     a first-action date, as the script of record does.
  5. A best-fitting date is not a cause. Several things happened in 2006 and
     2007. The scan says when the break is, to the resolution the data allow;
     it does not say what made it.
  6. Read-only on the panel. Writes to KSR\\_datescan inside the repository.
     One streaming read; the elapsed time is printed.
  7. CLUSTERS AGAINST COEFFICIENTS. The fit uses the inverse of an estimated
     32 by 32 covariance matrix. End to end on synthetic panels with a break
     planted at a known date, the scan recovered the date and covered it at
     300 clusters (three seeds) and missed it by six months at 50 clusters,
     where the fit statistic also rejected the true model. The panel has 430
     class and 305 art-unit clusters. The run prints the ratio and warns
     below ten clusters per coefficient.
  8. The 2010 update is dated as the script of record dates it, so the
     nuisance schedule matches Appendix B. That date is printed. (The script
     of record carries 2010-07-27; the Federal Register notice is dated
     2010-09-01. Recorded in the audit, not changed here.)

USAGE (single line each):
  python KSR\\ksr_08_date_scan.py --selftest
  python KSR\\ksr_08_date_scan.py --in-csv "E:\\Storage\\Google Drive\\Dissertation\\KSR\\ksr_app_level.csv"
  python KSR\\ksr_08_date_scan.py --in-csv "..." --grouping art_unit
OUTPUT: KSR\\_datescan\\datescan_<grouping>.txt, datescan_<grouping>.csv,
  eventstudy_<grouping>.csv, and inputs for ksr_06_honestdid_bisect.R:
  ksr_es_cohortq_<grouping>_<outcome> (quarterly path: six leads, the
  reference at k = -16, every later cohort a post coefficient) and
  ksr_es_cohorth_<grouping>_<outcome> (the same path in half-year bins,
  re-referenced to the bin holding the reference quarter, two lead bins)
ASCII only.
"""

import argparse
import datetime as dt
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ksr_cohort_outcomes as kc  # noqa: E402  (helpers of record)

CERT = dt.date(2006, 6, 26)
DECISION = dt.date(2007, 4, 30)
GUIDANCE = kc.GUIDE2007
NAMED = [("certiorari 2006-06-26", CERT), ("decision 2007-04-30", DECISION),
         ("guidance 2007-10-10", GUIDANCE)]
LAG, KMIN, KMAX, MIN_DISPOSED = 16, -22, 10, 0.95
GATE_ON = True
E0 = kc.event_qindex(GUIDANCE)
OUTCOMES = [("allowance_rate", "s_grant", "n_disp"),
            ("mean_oa_rounds", "s_oa", "n_oa"),
            ("rce_rate", "s_rce", "n_rce"),
            ("mean_log_pendency", "s_lpend", "n_lpend")]
GATES = {
    "uspc_class": {"k0": (-0.0710, 0.0147), "k10": (-0.0740, 0.0192),
                   "slope": (-0.0601, 0.0092), "F": 2.308},
    "art_unit": {"k0": (-0.0770, 0.0192), "k10": (-0.0706, 0.0207),
                 "slope": (-0.0856, 0.0155), "F": 2.117},
}


def scan_dates():
    out = []
    y, m = 2004, 1
    while (y, m) <= (2009, 6):
        out.append(dt.date(y, m, 1))
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def prep(df, gcol):
    """The sample filters of ksr_cohort_outcomes.py main(), unchanged."""
    au2 = df["art_unit"].astype("string").str.replace(r"\D", "", regex=True).str[:2]
    bm = pd.to_numeric(df["is_business_method"], errors="coerce").fillna(0).astype(int)
    t = [kc.provisional_tier(x if isinstance(x, str) else "", b)
         for x, b in zip(au2.fillna(""), bm)]
    out = df.assign(
        tier=t,
        fdate=pd.to_datetime(df["filing_date"], errors="coerce"),
        oadate=pd.to_datetime(df["first_oa_date"], errors="coerce"),
        gr=pd.to_numeric(df["granted"], errors="coerce").fillna(0).astype(int),
        ab=pd.to_numeric(df["abandoned"], errors="coerce").fillna(0).astype(int),
        key=(df["uspc_class"] if gcol == "uspc_class"
             else df["art_unit"]).astype("string").fillna(""))
    out = out[out["tier"].isin(["MED", "LOW"])]
    out = out[out["fdate"].notna() & (out["key"].str.len() > 0)]
    return out[~((out["ab"] == 1) & out["oadate"].isna())]


def build(reader, gcol):
    """Returns (cell, oa) where cell is key x filing quarter x arm sums and oa
    is filing quarter x arm x first-action day counts among disposed."""
    counts = {}
    for df in reader():
        e = prep(df, gcol)
        for (k, tt), n in e.groupby(["key", "tier"], observed=True).size().items():
            counts.setdefault(k, {}).setdefault(tt, 0)
            counts[k][tt] += int(n)
    tmap = kc.modal_tier(counts, gcol)
    parts, oas = [], []
    for df in reader():
        e = prep(df, gcol)
        e = e.assign(g=e["key"].map(tmap))
        e = e[e["g"].isin(["MED", "LOW"])]
        if e.empty:
            continue
        disp = ((e["gr"] == 1) | (e["ab"] == 1))
        pend = pd.to_numeric(e["pendency_days"], errors="coerce")
        oa = pd.to_numeric(e["n_office_actions"], errors="coerce")
        rce = pd.to_numeric(e["n_rce"], errors="coerce")
        lp = np.log(pend.where(disp & (pend > 0)))
        oad = oa.where(disp)
        rcd = (rce.where(disp) > 0).astype("float").where(disp & rce.notna())
        e = e.assign(
            tr=(e["g"] == "MED").astype(int),
            qi=e["fdate"].dt.year * 4 + e["fdate"].dt.quarter - 1,
            n_all=1.0, n_disp=disp.astype(float),
            s_grant=(e["gr"] == 1).where(disp, 0).astype(float),
            s_lpend=lp.fillna(0.0), n_lpend=lp.notna().astype(float),
            s_oa=oad.fillna(0.0), n_oa=oad.notna().astype(float),
            s_rce=rcd.fillna(0.0), n_rce=rcd.notna().astype(float))
        cols = ["n_all", "n_disp", "s_grant", "s_lpend", "n_lpend", "s_oa",
                "n_oa", "s_rce", "n_rce"]
        parts.append(e.groupby(["key", "qi", "tr"], observed=True)[cols].sum().reset_index())
        d = e[disp & e["oadate"].notna()]
        oas.append(d.assign(oaday=d["oadate"].dt.normalize())
                   .groupby(["qi", "tr", "oaday"], observed=True).size()
                   .rename("n").reset_index())
    cell = (pd.concat(parts, ignore_index=True)
            .groupby(["key", "qi", "tr"], observed=True).sum().reset_index())
    oa = (pd.concat(oas, ignore_index=True)
          .groupby(["qi", "tr", "oaday"], observed=True)["n"].sum().reset_index())
    n_t = sum(1 for v in tmap.values() if v == "MED")
    n_c = sum(1 for v in tmap.values() if v == "LOW")
    return cell, oa, n_t, n_c


def exposure(oa, ks, date):
    """Share of each treated filing cohort first-actioned AFTER the date."""
    d = oa[oa["tr"] == 1]
    ts = pd.Timestamp(date)
    tot = d.groupby("qi")["n"].sum()
    aft = d[d["oaday"] > ts].groupby("qi")["n"].sum()
    return np.array([float(aft.get(k + E0, 0.0)) / float(tot.get(k + E0, np.nan))
                     for k in ks])


def event_study(cell, snum, sden):
    import pyfixest as pf
    byq = cell.groupby("qi", observed=True)[["n_all", "n_disp"]].sum()
    keep_q = set(byq.index[(byq["n_disp"] / byq["n_all"]) >= MIN_DISPOSED])
    d = cell[cell["qi"].isin(keep_q)].copy()
    d["k"] = d["qi"] - E0
    d = d[(d["k"] >= KMIN) & (d["k"] <= KMAX)]
    d = d[d[sden] > 0].copy()
    d["y"] = d[snum] / d[sden]
    d["w"] = d[sden]
    m = pf.feols("y ~ i(k, tr, ref=%d) | key + qi" % (-LAG), data=d,
                 weights="w", vcov={"CRV1": "key"})
    names = list(m._coefnames)
    kk = [kc.parse_k(nm) for nm in names]
    got = [j for j in range(len(kk)) if kk[j] is not None]
    if not got:
        raise RuntimeError("no coefficient name matched k::<level>:tr; names: %s" % names[:6])
    order = sorted(got, key=lambda j: kk[j])
    b = np.array([float(m.coef()[names[j]]) for j in order])
    V = np.asarray(m._vcov)[np.ix_(order, order)]
    ks = [kk[j] for j in order]
    G = int(d["key"].nunique())
    return ks, b, V, G


# --------------------------------------------------------------------------
# exports for the sensitivity analysis (ksr_06_honestdid_bisect.R)
# --------------------------------------------------------------------------
HALF_BINS = [(k, k + 1) for k in range(-21, 10, 2)]      # (-21,-20) ... (9,10)
HALF_REF = (-17, -16)


def half_year_map(ks):
    """Linear map from the quarterly coefficients (reference k = -16, which is
    zero and not in ks) to half-year bin means re-referenced to the bin that
    holds the reference quarter. k = -22 is dropped so the bins are even.
    Returns (A, labels): labels are bin indices, negative for leads, with 0
    (the reference bin) omitted."""
    pos = {k: i for i, k in enumerate(ks)}

    def row(bin_):
        r = np.zeros(len(ks))
        for k in bin_:
            if k != -LAG:
                r[pos[k]] += 0.5
        return r
    j0 = HALF_BINS.index(HALF_REF)
    ref_row = row(HALF_REF)
    rows, labels = [], []
    for j, bn in enumerate(HALF_BINS):
        if j == j0:
            continue
        rows.append(row(bn) - ref_row)
        labels.append(j - j0)
    return np.array(rows), labels


def export_sensitivity(out_dir, gtag, oname, ks, b, V):
    def put(stub, lab, coef, cov):
        base = os.path.join(out_dir, "ksr_es_%s_%s_%s" % (stub, gtag, oname))
        pd.DataFrame({"event_year": lab, "coef": coef, "se": np.sqrt(np.diag(cov)),
                      "period": ["pre" if x < (-LAG if stub == "cohortq" else 0) else "post"
                                 for x in lab]}).to_csv(base + "_betahat.csv", index=False)
        pd.DataFrame(cov).to_csv(base + "_sigma.csv", index=False, header=False)
    put("cohortq", ks, b, V)
    A, lab = half_year_map(ks)
    put("cohorth", lab, A @ b, A @ V @ A.T)


# --------------------------------------------------------------------------
# fits
# --------------------------------------------------------------------------
def gls(b, V, X):
    Vi = np.linalg.inv(V)
    cov = np.linalg.inv(X.T @ Vi @ X)
    beta = cov @ (X.T @ Vi @ b)
    r = b - X @ beta
    return beta, np.sqrt(np.diag(cov)), float(r @ Vi @ r)


def line(b, V, x, extra=None):
    cols = [np.ones(len(b)), x] + ([extra] if extra is not None else [])
    beta, se, Q = gls(b, V, np.column_stack(cols))
    q = len(b) - len(cols)
    return {"slope": beta[1], "se": se[1], "intercept": beta[0], "Q": Q, "q": q,
            "F": Q / q}


def vif(x, others):
    Z = np.column_stack([np.ones(len(x))] + others)
    fit = Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    sst = ((x - x.mean()) ** 2).sum()
    r2 = 1 - ((x - fit) ** 2).sum() / sst if sst > 0 else 1.0
    return 1.0 / max(1e-12, 1 - r2)


def scan(b, V, G, expo, dates, extra=None):
    """expo: callable date -> exposure vector. Returns frame and the set."""
    from scipy import stats as sps
    rows = []
    for D in dates:
        x = expo(D)
        if not np.all(np.isfinite(x)) or np.ptp(x) < 0.05:
            continue
        r = line(b, V, x, extra)
        rows.append({"date": D.isoformat(), "slope": r["slope"], "se": r["se"],
                     "intercept": r["intercept"], "Q": r["Q"], "F": r["F"],
                     "p_fit": float(sps.f.sf(r["F"], r["q"], G - 1)),
                     "x_min": float(x.min()), "x_ref_like": float(x[0])})
    t = pd.DataFrame(rows)
    crit = float(sps.f.ppf(0.95, 1, G - 1))
    qmin = t["Q"].min()
    t["dQ"] = t["Q"] - qmin
    t["in_set95"] = t["dQ"] <= crit
    return t, crit


def horse(b, V, G, xs, labels):
    from scipy import stats as sps
    X = np.column_stack([np.ones(len(b))] + xs)
    beta, se, Q = gls(b, V, X)
    out = []
    for i, lab in enumerate(labels):
        tt = beta[i + 1] / se[i + 1]
        out.append((lab, beta[i + 1], se[i + 1], tt,
                    float(2 * sps.t.sf(abs(tt), G - 1)),
                    vif(xs[i], [x for j, x in enumerate(xs) if j != i])))
    q = len(b) - X.shape[1]
    return out, Q / q, float(sps.f.sf(Q / q, q, G - 1)), q


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def report(cell, oa, gcol, n_t, n_c, out_dir, w, gate=True):
    os.makedirs(out_dir, exist_ok=True)
    dates = scan_dates()
    w("grouping %s: %d treated and %d control units" % (gcol, n_t, n_c))
    w("event study of record: window k in [%d, %d] around 2007Q4, reference k = %d"
      % (KMIN, KMAX, -LAG))
    w("2010 update dated %s, as the script of record dates it" % kc.UPDATE2010.isoformat())
    all_rows, es_rows = [], []
    for oname, snum, sden in OUTCOMES:
        ks, b, V, G = event_study(cell, snum, sden)
        for k, bb, ss in zip(ks, b, np.sqrt(np.diag(V))):
            es_rows.append({"outcome": oname, "k": k, "coef": bb, "se": ss})
        export_sensitivity(out_dir, "class" if gcol == "uspc_class" else "artunit",
                           oname, ks, b, V)
        expo = lambda D: exposure(oa, ks, D)
        xg = expo(GUIDANCE)
        rg = line(b, V, xg)
        w("\n" + "=" * 78)
        w("OUTCOME %s   (%d coefficients, %d clusters, %.1f clusters per coefficient%s)"
          % (oname, len(b), G, G / len(b),
             "" if G >= 10 * len(b) else "; BELOW TEN, read the date set with caution"))
        w("=" * 78)
        if gate and GATE_ON and oname == "allowance_rate":
            g = GATES[gcol]
            i0, i10 = ks.index(0), ks.index(10)
            sd = np.sqrt(np.diag(V))
            ok = (abs(b[i0] - g["k0"][0]) <= 5e-4 and abs(sd[i0] - g["k0"][1]) <= 5e-4
                  and abs(b[i10] - g["k10"][0]) <= 5e-4 and abs(sd[i10] - g["k10"][1]) <= 5e-4
                  and abs(rg["slope"] - g["slope"][0]) <= 5e-3
                  and abs(rg["se"] - g["slope"][1]) <= 5e-3
                  and abs(rg["F"] - g["F"]) <= 5e-3)
            w("GATE: k=0 %+.4f (%.4f), k=10 %+.4f (%.4f); guidance line slope %+.4f (%.4f), F = %.3f"
              % (b[i0], sd[i0], b[i10], sd[i10], rg["slope"], rg["se"], rg["F"]))
            w("GATE against the record: %s" % ("PASS" if ok else "FAIL"))
            if not ok:
                w("stopped: the event study of record is not reproduced.")
                return 2
        x10 = expo(kc.UPDATE2010)
        for tag, extra in (("single schedule", None), ("2010 schedule held", x10)):
            t, crit = scan(b, V, G, expo, dates, extra)
            if t.empty:
                continue
            best = t.loc[t["Q"].idxmin()]
            inset = t[t["in_set95"]]
            w("\n  SCAN, %s" % tag)
            w("    best-fitting date %s: slope %+.4f (%.4f), F = %.3f, fit p = %.4f"
              % (best["date"], best["slope"], best["se"], best["F"], best["p_fit"]))
            w("    approximate 95%% set for the date: %s to %s (%d of %d months; contiguous: %s)"
              % (inset["date"].min(), inset["date"].max(), len(inset), len(t),
                 "yes" if len(inset) == (t["date"].between(inset["date"].min(), inset["date"].max())).sum() else "NO"))
            w("    %-24s %9s %8s %8s %9s %9s %7s" % ("named date", "slope", "se", "F", "fit p", "Q - Qmin", "in set"))
            for lab, D in NAMED:
                r = line(b, V, expo(D), extra)
                from scipy import stats as sps
                dq = r["Q"] - t["Q"].min()
                w("    %-24s %+9.4f %8.4f %8.3f %9.4f %9.2f %7s"
                  % (lab, r["slope"], r["se"], r["F"],
                     float(sps.f.sf(r["F"], r["q"], G - 1)), dq,
                     "yes" if dq <= crit else "no"))
            w("    every third month:")
            w("    %-12s %9s %8s %8s %9s %6s" % ("date", "slope", "se", "F", "Q - Qmin", "set"))
            for r in t.iloc[::3].itertuples():
                w("    %-12s %+9.4f %8.4f %8.3f %9.2f %6s"
                  % (r.date, r.slope, r.se, r.F, r.dQ, "*" if r.in_set95 else ""))
            t.insert(0, "variant", tag)
            t.insert(0, "outcome", oname)
            all_rows.append(t)
        w("\n  HORSE RACES (each slope with the other schedule or schedules held)")
        xs = {lab: expo(D) for lab, D in NAMED}
        labs = [l for l, _ in NAMED]
        combos = [(labs[0], labs[2]), (labs[1], labs[2]), (labs[0], labs[1]), tuple(labs)]
        for combo in combos:
            res, F, p, q = horse(b, V, G, [xs[l] for l in combo], list(combo))
            w("    " + " + ".join(c.split()[0] for c in combo)
              + "   fit F(%d, %d) = %.3f, p = %.4f" % (q, G - 1, F, p))
            for lab, s, se, tt, pp, vf in res:
                w("      %-24s %+9.4f (%.4f)  t = %+6.2f  p = %.4f  VIF %.1f"
                  % (lab, s, se, tt, pp, vf))
    pd.concat(all_rows, ignore_index=True).to_csv(
        os.path.join(out_dir, "datescan_%s.csv" % gcol), index=False)
    pd.DataFrame(es_rows).to_csv(os.path.join(out_dir, "eventstudy_%s.csv" % gcol), index=False)
    return 0


def run(in_csv, gcol, out_dir, chunk):
    lines = []

    def w(x=""):
        print(x, flush=True)
        lines.append(x)
    t0 = time.time()
    reader = lambda: pd.read_csv(
        in_csv, usecols=kc.USECOLS, chunksize=chunk,
        dtype={"art_unit": "string", "uspc_class": "string", "filing_date": "string",
               "first_oa_date": "string", "disposition_date": "string"},
        low_memory=False)
    print("two passes over the panel ...", flush=True)
    cell, oa, n_t, n_c = build(reader, gcol)
    import pyfixest
    w("ksr_08_date_scan.py  input %s" % in_csv)
    w("read took %.1f minutes; pyfixest %s" % ((time.time() - t0) / 60, pyfixest.__version__))
    rc = report(cell, oa, gcol, n_t, n_c, out_dir, w)
    w("\ntotal %.1f minutes" % ((time.time() - t0) / 60))
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "datescan_%s.txt" % gcol)
    with open(p, "w", encoding="ascii", errors="replace") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote %s" % p)
    return rc


# --------------------------------------------------------------------------
# self-test
# --------------------------------------------------------------------------
def synth_oa(rng, shift_days=0):
    """Filing cohorts k = -22..10 with first actions about 2.5 years later."""
    rows = []
    for k in range(KMIN, KMAX + 1):
        qi = k + E0
        start = pd.Timestamp(year=qi // 4, month=(qi % 4) * 3 + 1, day=1)
        wait = rng.gamma(6.0, 150.0, size=4000) + shift_days
        days = (start + pd.to_timedelta(wait.round(), unit="D")).normalize()
        s = pd.Series(1, index=days).groupby(level=0).sum()
        for arm in (0, 1):
            rows.append(pd.DataFrame({"qi": qi, "tr": arm, "oaday": s.index, "n": s.values}))
    return pd.concat(rows, ignore_index=True)


def selftest():
    fails = []

    def check(cond, msg):
        print(("  ok    " if cond else "  FAIL  ") + msg)
        if not cond:
            fails.append(msg)

    ks = [k for k in range(KMIN, KMAX + 1) if k != -LAG]
    dates = scan_dates()
    G = 400
    for seed, truth in ((1, dt.date(2006, 7, 1)), (2, dt.date(2007, 10, 1)), (3, dt.date(2005, 9, 1))):
        rng = np.random.default_rng(seed)
        oa = synth_oa(rng)
        expo = lambda D: exposure(oa, ks, D)
        n = len(ks)
        A = rng.normal(size=(n, n))
        V = (0.004 ** 2) * (0.6 * np.eye(n) + 0.4 * (A @ A.T) / n)
        b = -0.06 * expo(truth) + 0.01 + rng.multivariate_normal(np.zeros(n), V)
        t, crit = scan(b, V, G, expo, dates)
        best = dt.date.fromisoformat(t.loc[t["Q"].idxmin(), "date"])
        gap = abs((best.year - truth.year) * 12 + best.month - truth.month)
        check(gap <= 3, "seed %d: best date %s within three months of the planted %s" % (seed, best, truth))
        row = t[t["date"] == truth.isoformat()].iloc[0]
        check(bool(row["in_set95"]), "seed %d: the planted date is inside the 95%% set" % seed)
        far = dt.date(truth.year + (2 if truth.year < 2007 else -2), truth.month, 1)
        rowf = t[t["date"] == far.isoformat()].iloc[0]
        check(not bool(rowf["in_set95"]), "seed %d: a date two years off (%s) is outside the set" % (seed, far))
        # horse race: the true schedule keeps its slope, the other does not
        other = dt.date(2007, 10, 10) if truth.year < 2007 else dt.date(2006, 6, 26)
        res, _, _, _ = horse(b, V, G, [expo(truth), expo(other)], ["true", "other"])
        check(abs(res[0][3]) > 3 and abs(res[1][3]) < 3,
              "seed %d: in a horse race the true schedule survives (t %+.1f) and the other does not (t %+.1f)"
              % (seed, res[0][3], res[1][3]))
    # exposure against brute force, and the strict inequality
    rng = np.random.default_rng(9)
    oa = synth_oa(rng)
    D = dt.date(2007, 10, 10)
    x = exposure(oa, ks, D)
    d = oa[(oa.tr == 1) & (oa.qi == ks[10] + E0)]
    brute = d[d.oaday > pd.Timestamp(D)].n.sum() / d.n.sum()
    check(abs(x[10] - brute) < 1e-12, "exposure equals the brute-force share")
    on_day = pd.DataFrame({"qi": [ks[10] + E0], "tr": [1], "oaday": [pd.Timestamp(D)], "n": [10 ** 9]})
    x2 = exposure(pd.concat([oa, on_day]), ks, D)
    check(x2[10] < 0.001, "a first action ON the date is not counted as after it")
    check(np.all(np.diff(exposure(oa, ks, D)) >= -0.02), "exposure rises with filing cohort")
    # a control-arm shift must not move treated exposure
    oa3 = oa.copy()
    oa3.loc[oa3.tr == 0, "oaday"] += pd.Timedelta(days=400)
    check(np.allclose(exposure(oa3, ks, D), x), "exposure is read from the treated arm only")
    # half-year map: bin means re-referenced, against direct arithmetic
    rng = np.random.default_rng(4)
    bq = rng.normal(size=len(ks))
    full = dict(zip(ks, bq)); full[-LAG] = 0.0
    A, lab = half_year_map(ks)
    direct = [0.5 * (full[a] + full[c]) - 0.5 * (full[-17] + full[-16])
              for (a, c) in HALF_BINS if (a, c) != HALF_REF]
    check(np.allclose(A @ bq, direct), "half-year bins equal re-referenced bin means")
    check(lab[:2] == [-2, -1] and lab[2] == 1 and lab[-1] == 13 and 0 not in lab,
          "half-year labels run -2, -1, then 1 to 13 with the reference bin omitted")
    Vq = np.diag(rng.uniform(0.5, 1.5, len(ks)))
    sim = (A @ rng.multivariate_normal(np.zeros(len(ks)), Vq, size=40000).T).var(axis=1)
    check(np.allclose(sim, np.diag(A @ Vq @ A.T), rtol=0.06), "the mapped covariance matches simulation")
    check(abs(vif(np.arange(10.0), [np.arange(10.0) + 1e-9 * np.arange(10.0) ** 2]) ) > 1e6,
          "VIF explodes for collinear schedules")
    print("SELF-TEST %s" % ("PASSED" if not fails else "FAILED: %d" % len(fails)))
    return 1 if fails else 0


def main():
    global KMIN, HALF_BINS, GATE_ON
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", default=None)
    ap.add_argument("--grouping", default="uspc_class", choices=["uspc_class", "art_unit"])
    ap.add_argument("--out-dir", default=os.path.join(HERE, "_datescan"))
    ap.add_argument("--chunk", type=int, default=1000000)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--lead-from", type=int, default=None,
                    help="K8: open the lead window at this k (the record begins at k = -27, "
                         "2001Q1). Gates are skipped and output goes to _datescan_full.")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    if a.lead_from is not None and a.lead_from != KMIN:
        KMIN = a.lead_from
        start = KMIN if (KMIN % 2) == 1 else KMIN + 1
        HALF_BINS = [(k, k + 1) for k in range(start, 10, 2)]
        GATE_ON = False
        if a.out_dir == os.path.join(HERE, "_datescan"):
            a.out_dir = os.path.join(HERE, "_datescan_full")
    if not a.in_csv or not os.path.exists(a.in_csv):
        sys.exit("--in-csv is required and must exist")
    sys.exit(run(a.in_csv, a.grouping, a.out_dir, a.chunk))


if __name__ == "__main__":
    main()
