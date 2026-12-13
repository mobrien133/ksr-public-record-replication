#!/usr/bin/env python3
"""
ksr_09_parts_and_dose.py
Two questions on the first-action clock, one read of the panel.

PART 1. WHICH PIECE OF TOTAL PENDENCY MOVED?
  The paper's duration outcome is log total pendency, filing to disposition.
  It is the sum of two intervals that mean different things:

    the WAIT, filing to first action. A queue outcome. It is finished when
      the application is dated, so a standard announced later cannot reach
      it, and it is driven by filings against examiner capacity.
    the TAIL, first action to disposition. Prosecution proper. This is where
      an examiner applying a new standard to this application spends time.

  ksr_05_truncation_probe.py showed the treated arts' median wait doubling
  between 2003 and 2010 while the control's flattened in 2008, and the
  first-action-interval run shows the wait's differential rising about 0.05
  log points a year from 2005 to 2006 onward, before certiorari. Total
  pendency contains that movement. So the 2007 rung is re-estimated on each
  piece. If the effect sits in the tail with quiet leads, the paper has a
  cleaner outcome than the one it leads with. If it sits in the wait, the
  headline is mostly the queue.

  The tail is not immune to the dating problem either: it runs FORWARD from
  the first action, so applications first-actioned in 2005 and 2006 spend
  part of their tail after October 2007. The share of each cohort's tail
  falling after the guidance is computed and printed, and the coefficients
  are fitted against it by GLS, as Section 6.5 does for the total.

PART 2. THE DOSE TEST, REPAIRED
  ksr_pass4_dose_test.py failed its own cross-check (6,801,157 applications
  against 3,667,653), because its "core" took whole classes, including their
  applications examined outside Technology Centers 3600 and 3700. Its output
  is unusable. This rebuilds the test so the core is exactly the estimator's:

    core     the estimator's treated classes, their applications in TC 36, 37
    control  the estimator's control classes, their applications in TC 16, 17
    ring     applications in TC 21, 24, 26, 28 (computing, networks,
             communications, semiconductors), which Section 6.3 names as the
             arts that dilute the aggregate. Units are class-by-ring.

  Core and ring are disjoint sets of applications, share one control group and
  one regression, and the contrast core minus ring uses the fitted covariance.
  The ring here is the four named centers and not everything else the
  estimator's default treated set sweeps in (which includes unclassified art
  units), so this tests the claim the paper states and not the wider pool.

LOCKED DESIGN DECISIONS
  1. Cells, weights, clustering and the modal tier rule mirror
     ksr_03_estimate.py (run_exam and run_local).
  2. GATES, class grouping. Sample 3,667,653 applications in 311 and 133
     classes. Part 1: the 2007 rung on log total pendency must reproduce
     +0.1110 (0.0210). Part 2: the core-against-control clean-band estimates
     must reproduce -0.0267 (0.0129) on allowance and +0.0745 (0.0228) on log
     pendency. Tolerance 0.0005. A failed gate stops that part.
     Art-unit grouping (Part 1 only) is gated on its cluster counts, 157 and
     148, because no art-unit rung is published to four decimals.
  3. Logs need positive days. Applications with a zero-day wait or tail drop
     from that piece only; the counts are printed.
  4. HonestDiD inputs for every piece are exported to KSR\\_parts in the
     layout ksr_06_honestdid_bisect.R reads.
  5. Read-only on the panel; writes to KSR\\_parts. One streaming read.

USAGE (single line each):
  python KSR\\ksr_09_parts_and_dose.py --selftest
  python KSR\\ksr_09_parts_and_dose.py --in-csv "E:\\Storage\\Google Drive\\Dissertation\\KSR\\ksr_app_level.csv"
OUTPUT: KSR\\_parts\\parts_and_dose.txt, parts_estimates.csv, parts_by_year.csv,
  ksr_es_local_decision_<class|artunit>_<piece>_betahat.csv and _sigma.csv
ASCII only.
"""

import argparse
import os
import re
import sys
import time

import numpy as np
import pandas as pd

GUIDE = pd.Timestamp("2007-10-10")
EXAM_FROM, EXAM_TO = 2003, 2025
RING_TC = ["21", "24", "26", "28"]
PIECES = [("logtotal", "log total pendency (filing to disposition)"),
          ("logwait", "log wait (filing to first action)"),
          ("logtail", "log tail (first action to disposition)"),
          ("granted", "allowance rate")]
USECOLS = ["filing_date", "uspc_class", "is_business_method", "art_unit", "granted",
           "abandoned", "first_oa_date", "allowance_date", "disposition_date",
           "pendency_days"]


def qkey(q):
    return int(q[:4]) * 10 + int(q[-1])


# --------------------------------------------------------------------------
# sample
# --------------------------------------------------------------------------
def reduce_chunk(df):
    for c in ("is_business_method", "granted", "abandoned"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    au2 = df["art_unit"].astype("string").str.replace(r"\D", "", regex=True).str[:2]
    tier = pd.Series("OTHER", index=df.index, dtype="object")
    tier[au2.isin(["16", "17"]).fillna(False)] = "LOW"
    tier[au2.isin(["36", "37"]).fillna(False)] = "MED"
    tier[au2.isin(RING_TC).fillna(False)] = "RING"
    tier[df["is_business_method"] == 1] = "HIGH"
    df["tier"] = tier
    fo = df["first_oa_date"].fillna("").astype("string")
    al = df["allowance_date"].fillna("").astype("string")
    sent = "9999-99-99"
    fo = fo.where(fo.str.len() >= 10, sent)
    al = al.where(al.str.len() >= 10, sent)
    anchor = fo.where(fo <= al, al)
    df["anchor"] = anchor.where(anchor != sent, "")
    cls = df["uspc_class"].astype("string").fillna("")
    keep = (df["tier"].isin(["MED", "LOW", "RING"]) & (df["anchor"] != "") &
            ((df["granted"] == 1) | (df["abandoned"] == 1)) & (cls.str.len() > 0))
    return df.loc[keep, ["filing_date", "uspc_class", "art_unit", "tier", "anchor",
                         "granted", "disposition_date", "pendency_days"]].copy()


def finish(s):
    s = s.copy()
    s["uspc_class"] = s["uspc_class"].astype(str)
    s["art_unit"] = s["art_unit"].astype("string").fillna("").astype(str)
    a = pd.to_datetime(s["anchor"].astype(str).str[:10], errors="coerce")
    f = pd.to_datetime(s["filing_date"].astype(str).str[:10], errors="coerce")
    d = pd.to_datetime(s["disposition_date"].astype(str).str[:10], errors="coerce")
    s["anchor_dt"], s["disp_dt"] = a, d
    s["yr"] = a.dt.year
    s = s[s["yr"].between(EXAM_FROM, EXAM_TO)].copy()
    s["yr"] = s["yr"].astype(int)
    s["aq"] = s["yr"].astype(str) + "Q" + s["anchor_dt"].dt.quarter.astype(str)
    pend = pd.to_numeric(s["pendency_days"], errors="coerce")
    wait = (s["anchor_dt"] - f.loc[s.index]).dt.days.astype(float)
    tail = (s["disp_dt"] - s["anchor_dt"]).dt.days.astype(float)
    s["wait"], s["tail"] = wait, tail
    s["logtotal"] = np.log(pend.where(pend > 0))
    s["logwait"] = np.log(wait.where(wait > 0))
    s["logtail"] = np.log(tail.where(tail > 0))
    s["granted"] = s["granted"].astype(float)
    # share of the tail falling after the guidance
    start = s["anchor_dt"].where(s["anchor_dt"] > GUIDE, GUIDE)
    after = (s["disp_dt"] - start).dt.days.astype(float).clip(lower=0)
    s["tail_after"] = (after / tail.where(tail > 0)).clip(upper=1.0)
    return s


def assign(sub, gcol):
    """Modal tier per unit among MED and LOW applications, as group_tier."""
    core = sub[sub["tier"].isin(["MED", "LOW"]) & (sub[gcol].str.len() > 0)]
    mode = core.groupby(gcol, observed=True)["tier"].agg(lambda x: x.value_counts().idxmax())
    core = core.assign(gtier=core[gcol].map(mode))
    core = core[core["gtier"].isin(["MED", "LOW"])].copy()
    core["treated"] = (core["gtier"] == "MED").astype(int)
    return core


# --------------------------------------------------------------------------
# part 1
# --------------------------------------------------------------------------
def fit_local(core, gcol, piece, lo, hi, ref=2006, brk=2007):
    import pyfixest as pf
    w = assign(core[core["yr"].between(lo, hi)], gcol)
    w = w[w[piece].notna()]
    cell = (w.groupby([gcol, "yr", "treated"], observed=True)
            .agg(n=(piece, "size"), y=(piece, "mean")).reset_index())
    cell["post"] = (cell["yr"] >= brk).astype(int)
    m = pf.feols("y ~ i(yr, treated, ref=%d) | %s + yr" % (ref, gcol), data=cell,
                 weights="n", vcov={"CRV1": gcol})
    names = list(m._coefnames)
    idx = sorted((int(re.search(r"(\d{4})", nm).group(1)), i)
                 for i, nm in enumerate(names) if ":treated" in nm)
    order = [i for _, i in idx]
    co = np.asarray(m.coef().values)[order]
    sig = np.asarray(m._vcov)[np.ix_(order, order)]
    mp = pf.feols("y ~ treated:post | %s + yr" % gcol, data=cell, weights="n",
                  vcov={"CRV1": gcol})
    r = mp.tidy().iloc[0]
    return {"years": [y for y, _ in idx], "coef": co, "se": np.sqrt(np.diag(sig)),
            "sigma": sig, "att": float(r["Estimate"]), "att_se": float(r["Std. Error"]),
            "n": int(len(w)), "G": int(w[gcol].nunique())}


def tail_line(res, expo, ref=2006):
    """GLS of the tail coefficients on the share of the tail after the
    guidance, exposure measured relative to the reference year's."""
    x = np.array([expo[y] - expo[ref] for y in res["years"]])
    X = np.column_stack([np.ones(len(x)), x])
    Vi = np.linalg.inv(res["sigma"])
    cov = np.linalg.inv(X.T @ Vi @ X)
    beta = cov @ (X.T @ Vi @ res["coef"])
    return beta, np.sqrt(np.diag(cov)), x


def part1(s, gcol, gtag, out_dir, w, est_rows, gate=True):
    core = assign(s, gcol)
    n_t = core.loc[core.treated == 1, gcol].nunique()
    n_c = core.loc[core.treated == 0, gcol].nunique()
    w("\n" + "=" * 78)
    w("PART 1, grouping %s: %d applications, %d treated and %d control units"
      % (gcol, len(core), n_t, n_c))
    w("=" * 78)
    if gate:
        want = (311, 133) if gcol == "uspc_class" else (157, 148)
        ok = (n_t, n_c) == want and abs(len(core) - 3667653) <= 3668
        w("GATE (sample and unit counts %d and %d): %s" % (want[0], want[1], "PASS" if ok else "FAIL"))
        if not ok:
            return 2
    w("  applications with a zero-day wait: %d; with a zero-day tail: %d (dropped from that piece)"
      % (int((core["wait"] <= 0).sum()), int((core["tail"] <= 0).sum())))
    expo = core[core.treated == 1].groupby("yr")["tail_after"].mean().to_dict()
    for lo in (2004, 2003):
        w("\n  first actions %d to 2010, reference 2006" % lo)
        for piece, label in PIECES:
            r = fit_local(s, gcol, piece, lo, 2010)
            if gate and gcol == "uspc_class" and lo == 2004 and piece == "logtotal":
                ok = abs(r["att"] - 0.1110) <= 5e-4 and abs(r["att_se"] - 0.0210) <= 5e-4
                w("  GATE (log total reproduces +0.1110 (0.0210); got %+.4f (%.4f)): %s"
                  % (r["att"], r["att_se"], "PASS" if ok else "FAIL"))
                if not ok:
                    return 3
            w("  %-46s ATT %+.4f (%.4f)" % (label, r["att"], r["att_se"]))
            w("      " + "  ".join("%d %+.3f (%.3f)" % (y, c, e)
                                    for y, c, e in zip(r["years"], r["coef"], r["se"])))
            est_rows.append({"grouping": gtag, "from": lo, "piece": piece, "att": r["att"],
                             "att_se": r["att_se"], "n": r["n"], "clusters": r["G"],
                             **{"b%d" % y: c for y, c in zip(r["years"], r["coef"])},
                             **{"se%d" % y: c for y, c in zip(r["years"], r["se"])}})
            if lo == 2004:
                stub = os.path.join(out_dir, "ksr_es_local_decision_%s_%s" % (gtag, piece))
                pd.DataFrame({"event_year": r["years"], "coef": r["coef"], "se": r["se"],
                              "period": ["pre" if y < 2007 else "post" for y in r["years"]]}
                             ).to_csv(stub + "_betahat.csv", index=False)
                pd.DataFrame(r["sigma"]).to_csv(stub + "_sigma.csv", index=False, header=False)
            if piece == "logtail" and lo == 2004:
                beta, se, x = tail_line(r, expo)
                w("      share of the treated arm's tail after 2007-10-10, by first-action year:")
                w("      " + "  ".join("%d %.3f" % (y, expo.get(y, float("nan")))
                                        for y in range(lo, 2011)))
                w("      GLS line of the tail coefficients on that share (relative to 2006):")
                w("        slope %+.4f (%.4f)   intercept %+.4f (%.4f)"
                  % (beta[1], se[1], beta[0], se[0]))
                w("        the slope is the tail effect at full exposure; the intercept should be zero")
    return 0


def by_year(s, gcol):
    core = assign(s, gcol)
    rows = []
    for (y, t), d in core[core["yr"].between(2003, 2012)].groupby(["yr", "treated"]):
        rows.append({"first_action_year": y, "treated": t, "n": len(d),
                     "wait_median_days": d["wait"].median(), "tail_median_days": d["tail"].median(),
                     "wait_geomean_days": float(np.exp(d["logwait"].mean())),
                     "tail_geomean_days": float(np.exp(d["logtail"].mean())),
                     "tail_share_after_guidance": d["tail_after"].mean(),
                     "allowance_rate": d["granted"].mean()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# part 2
# --------------------------------------------------------------------------
def dose_cells(s):
    core = assign(s, "uspc_class")
    core = core.assign(unit=core["uspc_class"], grp=np.where(core["treated"] == 1, "core", "control"))
    ring = s[s["tier"] == "RING"].copy()
    ring = ring.assign(unit=ring["uspc_class"] + "|ring", grp="ring")
    return core, ring


def cellify(d):
    c = (d.groupby(["unit", "uspc_class", "grp", "aq"], observed=True)
         .agg(n=("granted", "size"), allowance=("granted", "mean"),
              logpend=("logtotal", "mean")).reset_index())
    k = c["aq"].map(qkey)
    c["interim"] = ((k >= 20063) & (k <= 20071)).astype(int)
    c["clean"] = ((k >= 20072) & (k <= 20083)).astype(int)
    c["postb"] = (k >= 20084).astype(int)
    c["core"] = (c["grp"] == "core").astype(int)
    c["ring"] = (c["grp"] == "ring").astype(int)
    return c


def part2(s, w, est_rows, gate=True):
    import pyfixest as pf
    from scipy import stats as sps
    core, ring = dose_cells(s)
    w("\n" + "=" * 78)
    w("PART 2, the dose test")
    w("=" * 78)
    w("  core %d applications in %d classes; control %d in %d; ring %d in %d class-by-ring units"
      % (int((core.grp == "core").sum()), core.loc[core.grp == "core", "unit"].nunique(),
         int((core.grp == "control").sum()), core.loc[core.grp == "control", "unit"].nunique(),
         len(ring), ring["unit"].nunique()))
    cc = cellify(core)
    record = {"allowance": (-0.0267, 0.0129), "logpend": (0.0745, 0.0228)}
    for out in ("allowance", "logpend"):
        m0 = pf.feols("%s ~ core:interim + core:clean + core:postb | unit + aq" % out,
                      data=cc, weights="n", vcov={"CRV1": "uspc_class"})
        t0 = m0.tidy()
        r0 = t0.loc[t0.index.str.contains("clean")].iloc[0]
        ok = (abs(r0["Estimate"] - record[out][0]) <= 5e-4 and
              abs(r0["Std. Error"] - record[out][1]) <= 5e-4)
        w("\n  %s: core against control alone, clean band %+.4f (%.4f); record %+.4f (%.4f)%s"
          % (out, r0["Estimate"], r0["Std. Error"], record[out][0], record[out][1],
             ("   GATE " + ("PASS" if ok else "FAIL")) if gate else ""))
        if gate and not ok:
            w("  stopped: the core estimate of record is not reproduced.")
            return 4
        allc = cellify(pd.concat([core, ring], ignore_index=True))
        m = pf.feols("%s ~ core:interim + core:clean + core:postb + ring:interim + ring:clean"
                     " + ring:postb | unit + aq" % out, data=allc, weights="n",
                     vcov={"CRV1": "uspc_class"})
        names = list(m._coefnames)
        b = np.asarray(m.coef().values)
        V = np.asarray(m._vcov)
        G = allc["uspc_class"].nunique()
        find = lambda g, win: [i for i, nm in enumerate(names) if g in nm and win in nm][0]
        for win, lab in (("interim", "certiorari to decision"), ("clean", "clean band 2007Q2-2008Q3"),
                         ("postb", "2008Q4 onward")):
            i, j = find("core", win), find("ring", win)
            diff = b[i] - b[j]
            se = float(np.sqrt(V[i, i] + V[j, j] - 2 * V[i, j]))
            p = float(2 * sps.t.sf(abs(diff / se), G - 1))
            w("    %-26s core %+.4f (%.4f)   ring %+.4f (%.4f)   core - ring %+.4f (%.4f)  p = %.4f"
              % (lab, b[i], np.sqrt(V[i, i]), b[j], np.sqrt(V[j, j]), diff, se, p))
            est_rows.append({"grouping": "class", "piece": "dose_" + out, "window": win,
                             "core": b[i], "core_se": float(np.sqrt(V[i, i])), "ring": b[j],
                             "ring_se": float(np.sqrt(V[j, j])), "diff": diff, "diff_se": se,
                             "p": p, "clusters": G})
    w("\n  A core effect larger in magnitude than the ring effect, with a contrast")
    w("  distinguishable from zero, is the concentration claim as a test. A ring")
    w("  effect of the same size is the claim failing.")
    return 0


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def run(in_csv, out_dir, chunk):
    lines = []

    def w(x=""):
        print(x, flush=True)
        lines.append(x)
    t0 = time.time()
    parts, seen = [], 0
    for ch in pd.read_csv(in_csv, usecols=USECOLS, chunksize=chunk, dtype="string"):
        seen += len(ch)
        parts.append(reduce_chunk(ch))
        print("  read %d rows" % seen, flush=True)
    s = finish(pd.concat(parts, ignore_index=True))
    os.makedirs(out_dir, exist_ok=True)
    import pyfixest
    w("ksr_09_parts_and_dose.py  input %s" % in_csv)
    w("rows read %d; read took %.1f minutes; pyfixest %s"
      % (seen, (time.time() - t0) / 60, pyfixest.__version__))
    est = []
    rc1 = part1(s, "uspc_class", "class", out_dir, w, est)
    rc1b = part1(s, "art_unit", "artunit", out_dir, w, est)
    by_year(s, "uspc_class").to_csv(os.path.join(out_dir, "parts_by_year.csv"), index=False)
    rc2 = part2(s, w, est)
    pd.DataFrame(est).to_csv(os.path.join(out_dir, "parts_estimates.csv"), index=False)
    w("\nreturn codes: part 1 class %d, part 1 art unit %d, part 2 %d (0 = ran)" % (rc1, rc1b, rc2))
    w("total %.1f minutes" % ((time.time() - t0) / 60))
    with open(os.path.join(out_dir, "parts_and_dose.txt"), "w", encoding="ascii",
              errors="replace") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote %s" % os.path.join(out_dir, "parts_and_dose.txt"))
    return max(rc1, rc1b, rc2)


def synthetic(seed, tail_effect=0.15, ring_effect=0.0, n_cls=60, per=3000):
    """Effect planted in the TAIL only, for first actions from 2007-04-01, in
    the core arm; an optional effect in the ring."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_cls):
        kind = ("core", "control", "ring")[c % 3]
        au = {"core": "3612", "control": "1612", "ring": "2612"}[kind]
        filed = pd.Timestamp("2001-01-01") + pd.to_timedelta(rng.integers(0, 365 * 9, per), unit="D")
        wait = rng.gamma(4.0, 150.0, per) + 30
        anchor = filed + pd.to_timedelta(wait.round(), unit="D")
        eff = {"core": tail_effect, "control": 0.0, "ring": ring_effect}[kind]
        post = (anchor >= pd.Timestamp("2007-04-01")).astype(float)
        tail = (rng.gamma(4.0, 110.0, per) + 20) * np.exp(eff * post + rng.normal(0, 0.03))
        disp = anchor + pd.to_timedelta(tail.round(), unit="D")
        p = 0.65 - (0.05 * post if kind == "core" else 0.05 * post * (ring_effect != 0) if kind == "ring" else 0)
        g = (rng.random(per) < p).astype(int)
        rows.append(pd.DataFrame({
            "filing_date": filed.strftime("%Y-%m-%d"), "uspc_class": str(100 + c),
            "is_business_method": 0, "art_unit": au, "granted": g, "abandoned": 1 - g,
            "first_oa_date": anchor.strftime("%Y-%m-%d"), "allowance_date": "",
            "disposition_date": disp.strftime("%Y-%m-%d"),
            "pendency_days": (disp - filed).days}))
    return pd.concat(rows, ignore_index=True).astype("string")


def selftest():
    fails = []

    def check(cond, msg):
        print(("  ok    " if cond else "  FAIL  ") + msg)
        if not cond:
            fails.append(msg)

    quiet = lambda *_a, **_k: None
    for seed in (21, 22):
        s = finish(reduce_chunk(synthetic(seed)))
        tl = fit_local(s, "uspc_class", "logtail", 2004, 2010)
        wt = fit_local(s, "uspc_class", "logwait", 2004, 2010)
        check(abs(tl["att"] - 0.15) < 0.03, "seed %d: the planted tail effect is recovered (%+.3f)" % (seed, tl["att"]))
        check(abs(wt["att"]) < 3 * wt["att_se"], "seed %d: no effect is found in the wait (%+.3f, se %.3f)" % (seed, wt["att"], wt["att_se"]))
        est = []
        out = []
        rc = part2(s, out.append, est, gate=False)
        d = [e for e in est if e["piece"] == "dose_logpend" and e["window"] == "clean"][0]
        check(rc == 0 and d["p"] < 0.01 and d["diff"] > 0,
              "seed %d: core effect, no ring effect -> contrast detected (%+.3f, p %.4f)" % (seed, d["diff"], d["p"]))
        s2 = finish(reduce_chunk(synthetic(seed, ring_effect=0.15)))
        est2 = []
        part2(s2, quiet, est2, gate=False)
        d2 = [e for e in est2 if e["piece"] == "dose_logpend" and e["window"] == "clean"][0]
        check(d2["p"] > 0.05, "seed %d: equal core and ring effects -> no contrast (%+.3f, p %.4f)" % (seed, d2["diff"], d2["p"]))
    # tail exposure against brute force
    s = finish(reduce_chunk(synthetic(23)))
    r = s.iloc[0]
    for _, r in s.sample(200, random_state=1).iterrows():
        tot = (r["disp_dt"] - r["anchor_dt"]).days
        aft = max(0, (r["disp_dt"] - max(r["anchor_dt"], GUIDE)).days)
        if tot > 0 and abs(r["tail_after"] - aft / tot) > 1e-9:
            check(False, "tail share after the guidance disagrees with brute force")
            break
    else:
        check(True, "tail share after the guidance equals the brute-force share on 200 rows")
    check(s.loc[s["anchor_dt"] > GUIDE, "tail_after"].dropna().eq(1.0).all(),
          "a first action after the guidance has its whole tail after it")
    core, ring = dose_cells(s)
    check(set(core.index).isdisjoint(set(ring.index)), "core and ring share no application")
    rc = part1(s, "uspc_class", "class", os.path.join(os.environ.get("TEMP", "/tmp"), "ksr09_st"),
               quiet, [], gate=True)
    check(rc == 2, "the sample gate stops a panel that is not the estimator's (returned %d)" % rc)
    print("SELF-TEST %s" % ("PASSED" if not fails else "FAILED: %d" % len(fails)))
    return 1 if fails else 0


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", default=None)
    ap.add_argument("--out-dir", default=os.path.join(here, "_parts"))
    ap.add_argument("--chunk", type=int, default=1000000)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    if not a.in_csv or not os.path.exists(a.in_csv):
        sys.exit("--in-csv is required and must exist")
    sys.exit(run(a.in_csv, a.out_dir, a.chunk))


if __name__ == "__main__":
    main()
