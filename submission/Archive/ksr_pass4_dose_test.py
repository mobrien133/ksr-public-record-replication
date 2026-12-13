r"""
ksr_pass4_dose_test.py
Tests whether the dose-response endpoints actually differ, which section 6.3
asserts from the monotonicity of three point estimates.

THE PROBLEM
  Section 6.3 reports the clean-band effect across three treated definitions,
  +1.0, -1.4 and -2.7 percentage points on allowance, and reads the ordering as
  evidence that the effect concentrates. Edit set 03 added a conservative
  comparison, -0.037 against a standard error of 0.018 computed as though the
  aggregate and core samples were independent. They are not: the core is a
  SUBSET of the aggregate, the estimates are positively correlated, and an
  independent-sample calculation is a bound rather than a test.

THE FIX
  Nesting is avoidable. Split the aggregate treated set into two DISJOINT
  groups and estimate both against the same controls in ONE regression:

    core     classes whose modal tier is MED under --treated-tcs 36,37
    ring     classes MED under the ALL definition but not in core
    control  classes whose modal tier is LOW (TC 16, 17)

  Then core and ring are disjoint, share a control group and a specification,
  and their difference is a linear contrast of two coefficients in a single
  fitted model. The Wald test uses the estimated covariance directly, so no
  independence assumption is needed anywhere.

  This is a sharper statement of the same claim. If the effect concentrates in
  the arts KSR governs, the core coefficient should be larger in magnitude than
  the ring coefficient, and the contrast tests exactly that.

WHAT IT REPORTS
  For allowance and log pendency, over the clean band 2007Q2 to 2008Q3, with
  the interim and post-Bilski windows included as controls exactly as in
  run_exam: the core effect, the ring effect, their difference, the standard
  error of the difference from the fitted covariance, and a two-sided p value.

LOCKED DESIGN DECISIONS
  1. CELL CONSTRUCTION MIRRORS run_exam. Disposed applications only, first
     action inside 2003-2025, nonempty class, business methods excluded,
     modal tier per class, weights = cell n, clustering on uspc_class.
  2. THE REPLICATION IS SUSPECT UNTIL THE CROSS-CHECK PASSES. Combined
     core-plus-control applications must land near 3,667,653 and the class
     counts near 311 and 133, the same guards the lag probe passed at 0.00%
     and 444 of 444.
  3. TWO PASSES over the panel, streaming, read-only.
  4. NO SUBSTITUTE FOR THE PAPER'S OWN NUMBERS. This adds a test; it does not
     re-estimate anything the manuscript reports.

USAGE (single line, no caret continuation):
  python ksr_pass4_dose_test.py --selftest
  python ksr_pass4_dose_test.py --in-csv "E:\Storage\Google Drive\Dissertation\KSR\ksr_app_level.csv"
"""
import argparse
import os
import sys

USECOLS = ["art_unit", "uspc_class", "is_business_method", "granted",
           "abandoned", "first_oa_date", "allowance_date", "pendency_days"]
EXAM_FROM, EXAM_TO = 2003, 2025
CORE_TC = {"36", "37"}
LOW_TC = {"16", "17"}


def qkey(q):
    """'2007Q2' -> 8029, matching ksr_03_estimate.py's ordering key."""
    return int(q[:4]) * 4 + int(q[-1]) - 1


def provisional(au2, is_bm, core_only):
    """core_only=True mirrors build_tier(df,'36,37'); False mirrors 'ALL'."""
    if is_bm == 1:
        return "HIGH"
    if core_only:
        if au2 in CORE_TC:
            return "MED"
        if au2 in LOW_TC:
            return "LOW"
        return "OTHER"
    return "LOW" if au2 in LOW_TC else "MED"


def modal(counts):
    out = {}
    for cls, d in counts.items():
        out[cls] = max(d.items(), key=lambda kv: kv[1])[0]
    if "705" in out:
        out["705"] = "HIGH"
    return out


def assign_groups(core_map, all_map):
    """core / ring / control, disjoint by construction."""
    g = {}
    for cls, t in all_map.items():
        if core_map.get(cls) == "MED":
            g[cls] = "core"
        elif t == "MED":
            g[cls] = "ring"
        elif t == "LOW" or core_map.get(cls) == "LOW":
            g[cls] = "control"
    return g


def selftest():
    fails = 0
    if qkey("2007Q2") - qkey("2007Q1") == 1 and qkey("2008Q1") - qkey("2007Q4") == 1:
        print("  PASS  qkey advances by one across quarters and year boundaries.")
    else:
        print("  FAIL  qkey is wrong."); fails += 1

    if (provisional("36", 0, True) == "MED" and provisional("21", 0, True) == "OTHER"
            and provisional("21", 0, False) == "MED"):
        print("  PASS  TC 21 is OTHER under the core definition and MED under ALL.")
    else:
        print("  FAIL  provisional tier differs from build_tier."); fails += 1

    if provisional("36", 1, True) == "HIGH" and provisional("16", 0, False) == "LOW":
        print("  PASS  business methods go HIGH; 16/17 stay LOW under both.")
    else:
        print("  FAIL  HIGH or LOW assignment is wrong."); fails += 1

    cm = {"100": "MED", "200": "OTHER", "300": "LOW"}
    am = {"100": "MED", "200": "MED", "300": "LOW"}
    g = assign_groups(cm, am)
    if g == {"100": "core", "200": "ring", "300": "control"}:
        print("  PASS  groups are disjoint: core, ring and control partition cleanly.")
    else:
        print("  FAIL  group assignment is wrong: %r" % g); fails += 1

    g2 = assign_groups({"100": "LOW"}, {"100": "LOW"})
    if g2 == {"100": "control"}:
        print("  PASS  a class MED under neither definition lands in control.")
    else:
        print("  FAIL  control fallback is wrong (the test can fail)."); fails += 1

    overlap = set(k for k, v in g.items() if v == "core") & \
        set(k for k, v in g.items() if v == "ring")
    if not overlap:
        print("  PASS  core and ring share no class, so the contrast is not nested.")
    else:
        print("  FAIL  core and ring overlap."); fails += 1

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
    import pyfixest as pf

    def prep(df):
        au2 = df["art_unit"].astype("string").str.replace(r"\D", "", regex=True).str[:2]
        bm = pd.to_numeric(df["is_business_method"], errors="coerce").fillna(0).astype(int)
        anchor = pd.to_datetime(df["first_oa_date"].fillna(df["allowance_date"]),
                                errors="coerce")
        gr = pd.to_numeric(df["granted"], errors="coerce").fillna(0).astype(int)
        ab = pd.to_numeric(df["abandoned"], errors="coerce").fillna(0).astype(int)
        out = df.assign(au2=au2.fillna(""), bm=bm, anchor=anchor, gr=gr, ab=ab,
                        cls=df["uspc_class"].astype("string").fillna(""),
                        pend=pd.to_numeric(df["pendency_days"], errors="coerce"))
        out = out[((out["gr"] == 1) | (out["ab"] == 1)) & out["anchor"].notna()
                  & (out["cls"].str.len() > 0)]
        out = out.assign(ay=out["anchor"].dt.year)
        return out[(out["ay"] >= EXAM_FROM) & (out["ay"] <= EXAM_TO)]

    reader = lambda: pd.read_csv(
        a.in_csv, usecols=USECOLS, chunksize=a.chunk,
        dtype={"art_unit": "string", "uspc_class": "string",
               "first_oa_date": "string", "allowance_date": "string"},
        low_memory=False)

    print("pass 1 of 2: class tier maps under both definitions ...")
    c_core, c_all = {}, {}
    for i, df in enumerate(reader(), 1):
        e = prep(df)
        if e.empty:
            continue
        for core_only, store in ((True, c_core), (False, c_all)):
            t = [provisional(x, b, core_only) for x, b in zip(e["au2"], e["bm"])]
            s = e.assign(t=t)
            s = s[s["t"].isin(["MED", "LOW"])]
            for (c, tt), k in s.groupby(["cls", "t"], observed=True).size().items():
                store.setdefault(c, {}).setdefault(tt, 0)
                store[c][tt] += int(k)
        print("  ... %d chunk(s)" % i, end="\r")
    print(" " * 40, end="\r")

    core_map, all_map = modal(c_core), modal(c_all)
    groups = assign_groups(core_map, all_map)
    n_core = sum(1 for v in groups.values() if v == "core")
    n_ring = sum(1 for v in groups.values() if v == "ring")
    n_ctrl = sum(1 for v in groups.values() if v == "control")

    print("pass 2 of 2: accumulating cells ...")
    acc = {}
    for i, df in enumerate(reader(), 1):
        e = prep(df)
        if e.empty:
            continue
        e = e.assign(grp=e["cls"].map(groups))
        e = e[e["grp"].notna()]
        if e.empty:
            continue
        q = e["anchor"].dt.year.astype(str) + "Q" + e["anchor"].dt.quarter.astype(str)
        lp = np.log(e["pend"].where(e["pend"] > 0))
        e = e.assign(q=q, lp=lp)
        g = e.groupby(["cls", "q", "grp"], observed=True).agg(
            n=("gr", "size"), g=("gr", "sum"), lps=("lp", "sum"),
            lpn=("lp", "count"))
        for k, r in g.iterrows():
            d = acc.setdefault(k, [0, 0, 0.0, 0])
            d[0] += int(r["n"]); d[1] += int(r["g"])
            d[2] += float(r["lps"]); d[3] += int(r["lpn"])
        print("  ... %d chunk(s)" % i, end="\r")
    print(" " * 40, end="\r")
    print()

    rows = [{"cls": k[0], "q": k[1], "grp": k[2], "n": v[0],
             "allowance_rate": v[1] / v[0] if v[0] else np.nan,
             "mean_log_pendency": v[2] / v[3] if v[3] else np.nan}
            for k, v in acc.items()]
    cell = pd.DataFrame(rows)
    cell["qk"] = cell["q"].map(qkey)
    cell["core"] = (cell["grp"] == "core").astype(int)
    cell["ring"] = (cell["grp"] == "ring").astype(int)
    cell["interim"] = ((cell["qk"] >= qkey("2006Q3")) & (cell["qk"] <= qkey("2007Q1"))).astype(int)
    cell["ksr_clean"] = ((cell["qk"] >= qkey("2007Q2")) & (cell["qk"] <= qkey("2008Q3"))).astype(int)
    cell["post_bilski"] = (cell["qk"] >= qkey("2008Q4")).astype(int)

    apps_core_ctrl = int(cell.loc[cell["grp"] != "ring", "n"].sum())
    print("=" * 78)
    print("CROSS-CHECKS")
    print("=" * 78)
    print("  core + control applications : %s   manuscript apps=: 3,667,653"
          % format(apps_core_ctrl, ","))
    print("  core classes    : %4d   manuscript: 311" % n_core)
    print("  control classes : %4d   manuscript: 133" % n_ctrl)
    print("  ring classes    : %4d   (the aggregate treated set minus the core)" % n_ring)
    d = abs(apps_core_ctrl - 3667653) / 3667653.0
    print("  relative difference : %.2f%%" % (100 * d))
    print("  VERDICT: %s" % ("matches; the test below is usable."
                             if d <= 0.02 else "does NOT match. Report this, not the test."))
    print()

    print("=" * 78)
    print("PASS 4 TEST: does the core effect differ from the ring effect?")
    print("=" * 78)
    print("  core and ring are DISJOINT and share one control group and one")
    print("  specification, so the contrast needs no independence assumption.")
    print()
    for out, lbl in (("allowance_rate", "allowance"), ("mean_log_pendency", "log pendency")):
        d0 = cell[cell[out].notna() & (cell["n"] > 0)]
        m = pf.feols(
            f"{out} ~ core:interim + ring:interim + core:ksr_clean + ring:ksr_clean"
            f" + core:post_bilski + ring:post_bilski | cls + q",
            data=d0, weights="n", vcov={"CRV1": "cls"})
        tt = m.tidy()
        names = list(tt.index)
        V = np.asarray(m._vcov)
        ic = [i for i, s in enumerate(names) if "core" in s and "ksr_clean" in s][0]
        ir = [i for i, s in enumerate(names) if "ring" in s and "ksr_clean" in s][0]
        b = tt["Estimate"].to_numpy()
        diff = b[ic] - b[ir]
        var = V[ic, ic] + V[ir, ir] - 2 * V[ic, ir]
        se = float(np.sqrt(var)) if var > 0 else float("nan")
        from scipy import stats
        p = 2 * (1 - stats.norm.cdf(abs(diff / se))) if se == se else float("nan")
        print("  %s" % lbl)
        print("    core effect (clean band) : %+.4f  (se %.4f)" % (b[ic], np.sqrt(V[ic, ic])))
        print("    ring effect (clean band) : %+.4f  (se %.4f)" % (b[ir], np.sqrt(V[ir, ir])))
        print("    difference core - ring   : %+.4f  (se %.4f)  p = %.4f" % (diff, se, p))
        print("    covariance term          : %+.6f" % V[ic, ir])
        print()
    print("  A negative difference on allowance and a positive one on pendency")
    print("  means the effect is larger where the standard binds, which is the")
    print("  concentration claim stated as a test rather than as an ordering.")


if __name__ == "__main__":
    main()
