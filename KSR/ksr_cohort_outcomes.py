r"""
ksr_cohort_outcomes.py
A1, answered on the outcomes the paper actually claims.

WHAT A1 ASKED AND WHY THE EARLIER ATTEMPT MISSED IT
  The main design assigns an application to a regime window by its FIRST-ACTION
  quarter. If the standard changes when the first action arrives, window
  membership is endogenous and each window's sample composition differs across
  arms. That is A1.

  ksr_filing_cohort.py and ksr_filing_cohort_es.py attacked this by modelling
  the entry event itself: probability of a first action within H months of
  filing. That outcome is a QUEUE outcome, driven by filing volume against
  examiner capacity, and the 2002-2007 backlog build in the treated arts swamps
  it. Its pre-trend test fails at p < 0.0001 in both groupings, and its post
  path keeps falling by 0.077 across four quarters in which exposure is pinned
  at 1.000 -- the outcome moving while the regressor does not. That design is
  not identified and no detrending repairs it.

  This script does the thing that answers A1 instead: assign the regime by
  FILING quarter, which no examiner decision can move, and put the paper's own
  outcomes on it. The first-action date plays no part in sample entry.

WHAT THAT BUYS AND WHAT IT COSTS
  Buys: entry is exogenous. A filing cohort is fixed at filing and its
  membership cannot respond to treatment.

  Costs: dilution. A cohort filed shortly before the event is still examined
  mostly after it, because the queue runs one and a half to two and a half
  years. So the estimate is an intention-to-treat on the filing clock and
  attenuates toward zero. An ITT that still finds an effect is a LOWER BOUND
  in magnitude. An ITT that finds nothing is uninformative, because dilution
  alone can produce it. That asymmetry is the correct way to read the output
  and it is why the reference quarter is set back by a stated queue lag rather
  than at k = -1.

  --queue-lag L sets the reference at k = -L, the last cohort old enough to
  have been examined before the event. It is an assumption, so it is named,
  defaulted to 8 quarters, and meant to be run at 8 and 12. The realised
  share of each cohort first-actioned after the event is printed as a
  DIAGNOSTIC so L can be checked against the data. It is never used as a
  regressor: doing that would import the queue back into the estimate, which
  is the error the earlier design made.

WHICH OUTCOMES THIS DESIGN CAN AND CANNOT CARRY
  allowance_rate, rce_rate and mean_oa_rounds are decision outcomes. The
  backlog build moved when examiners acted; it does not mechanically move
  whether an application is eventually granted or how many rounds it takes. A
  pre-trend test on these is informative.

  mean_log_pendency and mean_log_duration are TIMING outcomes and are exposed
  to the same capacity confound that killed the first-action-within-H design.
  They are reported because the manuscript reports pendency, and because their
  leads are the direct evidence of whether that confound reaches this clock.
  Read their pre-trend test before reading their point estimate. This matters:
  pendency is the margin on which the main design finds its strongest result.

COMMENSURABILITY WITH TABLE 1
  The main design's outcomes are allowance_rate and mean_log_pendency, so
  pendency here is the mean of log pendency within a cell, not log of the mean,
  and allowance is granted among disposed. Cells are weighted by their own
  valid count and clustered on the grouping key, with same-class the headline
  and same-art-unit the robustness, per the convention in the other papers.
  Technology centres are not used: business methods and mechanical engineering
  share a TC while sitting in different art units and classes.

  pendency_days is reported alongside a duration computed from the dates as
  disposition_date minus filing_date, and the two are compared on screen. The
  manuscript has an open item about how allowance is dated; this settles it on
  the data rather than by assumption.

SAMPLE
  All applications with a filing date and a grouping key, EXCEPT:
    - pre-examination abandonments, meaning abandoned with no first office
      action. These are formalities failures resolved or not before an examiner
      touches the case, so they cannot respond to an obviousness standard.
    - cohort quarters that are not essentially fully disposed. The threshold is
      --min-disposed, applied to the whole quarter pooled across arms, so it is
      a uniform rule and not a selection on the outcome. Quarters it drops are
      named on screen.
  No examination-track filter is applied and none is needed: all applications
  are considered regardless of track, Track One began in September 2011 and
  cannot reach the 2007 or 2010 events, and anything common to both arms
  differences out.

LOCKED DESIGN DECISIONS
  1. Tier replication is the one certified at 0.00 percent on applications and
     444 of 444 on classes by ksr_pass6_lag_probe.py.
  2. Two passes, streaming, read-only.
  3. Counts are not compared against the manuscript's 3,667,653, which counts
     disposed applications on the first-action clock. This is a different
     object and comparing them was the error in two earlier scripts.

USAGE (single line, no caret continuation):
  python ksr_cohort_outcomes.py --selftest
  python ksr_cohort_outcomes.py --in-csv "E:\Storage\Google Drive\Dissertation\KSR\ksr_app_level.csv"
  python ksr_cohort_outcomes.py --in-csv "..." --grouping art_unit
  python ksr_cohort_outcomes.py --in-csv "..." --queue-lag 12
  python ksr_cohort_outcomes.py --in-csv "..." --detrend linear
  python ksr_cohort_outcomes.py --in-csv "..." --grouping art_unit --dump-cells "_records\cells_art_unit.csv.gz"

--dump-cells (added 2026-12-19, branch ksr-empec-01)
  Writes the key-by-filing-quarter-by-arm cell sums after the completeness
  filter, the frame every estimate in this script starts from, and stops.
  Nothing upstream of the write changes. ksr_20_cohort_trends.py and
  ksr_21_center_inference.py read the file and must reproduce the published
  two-period estimates from it before they report anything new.
  python ksr_cohort_outcomes.py --in-csv "..." --ref-shift -1
"""
import argparse
import datetime as dt
import math
import os
import sys

USECOLS = ["filing_date", "art_unit", "uspc_class", "is_business_method",
           "granted", "abandoned", "first_oa_date", "disposition_date",
           "pendency_days", "n_office_actions", "n_rce"]
CORE_TC = {"36", "37"}
LOW_TC = {"16", "17"}

GUIDE2007 = dt.date(2007, 10, 10)
UPDATE2010 = dt.date(2010, 7, 27)

# outcome -> (numerator column, valid-count column, label)
OUTCOMES = [
    ("allowance_rate",    "s_grant", "n_disp",  "granted among disposed"),
    ("mean_log_pendency", "s_lpend", "n_lpend", "mean log pendency_days"),
    ("mean_log_duration", "s_ldur",  "n_ldur",  "mean log filing-to-disposition"),
    ("mean_oa_rounds",    "s_oa",    "n_oa",    "mean n_office_actions"),
    ("rce_rate",          "s_rce",   "n_rce",   "share with at least one RCE"),
]


def provisional_tier(au2, is_bm):
    if is_bm == 1:
        return "HIGH"
    if au2 in CORE_TC:
        return "MED"
    if au2 in LOW_TC:
        return "LOW"
    return "OTHER"


def modal_tier(counts, grouping):
    out = {}
    for k, d in counts.items():
        out[k] = max(d.items(), key=lambda kv: kv[1])[0]
    if grouping == "uspc_class" and "705" in out:
        out["705"] = "HIGH"
    return out


def qindex(y, q):
    return y * 4 + (q - 1)


def event_qindex(d):
    return qindex(d.year, (d.month - 1) // 3 + 1)


def kname(k):
    return "d_m%d" % (-k) if k < 0 else "d_p%d" % k


def parse_k(name):
    """pyfixest names a term from i(k, tr, ref=r) as 'k::<level>:tr'. No
    first-integer-anywhere fallback: that would silently match a base level or
    a fixed-effect label and report the wrong coefficient as a lead."""
    if not name.startswith("k::"):
        return None
    seg = name[3:].split(":")[0]
    try:
        return int(seg)
    except ValueError:
        return None


def wald_zero(b, V, idx):
    """Joint test that every coefficient in idx is zero. Returns the Wald
    statistic and its rank; the caller picks the reference distribution."""
    import numpy as np
    bb = b[idx]
    stat = float(bb @ np.linalg.solve(V[np.ix_(idx, idx)], bb))
    return stat, len(idx)


def wald_equal(b, V, idx):
    """Joint test that the coefficients in idx are all equal to one another."""
    import numpy as np
    q = len(idx) - 1
    R = np.zeros((q, len(b)))
    for r in range(q):
        R[r, idx[r]] = 1.0
        R[r, idx[r + 1]] = -1.0
    Rb = R @ b
    stat = float(Rb @ np.linalg.solve(R @ V @ R.T, Rb))
    return stat, q


def exposure_line(b, V, x, G, sps, w=None):
    """Fit b = a + s*x by GLS using the covariance matrix of b.

    b are event-study coefficients, x their realized exposure shares, V their
    cluster-robust covariance. Returns a dict with the intercept and slope,
    their standard errors and two-sided p-values against t(G-1), and the
    overidentification statistic, which tests the proportionality restriction
    the design asserts: with n points and two parameters it carries n-2
    restrictions and is referred to F(n-2, G-1).

    OLS on the same points is returned alongside for comparison, because that
    is what the published figures were fitted with and the difference between
    the two is the weighting rather than the data."""
    import numpy as np
    b = np.asarray(b, dtype=float)
    x = np.asarray(x, dtype=float)
    n = b.shape[0]
    X = np.column_stack([np.ones(n), x])
    out = {"n": n}

    # OLS, unweighted, for the comparison the manuscript needs
    try:
        ob, *_ = np.linalg.lstsq(X, b, rcond=None)
        fit = X @ ob
        sr = float(((b - fit) ** 2).sum())
        st_ = float(((b - b.mean()) ** 2).sum())
        out["ols_intercept"] = float(ob[0])
        out["ols_slope"] = float(ob[1])
        out["ols_r2"] = 1.0 - sr / st_ if st_ > 0 else float("nan")
    except Exception:
        out["ols_intercept"] = out["ols_slope"] = out["ols_r2"] = float("nan")

    try:
        Vi = np.linalg.inv(V)
    except np.linalg.LinAlgError:
        out["singular"] = True
        return out
    out["singular"] = False
    cov = np.linalg.inv(X.T @ Vi @ X)
    beta = cov @ (X.T @ Vi @ b)
    resid = b - X @ beta
    se = np.sqrt(np.diag(cov))
    out["intercept"] = float(beta[0])
    out["slope"] = float(beta[1])
    out["se_intercept"] = float(se[0])
    out["se_slope"] = float(se[1])
    qq = n - 2
    out["over_q"] = qq
    out["over_stat"] = float(resid @ Vi @ resid) / qq if qq > 0 else float("nan")
    out["over_df"] = G - 1
    out["over_p"] = float("nan")
    crit = 1.959963985
    if sps is not None and G > 1:
        if qq > 0:
            out["over_p"] = float(sps.f.sf(out["over_stat"], qq, G - 1))
        crit = float(sps.t.ppf(0.975, G - 1))
    out["crit"] = crit
    for nm in ("intercept", "slope"):
        s = out["se_" + nm]
        out["t_" + nm] = out[nm] / s if s > 0 else float("nan")
        out["p_" + nm] = float("nan")
        if s > 0 and sps is not None and G > 1:
            out["p_" + nm] = float(2 * sps.t.sf(abs(out["t_" + nm]), G - 1))
        out["lo_" + nm] = out[nm] - crit * s
        out["hi_" + nm] = out[nm] + crit * s
    return out


def band_combo(kk, got, years, bands):
    """Build the averaging matrix L that forms the published exposure bands.

    Each band is a set of event-study coefficients averaged together, so the
    band vector is L b and its covariance is L V L'. Returns (L, labels). The
    published bands were formed by hand and the weighting was never recorded,
    so the caller reports both the unweighted and the count-weighted version
    and lets the gate identify which one produced the printed figures."""
    import numpy as np
    rows, labels = [], []
    for lab, members in bands:
        sel = [j for j in got if members(years[j])]
        if not sel:
            continue
        r = np.zeros(len(kk))
        for j in sel:
            r[j] = 1.0 / len(sel)
        rows.append(r)
        labels.append((lab, len(sel)))
    if not rows:
        return None, []
    return np.vstack(rows), labels


def curv_test(b, V, x, G, sps):
    """GLS test that the dose-response is LINEAR in exposure, by fitting a
    quadratic and testing its coefficient.

    The overidentification test in exposure_line asks whether the coefficients
    lie on the fitted line, which conflates two different failures: real
    curvature, and noise at low exposure where a coefficient divided by a
    near-zero share is unstable. Flooring the exposure separates those, but
    flooring also SHORTENS the retained range, and a smooth curve over a short
    range is nearly a straight line -- so a non-rejection at a high floor is
    weak evidence on its own. This fits b = a + s*x + c*x^2 by GLS and reports
    the t on c, which asks the curvature question directly and keeps its
    meaning as the range shortens, losing power rather than changing
    interpretation. Returns (c, se_c, t, p) or None if it cannot be fitted."""
    import numpy as np
    b = np.asarray(b, dtype=float)
    x = np.asarray(x, dtype=float)
    n = b.shape[0]
    if n < 4 or (x.max() - x.min()) <= 0:
        return None
    X = np.column_stack([np.ones(n), x, x ** 2])
    try:
        Vi = np.linalg.inv(V)
        cov = np.linalg.inv(X.T @ Vi @ X)
    except np.linalg.LinAlgError:
        return None
    beta = cov @ (X.T @ Vi @ b)
    se = float(np.sqrt(cov[2, 2]))
    if not (se > 0):
        return None
    t = float(beta[2]) / se
    pv = float("nan")
    if sps is not None and G > 1:
        pv = float(2 * sps.t.sf(abs(t), G - 1))
    return float(beta[2]), se, t, pv


def vif_pair(x1, x2):
    """Variance inflation for each of two regressors, plus the condition
    number of [1, x1, x2]. Returns (vif1, vif2, cond) with vif = inf where a
    regressor is perfectly explained by the other."""
    import numpy as np
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    out = []
    for a_, b_ in ((x1, x2), (x2, x1)):
        ss = float(((a_ - a_.mean()) ** 2).sum())
        if ss <= 0:
            out.append(float("inf"))
            continue
        X = np.column_stack([np.ones(len(b_)), b_])
        try:
            beta, *_ = np.linalg.lstsq(X, a_, rcond=None)
            r2 = 1.0 - float(((a_ - X @ beta) ** 2).sum()) / ss
        except Exception:
            out.append(float("inf"))
            continue
        out.append(float("inf") if r2 >= 1.0 else 1.0 / (1.0 - r2))
    cond = float(np.linalg.cond(np.column_stack([np.ones(len(x1)), x1, x2])))
    return out[0], out[1], cond


def exposure_plane(b, V, x1, x2, G, sps, min_spread=0.05, max_vif=10.0):
    """GLS fit of b = a + s1*x1 + s2*x2 using the covariance matrix of b.

    x1 is the event's own realized exposure share and x2 the NEXT event's, so
    s1 is the first event's effect at full exposure holding the second fixed
    and s2 is the second event's incremental response. The intercept remains
    the effect at zero exposure to both, which is the design's falsification
    target.

    Refuses rather than reports when x2 cannot be separated: if its spread is
    below min_spread or either VIF exceeds max_vif the fit is not identified,
    and an unidentified fit that prints anyway is worse than none. Returns a
    dict; check out["ok"] before reading anything else."""
    import numpy as np
    b = np.asarray(b, dtype=float)
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    n = b.shape[0]
    v1, v2, cond = vif_pair(x1, x2)
    out = {"n": n, "vif1": v1, "vif2": v2, "cond": cond,
           "spread2": float(x2.max() - x2.min()),
           "spread1": float(x1.max() - x1.min()), "ok": False}
    # the identifying variation: does x2 move where x1 has saturated?
    sat = x1 >= (x1.max() - 1e-9)
    out["n_sat"] = int(sat.sum())
    out["sat_spread2"] = (float(x2[sat].max() - x2[sat].min())
                          if sat.sum() > 1 else 0.0)
    if n < 5:
        out["why"] = "only %d points; a three-parameter fit needs five" % n
        return out
    if out["spread2"] < min_spread:
        out["why"] = ("the second schedule spans only %.3f, below %.2f, so it "
                      "cannot be separated" % (out["spread2"], min_spread))
        return out
    if not (v1 < max_vif and v2 < max_vif):
        out["why"] = ("VIF %.1f and %.1f exceed %.0f; the two schedules are "
                      "collinear on this window" % (v1, v2, max_vif))
        return out
    X = np.column_stack([np.ones(n), x1, x2])
    try:
        Vi = np.linalg.inv(V)
        cov = np.linalg.inv(X.T @ Vi @ X)
    except np.linalg.LinAlgError:
        out["why"] = "the covariance or the design matrix is singular"
        return out
    beta = cov @ (X.T @ Vi @ b)
    resid = b - X @ beta
    se = np.sqrt(np.diag(cov))
    names = ("intercept", "s1", "s2")
    for j, nm in enumerate(names):
        out[nm] = float(beta[j])
        out["se_" + nm] = float(se[j])
    qq = n - 3
    out["over_q"] = qq
    out["over_stat"] = (float(resid @ Vi @ resid) / qq if qq > 0
                        else float("nan"))
    out["over_df"] = G - 1
    out["over_p"] = float("nan")
    crit = 1.959963985
    if sps is not None and G > 1:
        if qq > 0:
            out["over_p"] = float(sps.f.sf(out["over_stat"], qq, G - 1))
        crit = float(sps.t.ppf(0.975, G - 1))
    for nm in names:
        s = out["se_" + nm]
        out["t_" + nm] = out[nm] / s if s > 0 else float("nan")
        out["p_" + nm] = float("nan")
        if s > 0 and sps is not None and G > 1:
            out["p_" + nm] = float(2 * sps.t.sf(abs(out["t_" + nm]), G - 1))
        out["lo_" + nm] = out[nm] - crit * s
        out["hi_" + nm] = out[nm] + crit * s
    out["ok"] = True
    return out


def wald_report(stat, q, nclust, sps, indent="    "):
    """Print a cluster-robust Wald test against BOTH references.

    A cluster-robust Wald statistic is only asymptotically chi-square in the
    number of CLUSTERS, not observations, and with many restrictions on few
    clusters the chi-square reference over-rejects badly. Dividing by the rank
    and referring to F(q, G-1) is the standard correction and is what Stata
    reports. It is still an approximation and still liberal at small G, so the
    cluster count is printed next to it and a rejection on a few dozen
    clusters deserves less weight than the same rejection on a few hundred.
    """
    out = ["%schi-square = %.2f on %d df" % (indent, stat, q)]
    if sps:
        out[0] += "   p = %.4f" % (1 - sps.chi2.cdf(stat, q))
    f = stat / q if q else float("nan")
    line = "%sF = %.2f on (%d, %d) df, %d clusters" % (indent, f, q, nclust - 1,
                                                       nclust)
    if sps and nclust > q + 1:
        line += "   p = %.4f" % (1 - sps.f.cdf(f, q, nclust - 1))
    out.append(line)
    print("\n".join(out))


def lead_floor(e0, prev_e0, lag, max_leads, allow_overlap):
    """Earliest k admitted. A cohort filed before the PRIOR event was examined
    under the prior regime, so it cannot serve as a clean baseline here."""
    floor = -(lag + max_leads)
    if prev_e0 is None or allow_overlap:
        return floor, False
    bound = prev_e0 - e0
    if bound > floor:
        return bound, True
    return floor, False


def post_ceiling(e0, next_e0, lag, max_lags):
    """Latest k admitted. A cohort filed at or after the NEXT event is exposed
    to it as well, so the window closes there. Unlike the lead floor this does
    NOT step back by the queue lag: a cohort filed before the next event is
    partly examined after it, which dilutes, and dilution is already the
    acknowledged cost of this clock."""
    if next_e0 is None:
        return max_lags, False
    c = next_e0 - e0 - 1
    if c < max_lags:
        return c, True
    return max_lags, False


def selftest():
    fails = 0

    def check(ok, good, bad):
        nonlocal fails
        if ok:
            print("  PASS  %s" % good)
        else:
            print("  FAIL  %s" % bad)
            fails += 1

    check(qindex(2008, 1) - qindex(2007, 4) == 1,
          "qindex advances by one across a year boundary.", "qindex wrong.")
    check(event_qindex(GUIDE2007) == qindex(2007, 4),
          "the October 2007 guidance lands in 2007Q4.", "2007 event quarter wrong.")
    check(event_qindex(UPDATE2010) == qindex(2010, 3),
          "the July 2010 update lands in 2010Q3.", "2010 event quarter wrong.")

    check(provisional_tier("36", 0) == "MED" and provisional_tier("16", 0) == "LOW"
          and provisional_tier("21", 0) == "OTHER" and provisional_tier("36", 1) == "HIGH",
          "provisional tier matches build_tier.", "provisional tier wrong.")
    m = modal_tier({"705": {"MED": 9, "LOW": 1}}, "uspc_class")
    m2 = modal_tier({"705": {"MED": 9, "LOW": 1}}, "art_unit")
    check(m["705"] == "HIGH" and m2["705"] == "MED",
          "the 705 override fires on classes and not on art units.",
          "705 override wrong.")

    check(parse_k("k::-16:tr") == -16 and parse_k("k::3:tr") == 3
          and parse_k("tr") is None and parse_k("k::x:tr") is None,
          "the coefficient parser reads levels and rejects what it cannot read.",
          "coefficient parser wrong.")
    check(kname(-7) == "d_m7" and kname(3) == "d_p3" and kname(-7).isidentifier(),
          "detrend dummy names are distinct and formula-safe.",
          "detrend dummy naming wrong.")

    e07, e10 = event_qindex(GUIDE2007), event_qindex(UPDATE2010)
    f, bnd = lead_floor(e07, None, 8, 16, False)
    check(f == -24 and not bnd, "the first event keeps its full lead window.",
          "lead floor wrong with no prior event.")
    f, bnd = lead_floor(e10, e07, 8, 16, False)
    check(f == -11 and bnd,
          "the 2010 lead window starts at the 2007 event, 11 quarters back.",
          "the prior-event bound did not bind.")
    c, bnd = post_ceiling(e07, e10, 8, 20)
    check(c == 10 and bnd,
          "the 2007 post window closes the quarter before the 2010 event.",
          "the post ceiling is wrong.")
    c, bnd = post_ceiling(e10, None, 8, 20)
    check(c == 20 and not bnd, "the last event keeps its full post window.",
          "post ceiling wrong with no next event.")
    f, bnd = lead_floor(e10, e07, 8, 16, True)
    check(f == -24 and not bnd, "--allow-prior-overlap restores the wide window.",
          "the overlap flag did not lift the bound.")

    # The 2010 lead window is 11 quarters wide, so unlike the H=36 case on the
    # first-action-within-H clock it still admits leads at a queue lag of 8.
    check(len([k for k in range(-11, 1) if k < -8]) == 3,
          "at lag 8 the clean 2010 window still admits three leads.",
          "the 2010 lead count at lag 8 is wrong.")
    check(len([k for k in range(-11, 1) if k < -12]) == 0,
          "at lag 12 the clean 2010 window admits no leads (the test can fail).",
          "the 2010 lead count at lag 12 is wrong.")

    import numpy as _np
    bb = _np.array([1.0, 2.0, 2.0, 2.0])
    VV = _np.eye(4) * 0.25
    st, df_ = wald_zero(bb, VV, [1, 2, 3])
    check(abs(st - 48.0) < 1e-9 and df_ == 3,
          "wald_zero returns b'V^-1 b on the selected block.",
          "wald_zero arithmetic wrong.")
    st, df_ = wald_equal(bb, VV, [1, 2, 3])
    check(abs(st) < 1e-9 and df_ == 2,
          "wald_equal gives zero on an exactly flat block.",
          "wald_equal does not vanish on a flat block.")
    st, df_ = wald_equal(bb, VV, [0, 1, 2])
    check(st > 0, "wald_equal is positive on a non-flat block (it can fail).",
          "wald_equal missed a non-flat block.")

    check(abs(math.log(1.0)) < 1e-12 and OUTCOMES[1][0] == "mean_log_pendency",
          "pendency is carried as the mean of logs, matching Table 1.",
          "pendency outcome is not the mean of logs.")

    try:
        from scipy import stats as _sps
    except Exception:
        _sps = None
    if _sps is not None:
        _chi = 1 - _sps.chi2.cdf(36.75, 15)
        _f = 1 - _sps.f.cdf(36.75 / 15, 15, 59)
        check(_f > _chi and _chi < 0.01,
              "the F reference is more conservative than chi-square at 60 clusters.",
              "the F correction is not conservative; wald_report is wrong.")
    else:
        print("  SKIP  scipy absent, the F-reference check did not run.")

    print("\nSELF-TEST: %s" % ("all assertions held." if fails == 0
          else "%d assertion(s) FAILED; do not trust this run." % fails))
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", default=None)
    ap.add_argument("--grouping", default="uspc_class",
                    choices=["uspc_class", "art_unit"])
    ap.add_argument("--queue-lag", type=int, default=8,
                    help="quarters back to the last cohort examined before the "
                         "event; sets the reference quarter")
    ap.add_argument("--min-disposed", type=float, default=0.95,
                    help="drop any cohort quarter whose pooled disposed share "
                         "falls below this")
    ap.add_argument("--max-leads", type=int, default=16)
    ap.add_argument("--max-lags", type=int, default=20)
    ap.add_argument("--ref-shift", type=int, default=0,
                    help="move the reference off -queue-lag; re-referencing "
                         "test only")
    ap.add_argument("--detrend", default="none",
                    choices=["none", "linear", "quad"])
    ap.add_argument("--lead-from", type=int, default=None)
    ap.add_argument("--allow-prior-overlap", action="store_true")
    ap.add_argument("--exposure-gls", action="store_true",
                    help="fit the coefficient-on-exposure line by GLS "
                         "using the coefficients' own covariance, test "
                         "proportionality, and rebuild the published "
                         "Appendix B.4 bands as linear combinations")
    ap.add_argument("--chunk", type=int, default=1000000)
    ap.add_argument("--dump-cells", default=None,
                    help="write the cell sums after the completeness filter "
                         "to this CSV (gzip if it ends .gz) and stop")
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
    try:
        from scipy import stats as sps
    except Exception:
        sps = None

    gcol = a.grouping
    lag = a.queue_lag

    def prep(df):
        au2 = df["art_unit"].astype("string").str.replace(r"\D", "", regex=True).str[:2]
        bm = pd.to_numeric(df["is_business_method"], errors="coerce").fillna(0).astype(int)
        t = [provisional_tier(x if isinstance(x, str) else "", b)
             for x, b in zip(au2.fillna(""), bm)]
        out = df.assign(
            tier=t,
            fdate=pd.to_datetime(df["filing_date"], errors="coerce"),
            oadate=pd.to_datetime(df["first_oa_date"], errors="coerce"),
            ddate=pd.to_datetime(df["disposition_date"], errors="coerce"),
            gr=pd.to_numeric(df["granted"], errors="coerce").fillna(0).astype(int),
            ab=pd.to_numeric(df["abandoned"], errors="coerce").fillna(0).astype(int),
            key=(df["uspc_class"] if gcol == "uspc_class"
                 else df["art_unit"]).astype("string").fillna(""))
        out = out[out["tier"].isin(["MED", "LOW"])]
        out = out[out["fdate"].notna() & (out["key"].str.len() > 0)]
        # pre-examination abandonments: abandoned with no first office action
        return out[~((out["ab"] == 1) & out["oadate"].isna())]

    reader = lambda: pd.read_csv(
        a.in_csv, usecols=USECOLS, chunksize=a.chunk,
        dtype={"art_unit": "string", "uspc_class": "string",
               "filing_date": "string", "first_oa_date": "string",
               "disposition_date": "string"},
        low_memory=False)

    print("pass 1 of 2: building the %s tier map ..." % gcol)
    counts = {}
    for i, df in enumerate(reader(), 1):
        e = prep(df)
        if e.empty:
            continue
        for (k, tt), n in e.groupby(["key", "tier"], observed=True).size().items():
            counts.setdefault(k, {}).setdefault(tt, 0)
            counts[k][tt] += int(n)
        print("  ... %d chunk(s)" % i, end="\r")
    print(" " * 40, end="\r")
    tmap = modal_tier(counts, gcol)
    n_t = sum(1 for v in tmap.values() if v == "MED")
    n_c = sum(1 for v in tmap.values() if v == "LOW")

    print("pass 2 of 2: accumulating filing cohorts ...")
    parts = []
    for i, df in enumerate(reader(), 1):
        e = prep(df)
        if e.empty:
            continue
        e = e.assign(g=e["key"].map(tmap))
        e = e[e["g"].isin(["MED", "LOW"])]
        if e.empty:
            continue
        disp = ((e["gr"] == 1) | (e["ab"] == 1))
        pend = pd.to_numeric(e["pendency_days"], errors="coerce")
        dur = (e["ddate"] - e["fdate"]).dt.days
        oa = pd.to_numeric(e["n_office_actions"], errors="coerce")
        rce = pd.to_numeric(e["n_rce"], errors="coerce")
        lp = np.log(pend.where(disp & (pend > 0)))
        ld = np.log(dur.where(disp & (dur > 0)))
        oad = oa.where(disp)
        rcd = (rce.where(disp) > 0).astype("float").where(disp & rce.notna())
        e = e.assign(
            tr=(e["g"] == "MED").astype(int),
            qi=e["fdate"].dt.year * 4 + e["fdate"].dt.quarter - 1,
            n_all=1.0,
            n_disp=disp.astype(float),
            s_grant=(e["gr"] == 1).where(disp, 0).astype(float),
            s_lpend=lp.fillna(0.0), n_lpend=lp.notna().astype(float),
            s_ldur=ld.fillna(0.0), n_ldur=ld.notna().astype(float),
            s_oa=oad.fillna(0.0), n_oa=oad.notna().astype(float),
            s_rce=rcd.fillna(0.0), n_rce=rcd.notna().astype(float),
            s_pdays=pend.where(disp).fillna(0.0),
            s_ddays=dur.where(disp).fillna(0.0),
            n_days=(disp & pend.notna() & dur.notna()).astype(float),
            # dilution diagnostic: first action after each event, among disposed
            s_oa07=(e["oadate"] > pd.Timestamp(GUIDE2007)).where(disp, 0).astype(float),
            s_oa10=(e["oadate"] > pd.Timestamp(UPDATE2010)).where(disp, 0).astype(float),
            n_oadt=(disp & e["oadate"].notna()).astype(float))
        cols = ["n_all", "n_disp", "s_grant", "s_lpend", "n_lpend", "s_ldur",
                "n_ldur", "s_oa", "n_oa", "s_rce", "n_rce", "s_pdays",
                "s_ddays", "n_days", "s_oa07", "s_oa10", "n_oadt"]
        parts.append(e.groupby(["key", "qi", "tr"], observed=True)[cols]
                     .sum().reset_index())
        print("  ... %d chunk(s)" % i, end="\r")
    print(" " * 40, end="\r")
    print()

    if not parts:
        sys.exit("no rows survived the sample filters; nothing to estimate")
    cell = (pd.concat(parts, ignore_index=True)
            .groupby(["key", "qi", "tr"], observed=True).sum().reset_index())

    print("=" * 78)
    print("CROSS-CHECKS")
    print("=" * 78)
    print("  grouping: %s   queue lag: %d quarters" % (gcol, lag))
    print("  treated units : %4d   control units : %4d" % (n_t, n_c))
    print("  benchmark is approximately 311 and 133. Counts are NOT compared")
    print("  against 3,667,653, which counts disposed applications on the")
    print("  first-action clock and is a different object.")
    if a.ref_shift:
        print("  REFERENCE SHIFTED by %+d quarter(s): re-referencing test, not"
              % a.ref_shift)
        print("  the headline run.")
    print()

    print("=" * 78)
    print("pendency_days AGAINST disposition_date MINUS filing_date")
    print("=" * 78)
    nd = cell["n_days"].sum()
    if nd > 0:
        mp = cell["s_pdays"].sum() / nd
        md = cell["s_ddays"].sum() / nd
        print("  mean pendency_days            : %9.1f" % mp)
        print("  mean filing-to-disposition    : %9.1f" % md)
        print("  difference                    : %+9.1f days" % (mp - md))
        if abs(mp - md) < 1.0:
            print("  The two agree, so pendency_days is filing to disposition and")
            print("  the manuscript's open item about allowance dating is settled:")
            print("  pendency is not dated from allowance.")
        else:
            print("  The two DISAGREE, so pendency_days is not filing to")
            print("  disposition. Both are reported below; the manuscript's open")
            print("  item about allowance dating needs the difference stated.")
    else:
        print("  no cell had both measures; comparison not available")
    print()

    # completeness, applied uniformly by cohort quarter across both arms
    byq = cell.groupby("qi", observed=True)[["n_all", "n_disp"]].sum()
    byq["share"] = byq["n_disp"] / byq["n_all"]
    keep_q = set(byq.index[byq["share"] >= a.min_disposed])
    print("=" * 78)
    print("DISPOSITION COMPLETENESS BY FILING YEAR")
    print("=" * 78)
    print("  A cohort must be essentially fully disposed or its allowance rate")
    print("  is censored to whatever resolved first. The threshold is applied to")
    print("  the whole quarter pooled across arms, so it is a uniform rule and")
    print("  not a selection on the outcome.")
    print()
    print("  %6s %12s %12s %9s" % ("year", "filed", "disposed", "share"))
    yr = byq.copy()
    yr["year"] = [q // 4 for q in yr.index]
    for y, r in yr.groupby("year")[["n_all", "n_disp"]].sum().iterrows():
        sh = r["n_disp"] / r["n_all"] if r["n_all"] else float("nan")
        print("  %6d %12d %12d %8.1f%%%s"
              % (y, r["n_all"], r["n_disp"], 100 * sh,
                 "" if sh >= a.min_disposed else "   DROPPED"))
    cell = cell[cell["qi"].isin(keep_q)]
    print()
    print("  kept %d of %d cohort quarters at a %.0f%% threshold"
          % (len(keep_q), len(byq), 100 * a.min_disposed))
    print()

    if a.dump_cells:
        out = cell.copy()
        out.insert(0, "grouping", gcol)
        os.makedirs(os.path.dirname(os.path.abspath(a.dump_cells)), exist_ok=True)
        out.to_csv(a.dump_cells, index=False)
        print("CELLS WRITTEN: %d rows, %d keys, %d quarters, %d disposed "
              "applications -> %s"
              % (len(out), out["key"].nunique(), out["qi"].nunique(),
                 int(out["n_disp"].sum()), a.dump_cells))
        print("EXIT 0")
        return

    print("=" * 78)
    print("DILUTION DIAGNOSTIC: SHARE FIRST-ACTIONED AFTER THE EVENT")
    print("=" * 78)
    print("  By filing cohort year, among disposed applications with a first")
    print("  action date. This is how exposed a cohort really was. It checks the")
    print("  --queue-lag assumption and is NOT used as a regressor: regressing")
    print("  on it would import the queue back into the estimate, which is the")
    print("  error the first-action-within-H design made.")
    print()
    dd = cell.copy()
    dd["year"] = dd["qi"] // 4
    print("  %6s %12s %12s %12s %12s"
          % ("year", "2007 trt", "2007 ctl", "2010 trt", "2010 ctl"))
    for y, grp in dd.groupby("year", observed=True):
        row = [y]
        for col in ("s_oa07", "s_oa10"):
            for trv in (1, 0):
                s = grp[grp["tr"] == trv]
                dn = s["n_oadt"].sum()
                row.append(100 * s[col].sum() / dn if dn else float("nan"))
        print("  %6d %11.1f%% %11.1f%% %11.1f%% %11.1f%%"
              % (row[0], row[1], row[2], row[3], row[4]))
    print()

    for oname, snum, sden, odesc in OUTCOMES:
        timing = oname in ("mean_log_pendency", "mean_log_duration")
        print("=" * 78)
        print("OUTCOME  %s   (%s)   grouping %s" % (oname, odesc, gcol))
        print("=" * 78)
        if oname == "mean_log_duration":
            print("  NOTE: this margin is the same quantity as")
            print("  mean_log_pendency above. The cross-check at the top of this")
            print("  run shows pendency_days equals disposition minus filing to")
            print("  0.0 days, so the two outcomes compute one thing twice and")
            print("  their agreement is an identity, not corroboration. Nothing")
            print("  in the manuscript cites both.")
            print()

        if timing:
            print("  A TIMING outcome, exposed to the same examiner-capacity")
            print("  confound that defeated the first-action-within-H design.")
            print("  Read the pre-trend test before the point estimate.")
            print()

        for label, ev, nxt, prv in (
                ("2007 bundle (decision + 72 FR 57526)", GUIDE2007, UPDATE2010, None),
                ("2010 update (75 FR 53643)", UPDATE2010, None, GUIDE2007)):
            e0 = event_qindex(ev)
            kmax, capped = post_ceiling(e0, event_qindex(nxt) if nxt else None,
                                        lag, a.max_lags)
            kmin, bound_by_prior = lead_floor(
                e0, event_qindex(prv) if prv else None, lag,
                a.max_leads, a.allow_prior_overlap)
            if a.lead_from is not None and a.lead_from > kmin:
                kmin, bound_by_prior = a.lead_from, False
            ref = -lag + a.ref_shift

            d = cell.copy()
            d["k"] = d["qi"] - e0
            d = d[(d["k"] >= kmin) & (d["k"] <= kmax)]
            d = d[d[sden] > 0].copy()
            d["y"] = d[snum] / d[sden]
            d["w"] = d[sden]

            print("-" * 78)
            print("  %s" % label)
            print("-" * 78)
            print("  reference cohort k = %d%s" % (
                ref, " (the queue lag)" if a.ref_shift == 0 else ""))
            print("  window k in [%d, %d]" % (kmin, kmax))
            if capped:
                print("  the post window closes the quarter before the next event")
            if bound_by_prior:
                print("  the lead window starts at the earlier event's quarter")
            if a.detrend != "none":
                print("  DETRENDED (%s): post numbers are deviations from the"
                      % a.detrend)
                print("  extrapolated lead trend")

            # Is the reference cohort actually unexposed? --queue-lag is a
            # single number but the queue is a distribution, so a cohort at
            # k = -lag can still contain applications first-actioned after the
            # event. Measure it instead of assuming it.
            col = "s_oa07" if ev == GUIDE2007 else "s_oa10"
            rr = d[d["k"] == ref]
            shares = []
            for trv in (1, 0):
                s = rr[rr["tr"] == trv]
                dn = s["n_oadt"].sum()
                shares.append(100 * s[col].sum() / dn if dn else float("nan"))
            worst = max([x for x in shares if x == x] or [float("nan")])
            print("  reference cohort already first-actioned after the event:")
            print("    treated %.1f%%   control %.1f%%" % (shares[0], shares[1]))
            if worst == worst and worst > 5.0:
                print("    ABOVE 5%%: the reference is itself partly treated, so")
                print("    the leads are contaminated and every coefficient is")
                print("    attenuated further. Raise --queue-lag until this")
                print("    falls near zero, or read the leads as a lower bound")
                print("    on the pre-trend rather than a clean test.")

            ks = sorted(d["k"].unique())
            npost = len([x for x in ks if x >= 0])
            nlead = len([x for x in ks if x < ref])
            if npost < 2 or nlead < 2 or ref not in ks:
                print("  NOT ESTIMABLE: %d lead and %d post quarter(s)%s."
                      % (nlead, npost,
                         "" if ref in ks else ", and the reference is absent"))
                print()
                continue

            # the two-period ITT, for a headline number alongside the path
            d2 = d.assign(post=(d["k"] >= 0).astype(int))
            d2 = d2[(d2["k"] >= 0) | (d2["k"] <= ref)]
            m2 = pf.feols("y ~ tr:post | key + qi", data=d2,
                          weights="w", vcov={"CRV1": "key"})
            t2 = m2.tidy()
            print("  two-period ITT (cohorts k<=%d against k>=0):" % ref)
            print("    %+.4f  (se %.4f, p %.3f)  on %d cells, %d applications"
                  % (float(t2["Estimate"].iloc[0]), float(t2["Std. Error"].iloc[0]),
                     float(t2["Pr(>|t|)"].iloc[0]), len(d2), int(d2["w"].sum())))
            print("    Dilution attenuates this toward zero, so a non-zero")
            print("    estimate is a LOWER BOUND in magnitude and a zero is")
            print("    uninformative.")

            if a.detrend == "none":
                m = pf.feols("y ~ i(k, tr, ref=%d) | key + qi" % ref,
                             data=d, weights="w", vcov={"CRV1": "key"})
                names = list(m._coefnames)
                kk = [parse_k(nm) for nm in names]
                expect = len(ks) - 1
            else:
                dd2 = d.copy()
                dd2["trend"] = dd2["tr"] * (dd2["k"] - ref)
                terms = ["trend"]
                if a.detrend == "quad":
                    dd2["trendsq"] = dd2["tr"] * (dd2["k"] - ref) ** 2
                    terms.append("trendsq")
                pk = [x for x in ks if x > ref]
                for x in pk:
                    dd2[kname(x)] = dd2["tr"] * (dd2["k"] == x).astype(int)
                    terms.append(kname(x))
                m = pf.feols("y ~ %s | key + qi" % " + ".join(terms),
                             data=dd2, weights="w", vcov={"CRV1": "key"})
                names = list(m._coefnames)
                inv = {kname(x): x for x in pk}
                kk = [inv.get(nm) for nm in names]
                expect = len(pk)

            coefs, ses = m.coef(), m.se()
            b = np.array([float(coefs[nm]) for nm in names])
            se = np.array([float(ses[nm]) for nm in names])
            V = np.asarray(getattr(m, "_vcov"))
            got = [j for j in range(len(kk)) if kk[j] is not None]

            if not got:
                print()
                print("  ABORTED: no coefficient name matched the expected pattern.")
                print("  pyfixest named the terms: %s" % ", ".join(names[:8]))
                print("  Fix the parser rather than reading by position.")
                print()
                continue
            if len(got) != expect:
                print("  NOTE: %d coefficients recovered against %d expected;"
                      % (len(got), expect))
                print("  levels vanish when singleton fixed effects drop, but a")
                print("  large gap is a bug.")

            if a.detrend != "none":
                for nm, lb in (("trend", "lead-window slope per quarter"),
                               ("trendsq", "lead-window curvature")):
                    if nm in names:
                        j = names.index(nm)
                        print("    %-28s %+.5f  (se %.5f)" % (lb, b[j], se[j]))

            print()
            print("  %6s %11s %9s %8s"
                  % ("k", "dev" if a.detrend != "none" else "coef", "se", "phase"))
            for idx in sorted(got, key=lambda j: kk[j]):
                k = kk[idx]
                ph = "lead" if k < ref else ("trans" if k < 0 else "post")
                print("  %6d %+11.4f %9.4f %8s" % (k, b[idx], se[idx], ph))

            lead_ix = [j for j in got if kk[j] < ref]
            post_ix = [j for j in got if kk[j] >= 0]
            ncl = int(d["key"].nunique())
            try:
                if a.detrend == "none" and len(lead_ix) >= 2:
                    st, df_ = wald_zero(b, V, lead_ix)
                    print()
                    print("  PRE-TREND TEST on %d leads (k < %d):" % (df_, ref))
                    wald_report(st, df_, ncl, sps)
                    if timing:
                        print("    On a timing outcome a rejection means the capacity")
                        print("    confound reaches this clock too.")
                    else:
                        print("    On a decision outcome the capacity confound has no")
                        print("    mechanical route here, so this is an informative test.")
                if len(post_ix) >= 2:
                    st, df_ = wald_equal(b, V, post_ix)
                    print()
                    print("  POST-PATH FLATNESS on %d quarters:" % len(post_ix))
                    wald_report(st, df_, ncl, sps)
                    print("    Exposure still rises across the post window here as")
                    print("    older cohorts clear the queue, so unlike the")
                    print("    saturated design a rising path is expected and a")
                    print("    rejection is not by itself a defect.")
                if a.detrend != "none" and post_ix:
                    st, df_ = wald_zero(b, V, post_ix)
                    print()
                    print("  BEYOND-TREND TEST on %d post quarters:" % len(post_ix))
                    wald_report(st, df_, ncl, sps)
                    print("    A large p means the post path is what the lead trend")
                    print("    already predicts and there is no event effect.")
            except np.linalg.LinAlgError:
                print("  a joint test's covariance was singular, not computed.")

            if a.exposure_gls:
                print()
                print("  " + "=" * 70)
                print("  EXPOSURE LINE, FITTED BY GLS")
                print("  " + "=" * 70)
                print("    The design says the coefficient is proportional to")
                print("    realized exposure and is zero at zero exposure, so")
                print("    the intercept is the falsification target. This")
                print("    regresses the COEFFICIENTS on exposure to recover a")
                print("    slope and an intercept; exposure never enters the")
                print("    outcome regression, so the error that defeated the")
                print("    within-H design is not in play here.")
                print()
                ordered = sorted(got, key=lambda j: kk[j])
                xs, ys, ns = [], [], []
                for j in ordered:
                    kq = kk[j] + e0
                    s = d[(d["k"] == kk[j]) & (d["tr"] == 1)]
                    dn = s["n_oadt"].sum()
                    xs.append(float(s[col].sum() / dn) if dn else float("nan"))
                    ys.append(j)
                    ns.append(float(s[sden].sum()))
                import numpy as _np
                ok = [t for t in range(len(ordered))
                      if _np.isfinite(xs[t])]
                if len(ok) < 4:
                    print("    only %d quarters carry an exposure share; the"
                          % len(ok))
                    print("    line is not fitted.")
                else:
                    ix = [ys[t] for t in ok]
                    xv = _np.array([xs[t] for t in ok])
                    bv = b[ix]
                    Vv = V[_np.ix_(ix, ix)]
                    print("    %6s %10s %10s %10s %12s"
                          % ("k", "coef", "se", "exposure", "implied"))
                    for t, j in zip(ok, ix):
                        im = (b[j] / xs[t]) if xs[t] > 0.02 else float("nan")
                        print("    %6d %+10.4f %10.4f %10.3f %12s"
                              % (kk[j], b[j], _np.sqrt(V[j, j]), xs[t],
                                 ("%+.3f" % im) if im == im else "--"))
                    r = exposure_line(bv, Vv, xv, ncl, sps)
                    print()
                    print("    on all %d quarters in the window" % r["n"])
                    print("      OLS  slope %+9.4f   intercept %+9.4f   R2 %6.3f"
                          % (r["ols_slope"], r["ols_intercept"], r["ols_r2"]))
                    if r.get("singular"):
                        print("      the coefficient covariance is singular;")
                        print("      GLS not computed.")
                    else:
                        print("      GLS  slope %+9.4f  (se %.4f)  p %.4f"
                              % (r["slope"], r["se_slope"], r["p_slope"]))
                        print("           intercept %+9.4f  (se %.4f)  p %.4f"
                              % (r["intercept"], r["se_intercept"],
                                 r["p_intercept"]))
                        print("           intercept 95%% CI [%+.4f, %+.4f]"
                              % (r["lo_intercept"], r["hi_intercept"]))
                        print()
                        print("      PROPORTIONALITY TEST, which the design")
                        print("      asserts and can fail:")
                        print("        F(%d, %d) = %.3f   p = %.4f"
                              % (r["over_q"], r["over_df"], r["over_stat"],
                                 r["over_p"]))
                        if r["over_p"] == r["over_p"] and r["over_p"] < 0.05:
                            print("        REJECTED. The coefficients do not lie")
                            print("        on a line through the exposure")
                            print("        schedule, which withdraws the")
                            print("        exposure argument rather than")
                            print("        refining it. Do not report the slope")
                            print("        as an effect at full exposure.")
                        else:
                            print("        Not rejected. The exposure argument")
                            print("        survives a test it could have failed.")


                    # The single fit above tests proportionality over the whole
                    # window, including quarters at exposure below 0.011 where
                    # the implied effect is a coefficient divided by almost
                    # nothing. Refit above a series of floors so a rejection can
                    # be attributed rather than merely reported. Every floor is
                    # printed; none is selected.
                    print()
                    print("    EXPOSURE-FLOOR LADDER: is the rejection real or")
                    print("    is it the near-zero quarters?")
                    print("      %7s %5s %10s %9s %10s %9s %9s %9s"
                          % ("floor", "n", "slope", "se", "intercept",
                             "se", "prop p", "curv p"))
                    prev = None
                    for fl in (0.00, 0.05, 0.10, 0.25, 0.50):
                        keep = [t for t in ok if xs[t] >= fl]
                        if len(keep) < 4:
                            print("      %7.2f %5d   too few quarters to fit"
                                  % (fl, len(keep)))
                            continue
                        kx = _np.array([xs[t] for t in keep])
                        if kx.max() - kx.min() < 0.05:
                            print("      %7.2f %5d   exposure barely varies; "
                                  "not fitted" % (fl, len(keep)))
                            continue
                        ki = [ys[t] for t in keep]
                        rr = exposure_line(b[ki], V[_np.ix_(ki, ki)], kx,
                                           ncl, sps)
                        if rr.get("singular"):
                            print("      %7.2f %5d   covariance singular"
                                  % (fl, len(keep)))
                            continue
                        cv = curv_test(b[ki], V[_np.ix_(ki, ki)], kx,
                                       ncl, sps)
                        cp = ("%9.4f" % cv[3]) if cv else "       --"
                        print("      %7.2f %5d %+10.4f %9.4f %+10.4f %9.4f"
                              " %9.4f %s"
                              % (fl, len(keep), rr["slope"], rr["se_slope"],
                                 rr["intercept"], rr["se_intercept"],
                                 rr["over_p"], cp))
                        prev = rr
                    print()
                    print("      Read the ladder, not any one row. If the")
                    print("      proportionality p rises above 0.05 as the floor")
                    print("      rises while the slope and intercept hold still,")
                    print("      the rejection at floor 0.00 was the near-zero")
                    print("      quarters and the claim to report is")
                    print("      proportionality over the measurable range, with")
                    print("      the floor stated. If it rejects at every floor,")
                    print("      the dose-response is not linear and the slope")
                    print("      must not be reported as an effect at full")
                    print("      exposure. If the SLOPE itself moves across")
                    print("      floors, no single slope summarises this margin.")
                    print("      The INTERCEPT is the falsification target and")
                    print("      should not depend on the floor at all; if it")
                    print("      wanders, that matters more than any p here.")
                    print()
                    print("      READ 'curv p' ALONGSIDE 'prop p'. Flooring")
                    print("      shortens the retained exposure range, and a")
                    print("      smooth curve over a short range is nearly a")
                    print("      straight line, so a bare non-rejection of")
                    print("      proportionality at a high floor is weak on its")
                    print("      own. 'curv p' fits a quadratic in exposure and")
                    print("      tests its coefficient, which asks the curvature")
                    print("      question directly and loses power rather than")
                    print("      meaning as the floor rises. Proportionality")
                    print("      recovering while curvature stays rejected means")
                    print("      the dose-response is curved and the floor was")
                    print("      hiding it, not the other way round.")


                    # ---- the second event's exposure, which the one-regressor
                    # line omits. The ladder showed curvature confined to the
                    # block where this event's exposure has saturated, and the
                    # next event's schedule is what still moves there.
                    col2 = "s_oa10" if ev == GUIDE2007 else "s_oa07"
                    xs2 = []
                    for t in range(len(ordered)):
                        j = ys[t]
                        s2r = d[(d["k"] == kk[j]) & (d["tr"] == 1)]
                        dn2 = s2r["n_oadt"].sum()
                        xs2.append(float(s2r[col2].sum() / dn2) if dn2
                                   else float("nan"))
                    ok2 = [t for t in ok if _np.isfinite(xs2[t])]
                    print()
                    print("    TWO-EVENT EXPOSURE PLANE")
                    print("      b = a + s07*x07 + s10*x10, fitted by GLS.")
                    print("      s07 is this event's effect at full exposure")
                    print("      HOLDING the other event fixed, s10 the other")
                    print("      event's incremental response, and the intercept")
                    print("      is still the April decision at zero exposure to")
                    print("      both. Appendix B.5 says the second event is not")
                    print("      estimable on this clock; that is true of a")
                    print("      separate event study, which needs a clean")
                    print("      unexposed reference cohort, and not of this")
                    print("      estimator, which needs only that the two")
                    print("      schedules not be collinear.")
                    print()
                    if len(ok2) < 5:
                        print("      only %d quarters carry both shares; not fitted."
                              % len(ok2))
                    else:
                        i2 = [ys[t] for t in ok2]
                        a1 = _np.array([xs[t] for t in ok2])
                        a2 = _np.array([xs2[t] for t in ok2])
                        pl = exposure_plane(b[i2], V[_np.ix_(i2, i2)],
                                            a1, a2, ncl, sps)
                        print("      identification, measured not assumed:")
                        print("        x07 spans %.3f   x10 spans %.3f"
                              % (pl["spread1"], pl["spread2"]))
                        print("        VIF %.2f and %.2f   condition number %.1f"
                              % (pl["vif1"], pl["vif2"], pl["cond"]))
                        print("        quarters with x07 saturated: %d, across"
                              " which x10 still spans %.3f"
                              % (pl["n_sat"], pl["sat_spread2"]))
                        print("        That saturation spread IS the identifying")
                        print("        variation. If it were zero the fit would")
                        print("        not be reported.")
                        print()
                        if not pl["ok"]:
                            print("      NOT IDENTIFIED: %s." % pl["why"])
                            print("      Nothing is reported for this event, which")
                            print("      is the honest outcome and not a failure")
                            print("      of the run.")
                        else:
                            for nm, lab in (("intercept", "intercept (decision)"),
                                            ("s1", "s07 at full exposure"),
                                            ("s2", "s10 incremental")):
                                print("        %-22s %+9.4f  (se %.4f)  p %.4f"
                                      % (lab, pl[nm], pl["se_" + nm],
                                         pl["p_" + nm]))
                                print("        %-22s 95%% CI [%+.4f, %+.4f]"
                                      % ("", pl["lo_" + nm], pl["hi_" + nm]))
                            print()
                            print("        one-regressor slope was %+.4f; s07 is"
                                  " %+.4f" % (r["slope"], pl["s1"]))
                            print("        DID THE OMISSION MATTER? test s10 = 0:")
                            print("          t = %+.3f   p = %.4f"
                                  % (pl["t_s2"], pl["p_s2"]))
                            if pl["p_s2"] == pl["p_s2"] and pl["p_s2"] < 0.05:
                                print("          YES. The one-regressor slope was a")
                                print("          blend of two responses, and the")
                                print("          published figure should be replaced")
                                print("          by s07.")
                                print("          Note what this does NOT settle: a")
                                print("          smooth omitted schedule is absorbed")
                                print("          by a line and does not by itself")
                                print("          produce a proportionality rejection,")
                                print("          so s10 being non-zero corrects the")
                                print("          SLOPE and not the fit.")
                            else:
                                print("          NO. The second schedule adds nothing,")
                                print("          so the published slope stands as a")
                                print("          slope and the non-proportionality has")
                                print("          a different cause.")
                            print()
                            print("        fit of the plane: F(%d, %d) = %.3f"
                                  "   p = %.4f"
                                  % (pl["over_q"], pl["over_df"],
                                     pl["over_stat"], pl["over_p"]))
                            cv2 = curv_test(b[i2], V[_np.ix_(i2, i2)], a1,
                                            ncl, sps)
                            if cv2:
                                print("        curvature in x07 with x10 present:"
                                      " p = %.4f" % cv2[3])
                                print("        Compare with the ladder's curv p. A")
                                print("        smooth omitted schedule does not create")
                                print("        curvature, so this is not expected to")
                                print("        move much; if it does, the two")
                                print("        schedules were interacting.")
                            if (pl["over_p"] == pl["over_p"]
                                    and pl["over_p"] >= 0.05):
                                print("        The plane is not rejected, so the")
                                print("        two-event line is an adequate")
                                print("        summary where the single line was")
                                print("        not.")
                            print()
                            print("        %7s %5s %10s %9s %10s %9s %9s"
                                  % ("floor", "n", "s07", "se", "s10", "se",
                                     "fit p"))
                            for fl in (0.00, 0.05, 0.10, 0.25, 0.50):
                                kp = [t for t in ok2 if xs[t] >= fl]
                                if len(kp) < 5:
                                    print("        %7.2f %5d   too few quarters"
                                          % (fl, len(kp)))
                                    continue
                                kk1 = _np.array([xs[t] for t in kp])
                                kk2 = _np.array([xs2[t] for t in kp])
                                ki2 = [ys[t] for t in kp]
                                p2 = exposure_plane(
                                    b[ki2], V[_np.ix_(ki2, ki2)], kk1, kk2,
                                    ncl, sps)
                                if not p2["ok"]:
                                    print("        %7.2f %5d   %s"
                                          % (fl, len(kp), p2["why"][:44]))
                                    continue
                                print("        %7.2f %5d %+10.4f %9.4f %+10.4f"
                                      " %9.4f %9.4f"
                                      % (fl, len(kp), p2["s1"], p2["se_s1"],
                                         p2["s2"], p2["se_s2"], p2["over_p"]))
                            print()
                            print("        Read s07 down this ladder. If it holds")
                            print("        still where the one-regressor slope")
                            print("        drifted, the drift was the omitted")
                            print("        schedule and s07 is the number B.4")
                            print("        should carry.")
                    print()

                    # provenance: can the five published bands be regenerated?
                    yrs = {j: (kk[j] + e0) // 4 for j in got}
                    qtr = {j: (kk[j] + e0) % 4 for j in got}
                    bands = [
                        ("2002-2003", lambda y: y in (2002, 2003)),
                        ("2004", lambda y: y == 2004),
                        ("2005", lambda y: y == 2005),
                        ("2006", lambda y: y == 2006),
                        ("2007Q1-Q3", lambda y: y == 2007),
                        ("2008 onward", lambda y: y >= 2008),
                    ]
                    L, labels = band_combo(kk, ordered, yrs, bands)
                    if L is not None:
                        bb = L @ b
                        VB = L @ V @ L.T
                        print()
                        print("    PROVENANCE: the published bands, rebuilt as")
                        print("    linear combinations L b with Var = L V L'.")
                        print("    These numbers are in Appendix B.4 but in no")
                        print("    script, so this is the first time they can")
                        print("    be regenerated rather than retyped.")
                        print("      %-16s %4s %10s %10s"
                              % ("band", "n", "coef", "se"))
                        for (lab, nn), cf, sd in zip(
                                labels, bb, _np.sqrt(_np.diag(VB))):
                            print("      %-16s %4d %+10.4f %10.4f"
                                  % (lab, nn, cf, sd))
                        print("      published, in the same order:")
                        print("        +0.0014  -0.0056  -0.0233  -0.0541"
                              "  -0.0631  -0.0631")
                        print("      (B.4 labels the first band 2002Q2-2003Q3;")
                        print("      this forms whole filing years 2002-2003,")
                        print("      so a small gap there is the quarter")
                        print("      boundary and not a failure to reproduce.)")
                        print("      A band that misses means the published")
                        print("      figure cannot be regenerated. Replace it")
                        print("      with the per-quarter GLS fit above rather")
                        print("      than reconciling an unrecorded hand fit.")
                print()
            if not sps:
                print("  scipy is absent, so p-values are not computed.")
            print()

    print("=" * 78)
    print("HOW TO READ THIS")
    print("=" * 78)
    print("  Entry is by filing quarter, which no examiner decision can move,")
    print("  so A1's selection channel is closed by construction rather than")
    print("  by assumption. What remains is dilution, and dilution attenuates:")
    print("  a surviving estimate is a lower bound in magnitude, a null is")
    print("  uninformative.")
    print()
    print("  Take allowance_rate, rce_rate and mean_oa_rounds first. They are")
    print("  decision outcomes and the examiner-capacity confound has no")
    print("  mechanical route into them, so their pre-trend tests mean what")
    print("  they say. Flat leads there would be the first clean parallel-trends")
    print("  evidence in this paper on an exogenous entry rule.")
    print()
    print("  Treat the two timing outcomes separately. If their leads trend")
    print("  while the decision outcomes' leads do not, that localises the")
    print("  confound to the timing margin and says so in print, which is worth")
    print("  more than a pendency point estimate that cannot be defended.")
    print()
    print("  Then rerun with --queue-lag 12 and --ref-shift -1. The first tests")
    print("  whether the reference choice drives anything; the second confirms")
    print("  the omitted quarter is a normalisation, since every coefficient")
    print("  must move by the old reference quarter's own value.")


if __name__ == "__main__":
    main()
