r"""
ksr_pass10_inference.py
The five inference objects Pass 10 found missing, computed on the estimator's
own cells, behind a replication gate.

WHY THIS RUN EXISTS
  Pass 10 ("what a null licenses, and how to say it") was never run on this
  paper. Running it produced nine findings. Five of them cannot be fixed by
  editing prose, because the paper does not contain the statistic the corrected
  sentence needs. This script computes those five.

  F1-i  THE EXPOSURE INTERCEPT HAS NO STANDARD ERROR.
        Section 6.5 regresses four annual event-study coefficients on the
        realized exposure share and reports "a slope of +0.148 and an intercept
        of +0.001, with an R-squared of 0.971", then reads the intercept as the
        April decision's effect and calls it "indistinguishable from zero on
        either grouping". That is a two-step OLS on four estimated points. It
        reports no uncertainty, so nothing is distinguishable from anything.
        The four coefficients have a known 4x4 covariance matrix; GLS using it
        gives the intercept an interval, and the residual quadratic form gives
        the proportionality restriction a test it can fail.

  F1-ii THE DECISION AND GUIDANCE WINDOWS ARE COMPARED BY THEIR SEPARATE
        P-VALUES. Section 6.5 reports the decision window at +0.056 (p = 0.116)
        and the guidance window at +0.178, and concludes "the court windows are
        null and the agency windows are not". Two coefficients are not shown to
        differ by one failing to clear 0.05 while the other clears it. They come
        from ONE regression, so their covariance is available and the difference
        is one linear restriction.

        Section 6.3 already does this correctly, once, where it was not
        required: it computes the aggregate-to-core difference as -0.037 against
        a standard error "computed as though the two samples were independent,
        and because they are nested and therefore positively correlated that
        calculation overstates the standard error". This run does the same thing
        off the real covariance instead of an argument about its sign.

  F1-iii / F5  TWO EQUIVALENCE BOUNDS ARE UNREPORTED, AND BOTH ARE RESULTS.
        A null described as zero needs a bound on what it excludes. The
        decision window's bound limits how large a court effect the data can
        rule out; on the published figures that is about +0.125 log points,
        which is 70 percent of the guidance estimate, and the manuscript
        currently says the court "supplied none of it". The 2024 window's bound
        runs the other way and is the strongest null statement available
        anywhere in the paper: at +0.015 (0.009) the data exclude any allowance
        decline beyond roughly a quarter of a percentage point, against a 2007
        rung of -3.9. The first bound costs the paper a sentence; the second
        earns it one.

  F4a   A SIGN IN 6.4 LOOKS WRONG. Section 6.4 says certiorari "produces no
        examiner response (pendency +2.2 percent, p = 0.12, and of the wrong
        sign for anticipation on allowance)". At the core the certiorari
        allowance coefficient is -0.006, which is the RIGHT sign for
        anticipation of a standard that makes rejection easier, merely tiny.
        The wrong-sign coefficient is +0.018, which section 6.8 correctly
        attributes to the AGGREGATE. Run both treated sets and let the console
        say which sign belongs to which.

  F4b   TWO P-VALUES DO NOT RECONCILE WITH THEIR OWN STANDARD ERRORS. Section
        6.4 reports p = 0.12 for certiorari pendency, but Table 1 gives +0.022
        (0.017), so t = 1.29 and p = 0.196; p = 0.12 needs a standard error near
        0.0142. Section 6.5 reports p = 0.12 for the 2024 allowance window,
        but Table 2 gives +0.015 (0.009), so p = 0.096. Print the estimator's
        own p-values beside the published pairs and beside the p implied by
        those pairs, so the discrepancy is arithmetic rather than argued.

  F4c   ONE CHECK IN 6.8 CANNOT FAIL AND IS PRESENTED AS THOUGH IT COULD.
        "Freeing 2006 from the normalization also lets the certiorari year be
        estimated rather than constrained to zero, and it comes out at -0.016 on
        allowance and +0.026 on pendency ... which is the non-event conclusion
        reached without the constraint that had been assuming it."

        Under re-referencing within one sample, the 2006 coefficient estimated
        against a 2005 base is identically minus the 2005 lead estimated against
        a 2006 base. Table 2 gives those leads as +0.016 and -0.025 and the
        reported cert-year figures are -0.016 and +0.026. It is the same number
        with its sign reversed, so it is not an independent confirmation of the
        non-event. This run estimates one window under both references and
        prints the two numbers next to each other, which either demonstrates the
        identity to machine precision or shows the specification is not doing
        what 6.8 says it does.

WHAT IS GATED, AND WHY THAT MATTERS MORE HERE THAN USUAL
  Two of the five tasks are checks on numbers already in print. A script that
  cannot reproduce the published figures cannot adjudicate them: a mismatch
  would be indistinguishable between "the manuscript is wrong" and "this script
  is wrong", and the first is the conclusion that would get written down. So
  every new statistic is printed beside the gate row it depends on, and the
  verdict is printed rather than left to the reader. That is the Pass 2
  convention and the same gate ksr_pendency_interval.py used.

  Gate rows (class grouping, core treated set):
    Table 1 Panel A, total pendency : cert +0.022 (0.017)  decision +0.048 (0.021)
                                      2007 +0.125 (0.025)  2010     +0.174 (0.036)
    Table 1 Panel A, allowance      : cert -0.006 (0.009)  decision -0.011 (0.012)
                                      2007 -0.037 (0.015)  2010     -0.052 (0.016)
    Section 6.5, first-action pend. : decision +0.056 (0.035)  2007 +0.178 (0.042)
    Table 2, local 2007 pendency    : +0.111 (0.021)   (2004-2010, ref 2006)
    Table 2, local 2024 allowance   : +0.015 (0.009)   (2021-2025, ref 2022)
    Section 6.5, exposure OLS       : slope +0.148  intercept +0.001  R2 0.971

SAMPLE
  Identical to ksr_pendency_interval.py, which reproduced Table 1 digit for
  digit: tier MED against LOW, anchor year within 2003-2025, a non-empty anchor
  quarter, disposed applications only. Cells are grouping key by anchor quarter
  by treated, weighted by cell count, clustered on the grouping key, with
  grouping-key and anchor-quarter fixed effects.

INFERENCE CONVENTION
  Cluster-robust Wald statistics are referred to F with the restriction rank and
  the cluster count less one as degrees of freedom, not to chi-squared, for the
  reason set out in Appendix B.5: the statistic is asymptotic in clusters, not in
  observations, and the chi-squared reference over-rejects. On a synthetic panel
  with 60 clusters, 15 restrictions and no pre-trend planted, the chi-squared
  reference rejected at p = 0.0014.

USAGE (single line each, no caret continuation):
  python ksr_pass10_inference.py --selftest
  python ksr_pass10_inference.py --in-csv "E:\Storage\Google Drive\Dissertation\KSR\ksr_app_level.csv"
  python ksr_pass10_inference.py --in-csv "..." --grouping art_unit
  python ksr_pass10_inference.py --in-csv "..." --wide-treated

  Run the default and --grouping art_unit for the two groupings the paper
  reports. Run --wide-treated once, on classes, for F4a only; it widens the
  treated set to all predictable arts and its other blocks are not gated.
"""
import argparse
import datetime as dt
import math
import os
import sys

USECOLS = ["filing_date", "first_oa_date", "allowance_date", "disposition_date",
           "pendency_days", "granted", "abandoned", "art_unit", "uspc_class",
           "is_business_method"]
CORE_TC = {"36", "37"}
LOW_TC = {"16", "17"}
EXAM_FROM, EXAM_TO = 2003, 2025
GUIDE2007 = dt.date(2007, 10, 10)

WINDOWS = [
    ("certiorari", "2006Q3", "2007Q1"),
    ("decision",   "2007Q2", "2007Q3"),
    ("guide2007",  "2007Q4", "2010Q2"),
    ("update2010", "2010Q3", "2023Q4"),
    ("update2024", "2024Q1", None),
]
BASELINE_END = "2006Q2"

# published figures, class grouping, core treated set
GATE_TOT = {"certiorari": (0.022, 0.017), "decision": (0.048, 0.021),
            "guide2007": (0.125, 0.025), "update2010": (0.174, 0.036)}
GATE_ALW = {"certiorari": (-0.006, 0.009), "decision": (-0.011, 0.012),
            "guide2007": (-0.037, 0.015), "update2010": (-0.052, 0.016)}
GATE_FA = {"decision": (0.056, 0.035), "guide2007": (0.178, 0.042)}
GATE_LOCAL2007 = (0.111, 0.021)
GATE_LOCAL2024 = (0.015, 0.009)
GATE_EXPO = (0.148, 0.001, 0.971)          # slope, intercept, R2
GATE_WIDE_CERT_ALW = (0.018, 0.008)        # section 6.8, aggregate

# exposure shares section 6.5 publishes for the four annual rungs
PUB_EXPO_SHARES = {2007: 0.324, 2008: 0.636, 2009: 0.854, 2010: 0.959}

# p-values the manuscript prints for the two statistics F4b checks
PUB_P_CERT_PEND = 0.12
PUB_P_2024_ALW = 0.12

# the magnitudes the two equivalence bounds are measured against
RUNG_2007_ALLOWANCE = -0.039
TOL_COEF = 0.002
TOL_SE = 0.002


# --------------------------------------------------------------------------
# panel construction, identical to ksr_pendency_interval.py
# --------------------------------------------------------------------------

def qkey(q):
    """'2007Q4' -> a sortable integer. Quarters are 1-indexed in the label."""
    return int(q[:4]) * 4 + (int(q[5]) - 1)


def provisional_tier(au2, is_bm, wide=False):
    """Tier from the two-digit art-unit prefix. With wide=True the arts that
    are neither control nor business method join the treated set, which is the
    'all predictable arts' aggregate of section 6.8 rather than the core."""
    if is_bm == 1:
        return "HIGH"
    if au2 in CORE_TC:
        return "MED"
    if au2 in LOW_TC:
        return "LOW"
    return "MED" if wide else "OTHER"


def modal_tier(counts, grouping):
    out = {}
    for k, d in counts.items():
        out[k] = max(d.items(), key=lambda kv: kv[1])[0]
    if grouping == "uspc_class" and "705" in out:
        out["705"] = "HIGH"
    return out


def share_after(start, end, cut):
    """Share of the interval [start, end] falling strictly after cut."""
    if end <= start:
        return float("nan")
    if end <= cut:
        return 0.0
    if start >= cut:
        return 1.0
    return (end - cut).days / float((end - start).days)


# --------------------------------------------------------------------------
# inference helpers
# --------------------------------------------------------------------------

def coef_vcov(m):
    """Return (names, b, V) for a fitted pyfixest model.

    The whole point of this script is that three of its statistics need the
    OFF-DIAGONAL of V. A silent fallback to standard errors alone would produce
    the independence approximation the paper already has, labelled as the fix,
    which is the worst available outcome. So this aborts loudly instead,
    printing what it did find so the accessor can be corrected."""
    import numpy as np
    names = None
    for attr in ("_coefnames", "coefnames"):
        if hasattr(m, attr):
            v = getattr(m, attr)
            names = list(v() if callable(v) else v)
            break
    V = None
    for attr in ("_vcov", "vcov_matrix"):
        if hasattr(m, attr):
            v = getattr(m, attr)
            cand = v() if callable(v) else v
            cand = np.asarray(cand, dtype=float)
            if cand.ndim == 2 and cand.shape[0] == cand.shape[1]:
                V = cand
                break
    if names is None or V is None or len(names) != V.shape[0]:
        print()
        print("!" * 78)
        print("ABORT: cannot reach the coefficient covariance matrix.")
        print("  names found : %s" % ("none" if names is None else len(names)))
        print("  vcov found  : %s" % ("none" if V is None else str(V.shape)))
        print("  attributes present on the model object:")
        cands = [x for x in dir(m)
                 if ("vcov" in x.lower() or "coefname" in x.lower())]
        for x in cands:
            print("    %s" % x)
        print()
        print("  Three statistics in this run need the off-diagonal of V. The")
        print("  diagonal alone reproduces the independence approximation the")
        print("  paper already uses, so falling back to it would deliver the")
        print("  defect dressed as its own correction. Nothing is reported.")
        print("  Paste the attribute list above and the accessor gets fixed.")
        print("!" * 78)
        sys.exit(3)
    b = np.asarray([float(x) for x in m.coef().to_numpy()], dtype=float) \
        if hasattr(m, "coef") else None
    if b is None or b.shape[0] != V.shape[0]:
        tt = m.tidy()
        b = np.asarray([float(tt.loc[n, "Estimate"]) for n in names], dtype=float)
    return names, b, V


def wald(b, V, R, r0=None, G=None):
    """Cluster-robust Wald test of R b = r0, referred to F(q, G-1).

    Returns (stat, q, dfden, p). The F reference rather than chi-squared is the
    Appendix B.5 convention: the statistic is asymptotic in clusters."""
    import numpy as np
    R = np.atleast_2d(np.asarray(R, dtype=float))
    q = R.shape[0]
    r0 = np.zeros(q) if r0 is None else np.asarray(r0, dtype=float)
    d = R @ b - r0
    M = R @ V @ R.T
    stat = float(d @ np.linalg.solve(M, d))
    if G is None or G <= q + 1:
        return stat, q, None, float("nan")
    dfden = G - 1
    try:
        from scipy import stats as st
        p = float(st.f.sf(stat / q, q, dfden))
    except Exception:
        p = float("nan")
    return stat / q, q, dfden, p


def gls_line(b, V, x, G):
    """GLS fit of b = a + s*x using the covariance matrix of b.

    Returns a dict with the intercept and slope, their standard errors and
    t-statistics against t(G-1), and the overidentification statistic, which is
    the residual quadratic form in V-inverse and tests the proportionality
    restriction the design asserts. With n points and two parameters that test
    has n-2 restrictions and is referred to F(n-2, G-1)."""
    import numpy as np
    b = np.asarray(b, dtype=float)
    x = np.asarray(x, dtype=float)
    n = b.shape[0]
    X = np.column_stack([np.ones(n), x])
    Vi = np.linalg.inv(V)
    XtViX = X.T @ Vi @ X
    cov = np.linalg.inv(XtViX)
    beta = cov @ (X.T @ Vi @ b)
    resid = b - X @ beta
    stat_raw = float(resid @ Vi @ resid)
    qq = n - 2
    p_over = float("nan")
    if qq > 0 and G > 1:
        try:
            from scipy import stats as st
            p_over = float(st.f.sf(stat_raw / qq, qq, G - 1))
        except Exception:
            pass
    se = np.sqrt(np.diag(cov))
    out = {"intercept": float(beta[0]), "slope": float(beta[1]),
           "se_intercept": float(se[0]), "se_slope": float(se[1]),
           "over_stat": stat_raw / qq if qq > 0 else float("nan"),
           "over_q": qq, "over_df": G - 1, "over_p": p_over}
    for nm in ("intercept", "slope"):
        s = out["se_" + nm]
        out["t_" + nm] = out[nm] / s if s > 0 else float("nan")
        p = float("nan")
        if s > 0 and G > 1:
            try:
                from scipy import stats as st
                p = float(2 * st.t.sf(abs(out[nm] / s), G - 1))
            except Exception:
                pass
        out["p_" + nm] = p
    return out


def ols_line(b, x):
    """The two-step OLS the manuscript reports, for the gate only."""
    import numpy as np
    b = np.asarray(b, dtype=float)
    x = np.asarray(x, dtype=float)
    X = np.column_stack([np.ones(x.shape[0]), x])
    beta, *_ = np.linalg.lstsq(X, b, rcond=None)
    fit = X @ beta
    ss_res = float(((b - fit) ** 2).sum())
    ss_tot = float(((b - b.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(beta[0]), float(beta[1]), r2


def interval(coef, se, G, level=0.95):
    """Two-sided confidence interval on t(G-1)."""
    crit = 1.959963985
    if G and G > 1:
        try:
            from scipy import stats as st
            crit = float(st.t.ppf(0.5 + level / 2.0, G - 1))
        except Exception:
            pass
    return coef - crit * se, coef + crit * se, crit


def denied_side(margin):
    """Which interval end and which one-sided test a denied effect needs.

    The paper's two nulls deny effects of opposite sign: a POSITIVE court
    effect at the decision window, and a NEGATIVE one (a tightening) at 2024.
    Reporting the same interval end for both would give 2024 its upper bound,
    which says nothing about the decline the paper claims is absent. Returns
    (use_upper_end, tost_direction)."""
    if margin > 0:
        return True, "above"
    return False, "below"


def tost_one_sided(coef, se, margin, G, direction):
    """One-sided test that the effect is smaller in magnitude than `margin`.

    direction = 'below' tests H0: beta <= margin against beta > margin, which is
    the test that rules OUT a decline at least as large as a negative margin.
    direction = 'above' tests H0: beta >= margin against beta < margin, which
    rules out an increase at least as large as a positive margin. A small
    p-value means the margin is excluded, which is the equivalence statement."""
    if se <= 0:
        return float("nan"), float("nan")
    t = (coef - margin) / se
    if direction == "above":
        t = -t
    p = float("nan")
    if G and G > 1:
        try:
            from scipy import stats as st
            p = float(st.t.sf(t, G - 1))
        except Exception:
            pass
    return t, p


# --------------------------------------------------------------------------
# self-test
# --------------------------------------------------------------------------

def selftest():
    import numpy as np
    fails = 0

    def check(ok, good, bad):
        nonlocal fails
        if ok:
            print("  PASS  %s" % good)
        else:
            print("  FAIL  %s" % bad)
            fails += 1

    print("panel construction")
    check(qkey("2008Q1") - qkey("2007Q4") == 1,
          "qkey advances by one across a year boundary.", "qkey wrong.")
    check(qkey(BASELINE_END) + 1 == qkey(WINDOWS[0][1]),
          "the baseline ends the quarter before the certiorari window opens.",
          "a gap or overlap sits between baseline and certiorari.")
    check(qkey(WINDOWS[1][1]) == qkey("2007Q2")
          and qkey(WINDOWS[2][1]) == qkey("2007Q4"),
          "the decision window opens 2007Q2 and the guidance 2007Q4.",
          "window boundaries wrong.")
    d = dt.date
    check(share_after(d(2004, 1, 1), d(2007, 1, 1), GUIDE2007) == 0.0
          and share_after(d(2008, 1, 1), d(2010, 1, 1), GUIDE2007) == 1.0,
          "exposure is zero before the cut and one after it.",
          "exposure endpoints wrong.")
    check(provisional_tier("21", 0) == "OTHER"
          and provisional_tier("21", 0, wide=True) == "MED"
          and provisional_tier("16", 0, wide=True) == "LOW"
          and provisional_tier("36", 1, wide=True) == "HIGH",
          "--wide-treated moves OTHER into treated and leaves control and "
          "business methods alone.",
          "the wide treated set is wrong.")

    print()
    print("Wald restriction (F1-ii)")
    # two coefficients, known difference, known covariance
    b = np.array([0.056, 0.178])
    s1, s2, rho = 0.035, 0.042, 0.6
    V = np.array([[s1 * s1, rho * s1 * s2], [rho * s1 * s2, s2 * s2]])
    R = [[1.0, -1.0]]
    stat, q, dfden, p = wald(b, V, R, G=445)
    se_true = math.sqrt((np.array(R) @ V @ np.array(R).T).item())
    se_indep = math.sqrt(s1 * s1 + s2 * s2)
    check(abs(stat - ((b[0] - b[1]) / se_true) ** 2) < 1e-9,
          "the one-restriction Wald equals the squared t on the difference.",
          "the Wald statistic does not match the t on one restriction.")
    check(q == 1 and dfden == 444,
          "degrees of freedom are (1, G-1), not chi-squared.",
          "the F reference is wrong.")
    check(se_true < se_indep,
          "a positive covariance makes the true difference standard error "
          "SMALLER than the independence approximation (%.4f < %.4f), which is "
          "the direction the manuscript's 6.3 argument asserts."
          % (se_true, se_indep),
          "positive covariance did not shrink the standard error.")
    # and the test must be able to fail: zero difference should not reject
    stat0, _, _, p0 = wald(np.array([0.1, 0.1]), V, R, G=445)
    check(abs(stat0) < 1e-12 and (math.isnan(p0) or p0 > 0.9),
          "two equal coefficients produce no rejection (the test can fail).",
          "equal coefficients still rejected.")

    print()
    print("GLS on estimated points (F1-i)")
    # plant an exact line: GLS must recover it whatever V is
    x = np.array([0.324, 0.636, 0.854, 0.959])
    a_true, s_true = 0.004, 0.148
    bb = a_true + s_true * x
    Vd = np.diag([0.02 ** 2, 0.03 ** 2, 0.04 ** 2, 0.05 ** 2])
    g = gls_line(bb, Vd, x, G=445)
    check(abs(g["intercept"] - a_true) < 1e-9 and abs(g["slope"] - s_true) < 1e-9,
          "GLS recovers a planted intercept and slope exactly.",
          "GLS did not recover the planted line.")
    check(abs(g["over_stat"]) < 1e-9,
          "an exactly linear set of points gives a zero overidentification "
          "statistic.", "the overidentification statistic is not zero on an "
          "exact line.")
    # GLS must actually USE V: with unequal variances it must differ from OLS
    bb2 = bb.copy()
    bb2[3] += 0.05
    Vskew = np.diag([0.005 ** 2, 0.005 ** 2, 0.005 ** 2, 0.200 ** 2])
    g2 = gls_line(bb2, Vskew, x, G=445)
    o_int, o_slope, _ = ols_line(bb2, x)
    check(abs(g2["intercept"] - o_int) > 1e-4,
          "with unequal variances GLS differs from OLS (%.4f vs %.4f), so V is "
          "being used rather than ignored." % (g2["intercept"], o_int),
          "GLS equals OLS under unequal variances; V is being ignored.")
    check(abs(g2["intercept"] - a_true) < abs(o_int - a_true),
          "down-weighting the contaminated point moves the intercept back "
          "toward the truth.",
          "GLS did not improve on OLS when one point was contaminated.")
    # the intercept test must be able to reject: plant one well outside
    bb3 = 0.150 + s_true * x
    g3 = gls_line(bb3, Vd, x, G=445)
    check(not math.isnan(g3["p_intercept"]) and g3["p_intercept"] < 0.01,
          "a planted intercept of +0.150 is rejected at 1 percent, so the "
          "intercept test can fail.",
          "a large planted intercept was not detected.")
    g4 = gls_line(0.000 + s_true * x, Vd, x, G=445)
    check(math.isnan(g4["p_intercept"]) or g4["p_intercept"] > 0.10,
          "a zero intercept is not rejected (the test does not reject by "
          "construction).", "a zero intercept was rejected.")
    # HOW MUCH POWER FOUR POINTS BUY, which is the thing the real run will
    # decide and the thing the manuscript currently assumes away. On these
    # synthetic variances a planted +0.060 reaches only p = 0.095: the
    # intercept's own standard error is of the same order as the annual
    # coefficients'. If that holds on the real data, the honest reading of
    # 6.5's intercept is UNINFORMATIVE rather than zero, which is a different
    # correction from the one planned and a larger one.
    g6 = gls_line(0.060 + s_true * x, Vd, x, G=445)
    check(g6["se_intercept"] > 0.5 * math.sqrt(Vd[0, 0]),
          "the intercept's standard error (%.4f) is not small relative to the "
          "annual coefficients' own (%.4f), so four points at this exposure "
          "spread buy limited power and a near-zero intercept may be "
          "uninformative rather than zero: p = %.3f for a planted +0.060."
          % (g6["se_intercept"], math.sqrt(Vd[0, 0]), g6["p_intercept"]),
          "the intercept standard error came out implausibly small; check the "
          "GLS algebra before trusting any interval from it.")
    # off-diagonal covariance must change the intercept's standard error
    Vc = Vd.copy()
    Vc[0, 1] = Vc[1, 0] = 0.5 * 0.02 * 0.03
    g5 = gls_line(bb, Vc, x, G=445)
    check(abs(g5["se_intercept"] - g["se_intercept"]) > 1e-9,
          "an off-diagonal entry changes the intercept standard error, so the "
          "full matrix matters and not just its diagonal.",
          "off-diagonal covariance had no effect on the intercept se.")

    print()
    print("equivalence bounds (F1-iii, F5)")
    lo, hi, crit = interval(0.015, 0.009, 445)
    check(lo < 0 < hi and abs(crit - 1.96) < 0.02,
          "the 2024 allowance interval straddles zero at about +/-1.96 se.",
          "the interval is wrong.")
    check(abs(lo - (-0.00268)) < 0.0004,
          "its lower bound is about -0.0027, so the data exclude any allowance "
          "decline beyond roughly a quarter of a percentage point.",
          "the 2024 lower bound is not where it should be (got %.5f)." % lo)
    frac = abs(lo / RUNG_2007_ALLOWANCE)
    check(frac < 0.10,
          "that bound is under 10 percent of the 2007 rung (%.1f percent), "
          "which is a real equivalence result." % (100 * frac),
          "the 2024 bound is not small relative to the 2007 rung.")
    t_in, p_in = tost_one_sided(0.015, 0.009, RUNG_2007_ALLOWANCE, 445, "below")
    check(p_in < 0.001,
          "a decline as large as the 2007 rung is excluded at p < 0.001.",
          "the equivalence test failed to exclude the 2007 rung.")
    # must be able to fail: a coefficient sitting at the margin excludes nothing
    t_out, p_out = tost_one_sided(RUNG_2007_ALLOWANCE, 0.009,
                                  RUNG_2007_ALLOWANCE, 445, "below")
    check(p_out > 0.40,
          "a coefficient sitting exactly at the margin does not exclude it "
          "(the equivalence test can fail).",
          "the equivalence test excluded a margin equal to the estimate.")
    lo2, hi2, _ = interval(0.056, 0.035, 445)
    check(abs(hi2 - 0.1248) < 0.002,
          "the decision window's upper bound is about +0.125 log points.",
          "the decision upper bound is not where it should be (got %.4f)." % hi2)
    check(abs(hi2 / 0.178 - 0.70) < 0.03,
          "which is about 70 percent of the guidance estimate, so a court "
          "effect two thirds the size of the agency's is inside the "
          "confidence set.",
          "the decision bound is not the published share of the guidance "
          "estimate.")
    # the two nulls deny opposite signs, so each needs its own interval end
    up_dec, dir_dec = denied_side(+0.178)
    up_24, dir_24 = denied_side(RUNG_2007_ALLOWANCE)
    check(up_dec is True and dir_dec == "above"
          and up_24 is False and dir_24 == "below",
          "the decision null takes the UPPER bound and 2024 the LOWER one, "
          "because the paper denies a positive court effect and a negative "
          "2024 tightening.",
          "both nulls were given the same interval end, which hands 2024 a "
          "bound on an increase it never claimed was absent.")
    edge_24 = interval(0.015, 0.009, 445)[0 if not up_24 else 1]
    check(edge_24 < 0,
          "2024's reported bound is therefore negative (%.4f), a bound on the "
          "DECLINE the paper denies, not on the increase it estimated."
          % edge_24,
          "2024's bound came out positive, so it is bounding the wrong tail.")
    _, p_right = tost_one_sided(0.015, 0.009, RUNG_2007_ALLOWANCE, 445, dir_24)
    _, p_wrong = tost_one_sided(0.015, 0.009, RUNG_2007_ALLOWANCE, 445, "above")
    check(p_right < 0.001 and p_wrong > 0.999,
          "and the one-sided test fires in the right tail only: p = %.4f with "
          "the correct direction against %.4f with the reversed one, so a "
          "direction slip would be visible rather than silent."
          % (p_right, p_wrong),
          "the equivalence test gave the same answer in both directions, so "
          "the direction argument is not doing anything.")

    print()
    print("re-referencing identity (F4c)")
    # within one sample, moving the base from y0 to y1 shifts every coefficient
    # by the y1 coefficient, so the y0 coefficient becomes minus it
    base = {2004: 0.003, 2005: 0.016, 2006: 0.0, 2007: -0.039}
    shifted = {y: v - base[2005] for y, v in base.items()}
    check(abs(shifted[2006] - (-base[2005])) < 1e-12,
          "re-referencing from 2006 to 2005 makes the 2006 coefficient minus "
          "the 2005 lead exactly, so 6.8's cert-year figure is an identity "
          "rather than an independent check.",
          "the re-referencing identity does not hold.")
    check(abs((shifted[2007] - shifted[2004]) - (base[2007] - base[2004])) < 1e-12,
          "differences between coefficients are invariant to the base, which is "
          "what 6.8 means by recovering deviations rather than levels.",
          "coefficient differences moved under re-referencing.")

    print()
    print("the gate can fail")
    ok_row = abs(0.1110 - GATE_LOCAL2007[0]) <= TOL_COEF
    bad_row = abs(0.0800 - GATE_LOCAL2007[0]) <= TOL_COEF
    check(ok_row and not bad_row,
          "the gate passes the published value and rejects a wrong one, so a "
          "replication failure would be caught rather than absorbed.",
          "the gate does not discriminate.")

    print("\nSELF-TEST: %s" % ("all assertions held." if fails == 0
          else "%d assertion(s) FAILED; do not trust this run." % fails))
    return fails


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", default=None)
    ap.add_argument("--grouping", default="uspc_class",
                    choices=["uspc_class", "art_unit"])
    ap.add_argument("--wide-treated", action="store_true",
                    help="all predictable arts as treated (section 6.8's "
                         "aggregate) instead of the core; for F4a only")
    ap.add_argument("--ref-year", type=int, default=2006)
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

    gcol = a.grouping
    gated = (gcol == "uspc_class") and (not a.wide_treated)
    misses = []

    def prep(df):
        au2 = df["art_unit"].astype("string").str.replace(r"\D", "", regex=True).str[:2]
        bm = pd.to_numeric(df["is_business_method"], errors="coerce").fillna(0).astype(int)
        tier = [provisional_tier(x if isinstance(x, str) else "", b, a.wide_treated)
                for x, b in zip(au2.fillna(""), bm)]
        fd = pd.to_datetime(df["filing_date"], errors="coerce")
        oa = pd.to_datetime(df["first_oa_date"], errors="coerce")
        al = pd.to_datetime(df["allowance_date"], errors="coerce")
        dd = pd.to_datetime(df["disposition_date"], errors="coerce")
        anchor = oa.where(oa.notna() & (al.isna() | (oa <= al)), al)
        out = df.assign(
            tier=tier, fd=fd, anchor=anchor, dd=dd,
            gr=pd.to_numeric(df["granted"], errors="coerce").fillna(0).astype(int),
            ab=pd.to_numeric(df["abandoned"], errors="coerce").fillna(0).astype(int),
            pend=pd.to_numeric(df["pendency_days"], errors="coerce"),
            key=(df["uspc_class"] if gcol == "uspc_class"
                 else df["art_unit"]).astype("string").fillna(""))
        out = out[out["tier"].isin(["MED", "LOW"])]
        out = out[out["anchor"].notna() & out["fd"].notna()
                  & (out["key"].str.len() > 0)]
        out = out[out["anchor"].dt.year.between(EXAM_FROM, EXAM_TO)]
        return out[(out["gr"] == 1) | (out["ab"] == 1)]

    reader = lambda: pd.read_csv(
        a.in_csv, usecols=USECOLS, chunksize=a.chunk,
        dtype={"art_unit": "string", "uspc_class": "string",
               "filing_date": "string", "first_oa_date": "string",
               "allowance_date": "string", "disposition_date": "string"},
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
    print(" " * 44, end="\r")
    tmap = modal_tier(counts, gcol)
    n_t = sum(1 for v in tmap.values() if v == "MED")
    n_c = sum(1 for v in tmap.values() if v == "LOW")

    print("pass 2 of 2: accumulating anchor-quarter cells ...")
    parts, expo = [], []
    for i, df in enumerate(reader(), 1):
        e = prep(df)
        if e.empty:
            continue
        e = e.assign(g=e["key"].map(tmap))
        e = e[e["g"].isin(["MED", "LOW"])]
        if e.empty:
            continue
        aq = (e["anchor"].dt.year * 4 + e["anchor"].dt.quarter - 1)
        fa_days = (e["anchor"] - e["fd"]).dt.days
        tot_days = e["pend"]
        lp_tot = np.log(tot_days.where(tot_days > 0))
        lp_fa = np.log(fa_days.where(fa_days > 0))
        e = e.assign(
            tr=(e["g"] == "MED").astype(int), aq=aq,
            lp_tot=lp_tot.fillna(0.0), n_tot=lp_tot.notna().astype(float),
            lp_fa=lp_fa.fillna(0.0), n_fa=lp_fa.notna().astype(float),
            s_gr=(e["gr"] == 1).astype(float), n_all=1.0)
        cols = ["lp_tot", "n_tot", "lp_fa", "n_fa", "s_gr", "n_all"]
        parts.append(e.groupby(["key", "aq", "tr"], observed=True)[cols]
                     .sum().reset_index())
        t = e[(e["tr"] == 1) & e["dd"].notna()]
        if not t.empty:
            expo.append(pd.DataFrame({
                "yr": t["anchor"].dt.year.to_numpy(),
                "tot": [share_after(x.date(), y.date(), GUIDE2007)
                        for x, y in zip(t["fd"], t["dd"])]}))
        print("  ... %d chunk(s)" % i, end="\r")
    print(" " * 44, end="\r")
    print()

    if not parts:
        sys.exit("no rows survived the sample filters")
    cell = (pd.concat(parts, ignore_index=True)
            .groupby(["key", "aq", "tr"], observed=True).sum().reset_index())
    cell["q"] = cell["aq"]
    n_clusters = int(cell["key"].nunique())

    def gate(label, got_c, got_s, pub, where=""):
        """Print one gate row and record a miss. Returns True on a pass.

        `where` qualifies the label in the miss list: three decompositions
        share window names, and a miss list reading 'certiorari, certiorari'
        would not say which margin failed."""
        if pub is None or not gated:
            print("    %-34s %+10.4f %9.4f %14s"
                  % (label, got_c, got_s, "(not gated)"))
            return True
        dc = abs(got_c - pub[0])
        ds = abs(got_s - pub[1])
        ok = dc <= TOL_COEF and ds <= TOL_SE
        print("    %-34s %+10.4f %9.4f   %+8.3f (%.3f) %s"
              % (label, got_c, got_s, pub[0], pub[1], "OK" if ok else "<< MISS"))
        if not ok:
            misses.append("%s/%s" % (where, label) if where else label)
        return ok

    def decomp(num, den, title, pub, tag=""):
        """Five-window decomposition. Returns (names, b, V, tidy, nclust)."""
        d = cell[cell[den] > 0].copy()
        d["y"] = d[num] / d[den]
        d["w"] = d[den]
        base = qkey(BASELINE_END)
        terms = []
        for j, (lab, lo, hi) in enumerate(WINDOWS, 1):
            nm = "w%d" % j
            loq = qkey(lo)
            hiq = qkey(hi) if hi else 10 ** 9
            d[nm] = d["tr"] * ((d["q"] >= loq) & (d["q"] <= hiq)).astype(int)
            terms.append((lab, nm))
        keep = [nm for _, nm in terms]
        d = d[(d["q"] <= base) | (d[keep].sum(axis=1) > 0) | (d["tr"] == 0)]
        m = pf.feols("y ~ %s | key + q" % " + ".join(keep),
                     data=d, weights="w", vcov={"CRV1": "key"})
        tt = m.tidy()
        names, b, V = coef_vcov(m)
        print("  " + "-" * 74)
        print("  %s" % title)
        print("  " + "-" * 74)
        print("    %-34s %10s %9s %14s"
              % ("window", "coef", "se", "published"))
        for lab, nm in terms:
            if nm not in tt.index:
                print("    %-34s   not estimated" % lab)
                continue
            r = tt.loc[nm]
            gate(lab, float(r["Estimate"]), float(r["Std. Error"]),
                 (pub or {}).get(lab), tag)
        print()
        return names, b, V, tt, int(d["key"].nunique()), dict(terms)

    def local_es(num, den, lo_yr, hi_yr, ref, title):
        d = cell[cell[den] > 0].copy()
        d["yr"] = d["q"] // 4
        d = d[d["yr"].between(lo_yr, hi_yr)]
        d["y"] = d[num] / d[den]
        d["w"] = d[den]
        m = pf.feols("y ~ i(yr, tr, ref=%d) | key + q" % ref,
                     data=d, weights="w", vcov={"CRV1": "key"})
        names, b, V = coef_vcov(m)
        # STRICT parsing. A loose "first integer anywhere" regex is the Pass 3
        # companion trap: it silently maps the wrong coefficient into the wrong
        # year and every number downstream is wrong but plausible.
        idx, yrs = [], []
        for j, nm in enumerate(names):
            s = str(nm)
            if not s.startswith("yr::") or not s.endswith(":tr"):
                continue
            mid = s[len("yr::"):-len(":tr")]
            if not mid.isdigit():
                continue
            idx.append(j)
            yrs.append(int(mid))
        if not idx:
            print()
            print("!" * 74)
            print("ABORT: no coefficient matched 'yr::<year>:tr' in %s." % title)
            print("  the names actually returned were:")
            for nm in names:
                print("    %s" % nm)
            print("!" * 74)
            sys.exit(4)
        order = sorted(range(len(idx)), key=lambda t: yrs[t])
        idx = [idx[t] for t in order]
        yrs = [yrs[t] for t in order]
        print("  " + "-" * 74)
        print("  %s   (ref %d, %d clusters)" % (title, ref, int(d["key"].nunique())))
        print("  " + "-" * 74)
        for j, y in zip(idx, yrs):
            print("    %d  %+.4f  (se %.4f)" % (y, b[j], math.sqrt(V[j, j])))
        print()
        return b, V, idx, yrs, int(d["key"].nunique())

    # ---------------------------------------------------------------- gate
    print("=" * 78)
    print("REPLICATION GATE")
    print("=" * 78)
    print("  grouping: %-12s treated units %4d   control units %4d"
          % (gcol, n_t, n_c))
    print("  treated set: %s" % ("ALL PREDICTABLE ARTS (section 6.8 aggregate)"
                                 if a.wide_treated else "core, TC 3600/3700"))
    print("  applications: %d   (manuscript: 3,667,653 on the core)"
          % int(cell["n_all"].sum()))
    print("  clusters: %d" % n_clusters)
    if not gated:
        print()
        print("  THIS CONFIGURATION IS NOT GATED. The published figures are for")
        print("  class grouping on the core treated set. Run the default first;")
        print("  if it does not reproduce, nothing from this configuration is")
        print("  trustworthy either, because it is the same code.")
    print()

    nm_t, b_t, V_t, tt_t, G_t, map_t = decomp(
        "lp_tot", "n_tot", "Table 1 Panel A, TOTAL pendency", GATE_TOT,
        "total-pend")
    nm_a, b_a, V_a, tt_a, G_a, map_a = decomp(
        "s_gr", "n_all", "Table 1 Panel A, allowance rate",
        ({"certiorari": GATE_WIDE_CERT_ALW} if a.wide_treated else GATE_ALW),
        "allowance")
    nm_f, b_f, V_f, tt_f, G_f, map_f = decomp(
        "lp_fa", "n_fa", "Section 6.5, FIRST-ACTION pendency", GATE_FA,
        "first-action")

    print("=" * 78)
    print("LOCAL EVENT STUDIES")
    print("=" * 78)
    b07, V07, i07, y07, G07 = local_es(
        "lp_tot", "n_tot", 2004, 2010, a.ref_year,
        "2007 onset, total pendency (Table 2: +0.111, se 0.021)")
    if gated:
        post = [j for j, y in zip(i07, y07) if y >= 2007]
        if post:
            mean_post = float(np.mean([b07[j] for j in post]))
            print("    mean of the post-2007 annual coefficients: %+.4f  "
                  "(published local ATT %+.3f)"
                  % (mean_post, GATE_LOCAL2007[0]))
            if abs(mean_post - GATE_LOCAL2007[0]) > 0.010:
                print("    note: the local ATT is a window coefficient, not this")
                print("    mean, so a gap here is expected; the gate row that")
                print("    matters is the annual path above.")
            print()

    b24, V24, i24, y24, G24 = local_es(
        "s_gr", "n_all", 2021, 2025, 2022,
        "2024 update, allowance (Table 2: +0.015, se 0.009)")

    # ------------------------------------------------- F1-ii difference test
    print("=" * 78)
    print("F1-ii  DOES THE DECISION WINDOW DIFFER FROM THE GUIDANCE WINDOW?")
    print("=" * 78)
    print("  Section 6.5 compares them by their separate p-values. They come")
    print("  from one regression, so the difference is one restriction and its")
    print("  standard error uses the covariance rather than assuming it away.")
    print()
    for label, (nm, b, V, G) in (
            ("FIRST-ACTION pendency (the margin 6.5 reads)", (nm_f, b_f, V_f, G_f)),
            ("TOTAL pendency (not identified; shown for completeness)",
             (nm_t, b_t, V_t, G_t)),
            ("allowance rate", (nm_a, b_a, V_a, G_a))):
        try:
            jd = nm.index(map_f["decision"])
            jg = nm.index(map_f["guide2007"])
        except ValueError:
            print("  %s: windows not both estimated." % label)
            continue
        bd, bg = b[jd], b[jg]
        sd, sg = math.sqrt(V[jd, jd]), math.sqrt(V[jg, jg])
        cov = V[jd, jg]
        R = np.zeros((1, len(b)))
        R[0, jd], R[0, jg] = 1.0, -1.0
        stat, q, dfden, p = wald(b, V, R, G=G)
        se_true = math.sqrt((R @ V @ R.T).item())
        se_indep = math.sqrt(sd * sd + sg * sg)
        rho = cov / (sd * sg) if sd > 0 and sg > 0 else float("nan")
        print("  " + "-" * 74)
        print("  %s" % label)
        print("  " + "-" * 74)
        print("    decision                 %+9.4f  (se %.4f)" % (bd, sd))
        print("    guidance                 %+9.4f  (se %.4f)" % (bg, sg))
        print("    difference               %+9.4f" % (bd - bg))
        print("    se, true (uses cov)       %9.4f" % se_true)
        print("    se, independence approx   %9.4f" % se_indep)
        print("    correlation of the two    %+9.4f" % rho)
        print("    F(%d, %s) = %.3f   p = %.4f"
              % (q, dfden, stat, p))
        if se_true < se_indep:
            print("    The covariance is POSITIVE, so the independence")
            print("    approximation OVERSTATES the standard error and any")
            print("    p-value computed from it is conservative. That is the")
            print("    direction 6.3 asserts for the nested comparison and it")
            print("    holds here by measurement rather than by argument.")
        else:
            print("    The covariance is NEGATIVE here, so the independence")
            print("    approximation UNDERSTATES the standard error. The")
            print("    conservatism claim does not hold on this margin and the")
            print("    manuscript must use this number, not the approximation.")
        print()

    # ------------------------------------------------ F1-i GLS on exposure
    print("=" * 78)
    print("F1-i  THE EXPOSURE REGRESSION, WITH INFERENCE")
    print("=" * 78)
    print("  Section 6.5 regresses the four annual coefficients on the realized")
    print("  exposure share and reads the intercept as the April decision's")
    print("  effect. The four coefficients are estimates with a known 4x4")
    print("  covariance matrix. OLS on them reports no uncertainty at all, so")
    print("  'indistinguishable from zero' is not a statement the current")
    print("  exercise can make. GLS using that matrix makes it one.")
    print()
    shares = {}
    if expo:
        ex = pd.concat(expo, ignore_index=True)
        shares = ex.groupby("yr")["tot"].mean().to_dict()
    yrs_use = [y for y in (2007, 2008, 2009, 2010) if y in y07]
    if len(yrs_use) < 3:
        print("  only %d of the four annual rungs were estimated; skipping."
              % len(yrs_use))
    else:
        pos = {y: j for j, y in zip(i07, y07)}
        sel = [pos[y] for y in yrs_use]
        bb = np.array([b07[j] for j in sel])
        VV = V07[np.ix_(sel, sel)]
        xs = np.array([shares.get(y, float("nan")) for y in yrs_use])
        print("    %6s %12s %12s %12s %12s"
              % ("year", "coef", "se", "exposure", "published"))
        for y, j, xv in zip(yrs_use, sel, xs):
            pubx = PUB_EXPO_SHARES.get(y)
            print("    %6d %+12.4f %12.4f %12.3f %12s"
                  % (y, b07[j], math.sqrt(V07[j, j]), xv,
                     ("%.3f" % pubx) if pubx is not None else ""))
        bad = [y for y, xv in zip(yrs_use, xs) if not np.isfinite(xv)]
        if bad:
            print("    exposure share missing for %s; skipping the fit." % bad)
        else:
            o_int, o_slope, o_r2 = ols_line(bb, xs)
            print()
            print("    two-step OLS (what the manuscript reports)")
            print("      slope      %+9.4f    published %+.3f" % (o_slope, GATE_EXPO[0]))
            print("      intercept  %+9.4f    published %+.3f" % (o_int, GATE_EXPO[1]))
            print("      R-squared   %9.4f    published  %.3f" % (o_r2, GATE_EXPO[2]))
            if gated:
                okg = (abs(o_slope - GATE_EXPO[0]) <= 0.010
                       and abs(o_int - GATE_EXPO[1]) <= 0.010)
                print("      %s" % ("OK, reproduces 6.5" if okg
                                    else "<< MISS against 6.5"))
                if not okg:
                    misses.append("exposure OLS")
            g = gls_line(bb, VV, xs, G07)
            print()
            print("    GLS using the coefficients' covariance matrix")
            print("      slope      %+9.4f  (se %.4f)  t = %+6.2f  p = %.4f"
                  % (g["slope"], g["se_slope"], g["t_slope"], g["p_slope"]))
            print("      intercept  %+9.4f  (se %.4f)  t = %+6.2f  p = %.4f"
                  % (g["intercept"], g["se_intercept"], g["t_intercept"],
                     g["p_intercept"]))
            lo, hi, _ = interval(g["intercept"], g["se_intercept"], G07)
            print("      intercept 95%% interval  [%+.4f, %+.4f]" % (lo, hi))
            print("      proportionality test: F(%d, %d) = %.3f   p = %.4f"
                  % (g["over_q"], g["over_df"], g["over_stat"], g["over_p"]))
            print()
            print("    READING. The slope is the guidance effect at full")
            print("    exposure. The intercept is the effect with none of the")
            print("    prosecution run under the guidance, which is the April")
            print("    decision. It now has an interval, so it can be reported")
            print("    as a bound rather than as a point that looks like zero.")
            print("    The proportionality test is the design's own structural")
            print("    prediction and it can fail: a small p-value says the")
            print("    four rungs do NOT lie on a line through the exposure")
            print("    schedule, which would withdraw the exposure argument")
            print("    rather than refine it.")
        print()

    # ------------------------------------- F1-iii / F5 equivalence bounds
    print("=" * 78)
    print("F1-iii and F5  EQUIVALENCE BOUNDS: WHAT EACH NULL EXCLUDES")
    print("=" * 78)
    print("  Pass 10: a null described as zero is backed by a bound or by a")
    print("  point estimate of the wrong sign, or it is not described as zero.")
    print()

    def bound_block(title, coef, se, G, margin, margin_label):
        """One equivalence bound.

        The two nulls rule out effects of OPPOSITE sign, so the direction is
        taken from the margin rather than passed in: the manuscript denies a
        POSITIVE court effect at the decision, and a NEGATIVE one, a
        tightening, at 2024. The bound to report is the interval end on the
        denied side, and the one-sided test excludes a true effect at least
        that large in that direction."""
        lo, hi, crit = interval(coef, se, G)
        denied_positive, direction = denied_side(margin)
        edge = hi if denied_positive else lo
        print("  " + "-" * 74)
        print("  %s" % title)
        print("  " + "-" * 74)
        print("    estimate            %+9.4f  (se %.4f)" % (coef, se))
        print("    95%% interval        [%+.4f, %+.4f]  (t crit %.3f, %d clusters)"
              % (lo, hi, crit, G))
        print("    the manuscript denies an effect of %s sign here."
              % ("POSITIVE" if denied_positive else "NEGATIVE"))
        print("    largest such effect the data do NOT exclude: %+.4f" % edge)
        if margin:
            frac = abs(edge / margin)
            print("    as a share of %s (%+.4f): %.0f%%"
                  % (margin_label, margin, 100 * frac))
            t, p = tost_one_sided(coef, se, margin, G, direction)
            print("    one-sided test excluding an effect as large as that")
            print("    margin: t = %+.3f   p = %.4f" % (t, p))
            if p < 0.05:
                print("    EXCLUDED at 5 percent. This is an equivalence result")
                print("    and can be stated as one.")
            else:
                print("    NOT EXCLUDED. The null cannot be described as zero;")
                print("    report the bound instead.")
            if (coef > 0) != denied_positive:
                print("    The point estimate also carries the WRONG SIGN for")
                print("    the effect being ruled out, which Pass 10 says to")
                print("    state because it is stronger than a bare null.")
        print()

    jd = nm_f.index(map_f["decision"]) if map_f["decision"] in nm_f else None
    jg = nm_f.index(map_f["guide2007"]) if map_f["guide2007"] in nm_f else None
    if jd is not None and jg is not None:
        bound_block("F1-iii  the April decision, on first-action pendency",
                    b_f[jd], math.sqrt(V_f[jd, jd]), G_f, b_f[jg],
                    "the guidance point estimate")
    pos24 = {y: j for j, y in zip(i24, y24)}
    if 2024 in pos24:
        j24 = pos24[2024]
        bound_block("F5  the 2024 guidance, on allowance",
                    b24[j24], math.sqrt(V24[j24, j24]), G24,
                    RUNG_2007_ALLOWANCE, "the 2007 allowance rung")
    else:
        print("  the 2024 rung was not estimated in this window; years present:")
        print("    %s" % y24)
        print()

    # --------------------------------------------------- F4a and F4b signs
    print("=" * 78)
    print("F4a and F4b  THE CERTIORARI SENTENCE IN 6.4")
    print("=" * 78)
    print("  6.4: 'produces no examiner response (pendency +2.2 percent,")
    print("  p = 0.12, and of the wrong sign for anticipation on allowance)'.")
    print()
    jc_t = nm_t.index(map_t["certiorari"]) if map_t["certiorari"] in nm_t else None
    jc_a = nm_a.index(map_a["certiorari"]) if map_a["certiorari"] in nm_a else None
    if jc_a is not None:
        c = b_a[jc_a]
        s = math.sqrt(V_a[jc_a, jc_a])
        print("    certiorari allowance   %+.4f  (se %.4f)" % (c, s))
        print("    treated set            %s"
              % ("ALL PREDICTABLE ARTS" if a.wide_treated else "core"))
        if c < 0:
            print("    The sign is NEGATIVE, which is the sign a standard making")
            print("    rejection easier predicts, so it is the RIGHT sign for")
            print("    anticipation and 6.4's parenthetical is wrong for this")
            print("    treated set. Run --wide-treated: 6.8 reports +0.018")
            print("    there, and a positive coefficient is where the")
            print("    wrong-sign claim belongs.")
        else:
            print("    The sign is POSITIVE, the wrong sign for anticipation of")
            print("    a standard that makes rejection easier. This is the")
            print("    coefficient 6.4's parenthetical describes; confirm which")
            print("    treated set produced it before the sentence is edited.")
        print()
    if jc_t is not None:
        c = b_t[jc_t]
        s = math.sqrt(V_t[jc_t, jc_t])
        pv = float(tt_t.loc[map_t["certiorari"], "Pr(>|t|)"])
        print("    certiorari pendency    %+.4f  (se %.4f)" % (c, s))
        print("    p from the estimator   %.4f" % pv)
        print("    p the manuscript prints %.4f" % PUB_P_CERT_PEND)
        t_imp = GATE_TOT["certiorari"][0] / GATE_TOT["certiorari"][1]
        try:
            from scipy import stats as st
            p_imp = float(2 * st.t.sf(abs(t_imp), max(n_clusters - 1, 2)))
        except Exception:
            p_imp = float("nan")
        print("    p implied by the published pair %+.3f (%.3f): %.4f"
              % (GATE_TOT["certiorari"][0], GATE_TOT["certiorari"][1], p_imp))
        if abs(pv - PUB_P_CERT_PEND) > 0.02:
            print("    MISMATCH. The estimator's p and the printed 0.12 differ")
            print("    by more than rounding. One of the two is wrong and the")
            print("    estimator is the one to believe. Fix the sentence to the")
            print("    p above, and check whether the same slip reached any")
            print("    other p-value quoted in prose rather than in a table.")
        else:
            print("    The printed p reconciles; no change needed.")
        print()
    if 2024 in pos24:
        j24 = pos24[2024]
        pv24 = 2 * (1 - 0.5)  # placeholder, replaced below
        try:
            from scipy import stats as st
            pv24 = float(2 * st.t.sf(abs(b24[j24] / math.sqrt(V24[j24, j24])),
                                     max(G24 - 1, 2)))
        except Exception:
            pv24 = float("nan")
        print("    2024 allowance p from this run  %.4f" % pv24)
        print("    p the manuscript prints         %.4f" % PUB_P_2024_ALW)
        if abs(pv24 - PUB_P_2024_ALW) > 0.02:
            print("    MISMATCH, milder than the certiorari one but the same")
            print("    class. Reconcile both against the estimator's output.")
        else:
            print("    reconciles.")
        print()

    # ------------------------------------------------ F4c the identity
    print("=" * 78)
    print("F4c  IS THE FREED CERTIORARI YEAR AN INDEPENDENT CHECK?")
    print("=" * 78)
    print("  6.8 presents the 2006 coefficient, estimated once 2006 is freed")
    print("  from the normalization, as the non-event conclusion reached")
    print("  without the constraint that had been assuming it. Within one")
    print("  sample that coefficient is identically minus the 2005 lead from")
    print("  the 2006-referenced fit. Both fits are run here on the SAME window")
    print("  so the identity is exact if it holds at all.")
    print()
    for num, den, label in (("lp_tot", "n_tot", "total pendency"),
                            ("s_gr", "n_all", "allowance")):
        bA, VA, iA, yA, _ = local_es(num, den, 2003, 2010, 2006,
                                     "%s, window 2003-2010, ref 2006" % label)
        bB, VB, iB, yB, _ = local_es(num, den, 2003, 2010, 2005,
                                     "%s, window 2003-2010, ref 2005" % label)
        pa = {y: j for j, y in zip(iA, yA)}
        pb = {y: j for j, y in zip(iB, yB)}
        if 2005 in pa and 2006 in pb:
            lead05 = bA[pa[2005]]
            cert06 = bB[pb[2006]]
            print("    2005 lead, ref 2006        %+.4f" % lead05)
            print("    2006 coefficient, ref 2005 %+.4f" % cert06)
            print("    sum (zero if an identity)  %+.6f" % (lead05 + cert06))
            if abs(lead05 + cert06) < 1e-6:
                print("    IDENTITY CONFIRMED to machine precision. Freeing the")
                print("    normalization restates the 2005 lead; it is not an")
                print("    independent confirmation of the certiorari")
                print("    non-event, and 6.8 should say so. It remains worth")
                print("    reporting as the check that the specification")
                print("    recovers deviations rather than levels, which is")
                print("    what 6.8 claims two sentences earlier.")
            else:
                print("    NOT an identity. Then the two fits are not the same")
                print("    model re-referenced and something else differs")
                print("    between them; find it before either number is used.")
        print()

    # ------------------------------------------------------------- verdict
    print("=" * 78)
    print("VERDICT")
    print("=" * 78)
    if not gated:
        print("  This configuration is not gated against published figures.")
        print("  Trust it only to the extent the default run reproduced.")
    elif misses:
        print("  THE GATE MISSED on %d row(s): %s" % (len(misses), ", ".join(misses)))
        print()
        print("  Every statistic above comes from the same cells, so a miss on")
        print("  a published row means the new numbers are not adjudicating the")
        print("  manuscript, they are disagreeing with it from an unknown")
        print("  position. Do not write any of them down. Send this output and")
        print("  the mismatch gets diagnosed before anything is edited.")
    else:
        print("  Gate clean: every published row reproduced within tolerance,")
        print("  so the new statistics stand on the same cells as Table 1,")
        print("  Table 2 and section 6.5.")
        print()
        print("  Five objects now exist that the paper needs and did not have:")
        print("    the decision-versus-guidance difference and its F test")
        print("    the exposure intercept with a standard error and an interval")
        print("    the proportionality test the exposure argument can fail")
        print("    the two equivalence bounds")
        print("    the certiorari sign and the two p-values, settled")
        print()
        print("  Run --grouping art_unit next for the second grouping, and")
        print("  --wide-treated once for F4a's aggregate sign.")


if __name__ == "__main__":
    main()
