"""ksr_22_timing_grid.py

Section 4 of the Empirical Economics manuscript: when the timing component vanishes, when
comparing cohorts at equal exposure removes it, and what the standard remedies do to it.
No data are read; every quantity is an expected cohort grant rate computed by quadrature.

Model (as in ksr_18_simulation.py): an application in group g filed at date f and disposed
of after a lag L is granted with probability

    a(g) + mu(f + L) + tau * g * 1{f + L >= C}

where mu is common to both groups, tau is a differential effect on decisions made after the
decision date C, and g = 1 is the more exposed group (shorter lags).

Lags. Group 1: lognormal, median 2.8 years, log sd 0.40. Group 0 by one of two forms:
  scale:     lognormal, median 2.8 + D, log sd 0.40 (the form used in Fig. 1)
  location:  the group-1 lag plus D years
with D in {0, 0.25, 0.5, 0.7, 1.0}.

Shapes of mu, each a fall of 0.19:
  step       at C, the date of the decision (30 April 2007)
  logistic   centred on 2007.0, scale 0.25, 0.5 (Fig. 1) or 1.0 years
  linear     from 2005.0 to 2009.0

Every statistic is linear in the size of the fall and in tau, so neither is varied: the
timing results scale with the fall, and the pass-through of tau is reported once per lag
configuration.

Statistics, all in points:
  did_trim, did_full  two-period contrast of ksr_18 (post 2007Q4 on; pre 2002Q2 or 2001Q1 to 2003Q4)
  trend_trim, trend_full  mean deviation of the post cohorts from a line fitted to the gap
                      over the pre cohorts and extrapolated (the analogue of ksr_20)
  eq_02_08            change in the gap between cohorts compared at equal shares disposed
                      of after C, from share 0.2 to share 0.8
  eq_range            largest minus smallest gap over shares 0.1 to 0.9
  lead_rate           filing-date lead of group 0 in reaching half of the fall in mu
  lead_exp            filing-date lead of group 0 in reaching a share of 0.5 disposed after C

Self-tests: with D = 0 every timing statistic is zero; with a step at C, eq_02_08 and
eq_range are zero for every lag configuration; with a location shift, eq_02_08 and eq_range
are zero for every shape and lead_rate equals lead_exp equals D.

Output: KSR/_records/timing_grid.txt and timing_grid.csv
Run from the repository folder:  python KSR\\ksr_22_timing_grid.py
"""
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DROP = 0.19
C = 2007.0 + 119.0 / 365.0            # 30 April 2007
MED1, SIGMA = 2.8, 0.40
LEVEL = {1: 0.79, 0: 0.71}
DS = [0.0, 0.25, 0.5, 0.7, 1.0]
NQ = 4001
P = (np.arange(NQ) + 0.5) / NQ


def norm_ppf(p):
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    p = np.asarray(p, dtype=float)
    x = np.empty_like(p)
    lo, hi = p < 0.02425, p > 1 - 0.02425
    mid = ~(lo | hi)
    q = np.sqrt(-2 * np.log(p[lo]))
    x[lo] = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = np.sqrt(-2 * np.log(1 - p[hi]))
    x[hi] = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p[mid] - 0.5
    r = q * q
    x[mid] = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    return x


Z = norm_ppf(P)
L1 = MED1 * np.exp(SIGMA * Z)


def lags(g, form, D):
    if g == 1:
        return L1
    if form == "scale":
        return (MED1 + D) * np.exp(SIGMA * Z)
    return L1 + D


def make_mu(shape):
    if shape == "step":
        return STEP
    if shape.startswith("logistic"):
        sc = float(shape.split("_")[1])
        return lambda s: -DROP / (1.0 + np.exp(-(s - 2007.0) / sc))
    if shape == "linear":
        return lambda s: -DROP * np.clip((s - 2005.0) / 4.0, 0.0, 1.0)
    raise ValueError(shape)


def STEP(s):
    return -DROP * (s >= C)


SHAPES = ["step", "logistic_0.25", "logistic_0.5", "logistic_1.0", "linear"]


def share_after(f, g, form, D):
    # exact share of cohort f in group g disposed of on or after C
    x = C - f
    if form == "location" and g == 0:
        x = x - D
    if x <= 0:
        return 1.0
    med = MED1 if (g == 1 or form == "location") else MED1 + D
    return 0.5 * (1 - math.erf(math.log(x / med) / (SIGMA * math.sqrt(2))))


def rate(f, g, form, D, mu, tau=0.0):
    sh = share_after(f, g, form, D)
    base = -DROP * sh if mu is STEP else mu(f + lags(g, form, D)).mean()
    return LEVEL[g] + base + tau * g * sh


def root(fun, lo, hi, n=200):
    flo = fun(lo)
    for _ in range(n):
        m = 0.5 * (lo + hi)
        fm = fun(m)
        if (fm > 0) == (flo > 0):
            lo, flo = m, fm
        else:
            hi = m
    return 0.5 * (lo + hi)


def f_at_share(g, form, D, s):
    return root(lambda f: share_after(f, g, form, D) - s, 1990.0, C)


QS = [2001.125 + 0.25 * i for i in range(38)]          # 2001Q1 to 2010Q2
LAB = ["%dQ%d" % (int(q), int(round((q - int(q) - 0.125) * 4)) + 1) for q in QS]
IX = {l: k for k, l in enumerate(LAB)}
REF, POST, TRIM = IX["2003Q4"], IX["2007Q4"], IX["2002Q2"]


def stats(form, D, shape, tau=0.0):
    mu = make_mu(shape)
    gap = np.array([rate(q, 1, form, D, mu, tau) - rate(q, 0, form, D, mu, tau) for q in QS])
    post = gap[POST:].mean()
    out = {"did_trim": post - gap[TRIM:REF + 1].mean(), "did_full": post - gap[:REF + 1].mean()}
    x = np.array(QS)
    for nm, a in (("trend_trim", TRIM), ("trend_full", 0)):
        b1, b0 = np.polyfit(x[a:REF + 1], gap[a:REF + 1], 1)
        out[nm] = (gap[POST:] - (b0 + b1 * x[POST:])).mean()
    eq = {}
    for s in np.round(np.arange(0.1, 0.91, 0.1), 1):
        f1, f0 = f_at_share(1, form, D, s), f_at_share(0, form, D, s)
        eq[s] = rate(f1, 1, form, D, mu, tau) - rate(f0, 0, form, D, mu, tau)
    out["eq_02_08"] = eq[0.8] - eq[0.2]
    out["eq_range"] = max(eq.values()) - min(eq.values())
    out["eq_05"] = eq[0.5]
    if tau == 0.0:
        half = lambda g: root(lambda f: (rate(f, g, form, D, mu) - LEVEL[g]) + DROP / 2, 1990.0, 2012.0)
        out["lead_rate"] = half(1) - half(0)
        out["lead_exp"] = f_at_share(1, form, D, 0.5) - f_at_share(0, form, D, 0.5)
    res = {k: (100 * v if not k.startswith("lead") else v) for k, v in out.items()}
    # floating-point noise of order 1e-15 carries an arbitrary sign; write it as zero
    return {k: (0.0 if abs(v) < 1e-9 else v) for k, v in res.items()}


def main():
    # self-tests
    for form in ("scale", "location"):
        s0 = stats(form, 0.0, "logistic_0.5")
        assert all(abs(v) < 1e-9 for k, v in s0.items() if k not in ("eq_05",)), s0
        for D in (0.5, 1.0):
            st = stats(form, D, "step")
            assert abs(st["eq_02_08"]) < 1e-6 and abs(st["eq_range"]) < 1e-6, st
    for shape in SHAPES:
        st = stats("location", 0.7, shape)
        assert abs(st["eq_02_08"]) < 1e-6 and abs(st["eq_range"]) < 1e-6, (shape, st)
        if shape != "step":
            assert abs(st["lead_rate"] - 0.7) < 2e-3 and abs(st["lead_exp"] - 0.7) < 2e-3, st
    base = stats("scale", 0.7, "logistic_0.5")
    assert abs(base["did_trim"] + 3.14) < 0.005 and abs(base["did_full"] + 2.61) < 0.005, base
    print("SELF-TEST PASS", flush=True)

    keys = ["did_trim", "did_full", "trend_trim", "trend_full", "eq_02_08", "eq_range", "eq_05", "lead_rate", "lead_exp"]
    rows = []
    for form in ("scale", "location"):
        for D in DS:
            for shape in SHAPES:
                st = stats(form, D, shape)
                rows.append((form, D, shape, st))
    # pass-through of a differential effect: linear in tau, so one unit (tau = -1 point) suffices
    pt = []
    for form in ("scale", "location"):
        for D in DS:
            z = stats(form, D, "logistic_0.5", 0.0)
            t = stats(form, D, "logistic_0.5", -0.01)
            pt.append((form, D, {k: (t[k] - z[k]) / -1.0 for k in ("did_trim", "did_full", "trend_trim", "trend_full", "eq_02_08")}))

    out = []
    w = out.append
    w("ksr_22_timing_grid.py: the timing component across lag forms, lag gaps and shapes of the common fall")
    w("fall %.2f; decision date C = %.4f; group-1 lag lognormal median %.1f, log sd %.2f; levels %.2f and %.2f"
      % (DROP, C, MED1, SIGMA, LEVEL[1], LEVEL[0]))
    w("statistics in points (leads in years); differential effect zero unless stated")
    w("")
    w("%-9s %5s %-14s " % ("form", "D", "shape") + " ".join("%10s" % k for k in keys))
    for form, D, shape, st in rows:
        w("%-9s %5.2f %-14s " % (form, D, shape) + " ".join("%+10.3f" % st[k] for k in keys))
    w("")
    w("pass-through of a differential effect on decisions after C (change per point of effect), logistic_0.5")
    w("%-9s %5s " % ("form", "D") + " ".join("%10s" % k for k in ("did_trim", "did_full", "trend_trim", "trend_full", "eq_02_08")))
    for form, D, d in pt:
        w("%-9s %5.2f " % (form, D) + " ".join("%+10.3f" % d[k] for k in ("did_trim", "did_full", "trend_trim", "trend_full", "eq_02_08")))
    print("\n".join(out))
    rec = os.path.join(HERE, "_records")
    os.makedirs(rec, exist_ok=True)
    with open(os.path.join(rec, "timing_grid.txt"), "w", encoding="ascii", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")
    with open(os.path.join(rec, "timing_grid.csv"), "w", encoding="ascii", newline="\n") as fh:
        fh.write("form,D,shape," + ",".join(keys) + "\n")
        for form, D, shape, st in rows:
            fh.write("%s,%.2f,%s," % (form, D, shape) + ",".join("%.6f" % st[k] for k in keys) + "\n")
        for form, D, d in pt:
            fh.write("%s,%.2f,passthrough_tau," % (form, D) + ",".join(("%.6f" % d[k]) if k in d else "" for k in keys) + "\n")
    print("wrote KSR/_records/timing_grid.txt and timing_grid.csv")


if __name__ == "__main__":
    main()
