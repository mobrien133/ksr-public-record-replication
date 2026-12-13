"""ksr_18_simulation.py

Illustration for Section 6 of the JLEA manuscript. No data are read.

Model: the probability of a grant for an application filed at date f in group g and
disposed of after a lag L is  a(g) + mu(f + L).  The function mu is the same for both
groups, so the differential effect is zero by construction. The groups differ only in
level a(g) and in the distribution of the lag L.

  mu(s)   falls by DROP along a logistic curve centred on CENTRE with scale SCALE (years)
  L       lognormal, median MED[g] years, log standard deviation SIGMA
  a(g)    LEVEL[g]

The script computes the grant rate of each quarterly filing cohort, the gap between the
groups, and the two-period contrast a difference-in-differences design would report on
the trimmed window (cohorts filed 2002Q2 to 2010Q2, reference 2003Q4) and on the full
window (from 2001Q1). The lag medians approximate the shares in
_records/horizon_exposure.csv; the parameters are chosen to resemble the record and are not
estimated from it.

Output: KSR/_records/simulation.txt and simulation.csv
Run from the repository folder:  python KSR\\ksr_18_simulation.py
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DROP, CENTRE, SCALE = 0.19, 2007.0, 0.5
MED = {1: 2.8, 0: 3.5}          # 1 = more exposed (shorter lag), 0 = less exposed
SIGMA = 0.40
LEVEL = {1: 0.79, 0: 0.71}
NQ = 4001


def mu(s):
    return -DROP / (1.0 + np.exp(-(s - CENTRE) / SCALE))


def norm_ppf(p):
    # Acklam's rational approximation, accurate to about 1e-9; avoids a scipy dependency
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


def cohort_rate(f, g):
    p = (np.arange(NQ) + 0.5) / NQ
    lags = MED[g] * np.exp(SIGMA * norm_ppf(p))
    return LEVEL[g] + mu(f + lags).mean()


def main():
    assert abs(norm_ppf(np.array([0.975]))[0] - 1.959964) < 1e-5
    assert abs(mu(1900.0)) < 1e-12 and abs(mu(2100.0) + DROP) < 1e-12
    # with equal lags the gap must be constant
    keep = dict(MED)
    MED[0] = MED[1]
    g0 = [cohort_rate(f, 1) - cohort_rate(f, 0) for f in (2001.0, 2004.0, 2008.0)]
    assert max(g0) - min(g0) < 1e-12
    MED.update(keep)
    print("SELF-TEST PASS", flush=True)

    qs = [2001.125 + 0.25 * i for i in range(38)]           # 2001Q1 to 2010Q2, quarter midpoints
    lab = ["%dQ%d" % (int(q), int(round((q - int(q) - 0.125) * 4)) + 1) for q in qs]
    r1 = np.array([cohort_rate(q, 1) for q in qs])
    r0 = np.array([cohort_rate(q, 0) for q in qs])
    gap = r1 - r0
    i = {l: k for k, l in enumerate(lab)}
    ref, q0, trim = i["2003Q4"], i["2007Q4"], i["2002Q2"]
    post = gap[q0:].mean()
    did_trim = post - gap[trim:ref + 1].mean()
    did_full = post - gap[:ref + 1].mean()
    out = []
    w = out.append
    w("ksr_18_simulation.py: a common decline and unequal lags, differential effect zero")
    w("parameters: decline %.2f, logistic centre %.1f, scale %.1f years; lag medians %.1f (more exposed) and %.1f (less exposed) years, log sd %.2f; levels %.2f and %.2f"
      % (DROP, CENTRE, SCALE, MED[1], MED[0], SIGMA, LEVEL[1], LEVEL[0]))
    w("true gap in levels: %.2f points; true differential effect: 0" % (100 * (LEVEL[1] - LEVEL[0])))
    w("grant rate, more exposed: first cohort %.1f, last cohort %.1f" % (100 * r1[0], 100 * r1[-1]))
    w("grant rate, less exposed: first cohort %.1f, last cohort %.1f" % (100 * r0[0], 100 * r0[-1]))
    w("gap: first cohort %.2f, largest %.2f (%s), last cohort %.2f"
      % (100 * gap[0], 100 * gap.max(), lab[int(gap.argmax())], 100 * gap[-1]))
    w("pre-period on the trimmed window (2002Q2 to 2003Q4): gap ranges %.2f to %.2f"
      % (100 * gap[trim:ref + 1].min(), 100 * gap[trim:ref + 1].max()))
    w("two-period contrast, trimmed window (2007Q4 on, against 2002Q2 to 2003Q4): %+.2f points" % (100 * did_trim))
    w("two-period contrast, full window (2007Q4 on, against 2001Q1 to 2003Q4): %+.2f points" % (100 * did_full))
    print("\n".join(out))
    rec = os.path.join(HERE, "_records")
    os.makedirs(rec, exist_ok=True)
    with open(os.path.join(rec, "simulation.txt"), "w", encoding="ascii", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")
    with open(os.path.join(rec, "simulation.csv"), "w", encoding="ascii", newline="\n") as fh:
        fh.write("quarter,date,more_exposed,less_exposed,gap\n")
        for l, q, a, b, c in zip(lab, qs, r1, r0, gap):
            fh.write("%s,%.3f,%.6f,%.6f,%.6f\n" % (l, q, a, b, c))
    print("wrote KSR/_records/simulation.txt and simulation.csv")


if __name__ == "__main__":
    main()
