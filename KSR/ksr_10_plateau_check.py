"""ksr_10_plateau_check.py  (K6 companion; reads only exported files, no panel needed)

Question: could a constant differential drift, running from the reference half-year bin,
produce the filing-cohort estimate? If it could, the coefficients would keep moving at the
same rate through the late bins. This script compares the drift that would be needed with
the slope the late bins show.

Inputs:  KSR/_datescan/ksr_es_cohorth_<class|artunit>_<outcome>_{betahat,sigma}.csv
Output:  KSR/_records/plateau_check.txt
Target:  mean of half-year bins 9 to 13 (the target of ksr_06_honestdid_bisect.R).
Drift needed per bin = target / 11 (11 is the mean distance of bins 9 to 13 from bin 0).
Late slope = GLS line through bins 5 to 13, weighted by the coefficient covariance.
The window 5 to 13 was chosen after seeing the path; read the result as description.
Run:  python KSR\\ksr_10_plateau_check.py
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "_datescan")
OUT = os.path.join(HERE, "_records", "plateau_check.txt")
lines = []
for g in ["class", "artunit"]:
    for o in ["allowance_rate", "mean_log_pendency", "mean_oa_rounds", "rce_rate"]:
        stub = os.path.join(SRC, "ksr_es_cohorth_%s_%s" % (g, o))
        b = pd.read_csv(stub + "_betahat.csv")
        S = np.loadtxt(stub + "_sigma.csv", delimiter=",")
        ey = b.event_year.values
        c = b.coef.values
        assert S.shape == (len(c), len(c))
        assert np.allclose(np.sqrt(np.diag(S)), b.se.values, rtol=1e-6)
        theta = c[np.isin(ey, range(9, 14))].mean()
        need = theta / 11.0
        idx = np.where((ey >= 5) & (ey <= 13))[0]
        X = np.c_[np.ones(len(idx)), ey[idx] - 9.0]
        W = np.linalg.inv(S[np.ix_(idx, idx)])
        V = np.linalg.inv(X.T @ W @ X)
        be = V @ X.T @ W @ c[idx]
        se = float(np.sqrt(V[1, 1]))
        lines.append("%-8s %-18s target %+.4f  drift needed per bin %+.4f  late slope %+.4f (%.4f)"
                     "  t against needed %+.2f  t against zero %+.2f"
                     % (g, o, theta, need, be[1], se, (be[1] - need) / se, be[1] / se))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="\n") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
print("wrote " + OUT)
