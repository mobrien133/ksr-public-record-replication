#!/usr/bin/env python3
"""
ksr_21_center_inference.py
K21. Inference at the level at which exposure varies: the four Technology
Centers. For the published two-period grant-rate estimate on the art-unit
grouping, on both lead windows, reports (a) the cluster-robust t statistic
with Technology Centers as clusters, (b) a wild cluster restricted bootstrap
over the four centers with Webb six-point weights, every one of the 6^4 =
1,296 weight vectors enumerated, and (c) the exact randomization distribution
over the C(4,2) = 6 ways to call two of the four centers exposed.

WHY THIS RUN EXISTS
  Section 5.3 says that exposure varies only across four centers, so class
  and art-unit clustering measure variation within centers and not the
  uncertainty of a contrast of two centers against two, and that no
  adjustment recovers what four centers do not supply. An economics referee
  will ask for the number. Hankins, Stone and Hoover (2024, Empir Econ
  66:2625-2657) answer few clusters with a wild cluster bootstrap; this run
  does the same and adds the permutation distribution, whose smallest
  attainable two-sided p-value with four centers is fixed by arithmetic.

WHAT IT DOES
  1. Reads the art-unit cell file written by
       ksr_cohort_outcomes.py --grouping art_unit --dump-cells
     The art unit nests in its Technology Center (first two digits), so the
     center of every cell is known. The class grouping does not nest and is
     not used here.
  2. GATE. Reproduces the published two-period estimate with pyfixest
     (art units: -0.0650 (0.0199) trimmed, -0.0565 (0.0193) full) and the same
     estimate by weighted Frisch-Waugh-Lovell on the two-way demeaned data.
     Stops unless both agree with the record to four decimals.
  3. (a) CRV1 with the four centers as clusters, t on G - 1 = 3 df.
     (b) WCR bootstrap: residuals restricted to beta = 0, multiplied by one
     Webb weight per center, all 1,296 vectors enumerated; p is the share of
     bootstrap |t*| at least |t|, t* computed with the same center-level CRV1.
     (c) Randomization: recompute beta for each of the six two-center
     assignments; p is the share with |beta| at least the observed |beta|.

LOCKED DESIGN DECISIONS
  1. The sample, window, weights and estimating equation are exactly those of
     the published two-period estimate (ksr_cohort_outcomes.py, queue lag 16,
     event 2007Q4, k <= -16 against k >= 0, trimmed from k = -22, full from
     k = -32, ceiling k = 10).
  2. Art-unit grouping only, for the reason in step 1.
  3. Small-sample factors are common to t and every t*, so they do not move
     the bootstrap p-value; they are applied to (a) as pyfixest applies them.
  4. With two exposed centers of four the wild bootstrap is known to behave
     poorly (MacKinnon and Webb 2017); the run reports it and the manuscript
     must say so if it is cited.
  5. Output to _records\\center_inference.txt and _records\\center_inference.csv.

USAGE (single line each):
  python ksr_21_center_inference.py --selftest
  python ksr_21_center_inference.py --cells-artunit "_records\\cells_art_unit.csv.gz"
ASCII only.
"""

import argparse
import datetime as dt
import itertools
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
E0 = 2007 * 4 + 3
REF = -16
KMAX = 10
WINDOWS = (("trimmed", -22), ("full", -32))
GATES = {"trimmed": (-0.0650, 0.0199, 4948, 659005),
         "full": (-0.0565, 0.0193, 6151, 831215)}
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5),
                 np.sqrt(0.5), 1.0, np.sqrt(1.5)])
EXPOSED_TC = {"36", "37"}


def frame(cells, kmin):
    d = cells.copy()
    d["k"] = d["qi"] - E0
    d = d[(d["k"] >= kmin) & (d["k"] <= KMAX) & (d["n_disp"] > 0)]
    d = d[(d["k"] >= 0) | (d["k"] <= REF)].copy()
    d["y"] = d["s_grant"] / d["n_disp"]
    d["w"] = d["n_disp"].astype(float)
    d["key"] = d["key"].astype(str)
    d["tc"] = d["key"].str[:2]
    d["post"] = (d["k"] >= 0).astype(int)
    return d.reset_index(drop=True)


def demean2(v, a_idx, b_idx, w, tol=1e-13, maxit=10000):
    """Weighted two-way within transformation by alternating projections."""
    x = v.astype(float).copy()
    wa = np.bincount(a_idx, weights=w)
    wb = np.bincount(b_idx, weights=w)
    for _ in range(maxit):
        x0 = x
        x = x - (np.bincount(a_idx, weights=w * x) / wa)[a_idx]
        x = x - (np.bincount(b_idx, weights=w * x) / wb)[b_idx]
        if np.max(np.abs(x - x0)) < tol:
            break
    return x


class FWL:
    def __init__(self, d):
        self.w = d["w"].to_numpy()
        self.a = pd.factorize(d["key"])[0]
        self.b = pd.factorize(d["qi"])[0]
        self.g = pd.factorize(d["tc"])[0]
        self.G = int(self.g.max() + 1)
        self.yt = demean2(d["y"].to_numpy(), self.a, self.b, self.w)
        self.d = d

    def beta_t(self, x_raw, yt=None):
        yt = self.yt if yt is None else yt
        xt = demean2(x_raw, self.a, self.b, self.w)
        sxx = np.sum(self.w * xt * xt)
        beta = np.sum(self.w * xt * yt) / sxx
        u = yt - beta * xt
        sc = np.bincount(self.g, weights=self.w * xt * u, minlength=self.G)
        G = self.G
        v = (G / (G - 1)) * np.sum(sc ** 2) / sxx ** 2
        return beta, np.sqrt(v), xt


def run(path, out_txt, out_csv):
    import pyfixest as pf
    from scipy import stats
    cells = pd.read_csv(path, dtype={"key": str})
    if "grouping" in cells.columns and set(cells["grouping"]) != {"art_unit"}:
        sys.exit("expected art-unit cells, found %s" % set(cells["grouping"]))
    lines, recs, ok = [], [], True

    def say(s=""):
        print(s)
        lines.append(s)

    say("# ksr_21_center_inference.py   run %s   pyfixest %s"
        % (dt.datetime.now().isoformat(timespec="seconds"), pf.__version__))
    for wname, kmin in WINDOWS:
        d = frame(cells, kmin)
        say()
        say("=" * 74)
        say("art units, %s window" % wname)
        say("=" * 74)
        if not ((d["k"] <= REF).any() and (d["k"] >= 0).any()):
            say("NOT ESTIMABLE: the cell file has no cohorts on one side of the event; "
                "is it the full panel?")
            ok = False
            continue
        tcs = sorted(d["tc"].unique())
        say("Technology Centers in the sample: %s" % ", ".join(tcs))
        m = pf.feols("y ~ tr:post | key + qi", data=d, weights="w",
                     vcov={"CRV1": "key"})
        t = m.tidy()
        est, se = float(t["Estimate"].iloc[0]), float(t["Std. Error"].iloc[0])
        g = GATES[wname]
        p1 = (round(est, 4) == g[0] and round(se, 4) == g[1]
              and len(d) == g[2] and int(d["w"].sum()) == g[3])
        f = FWL(d)
        x = (d["tr"] * d["post"]).to_numpy(float)
        b0, _, xt = f.beta_t(x)
        p2 = abs(b0 - est) < 5e-7
        say("GATE pyfixest %+.4f (%.4f) on %d cells, %d applications; record %+.4f (%.4f): %s"
            % (est, se, len(d), int(d["w"].sum()), g[0], g[1], "PASS" if p1 else "FAIL"))
        say("GATE Frisch-Waugh-Lovell %+.7f against pyfixest %+.7f: %s"
            % (b0, est, "PASS" if p2 else "FAIL"))
        trs = d.groupby("tc")["tr"].agg(["min", "max"])
        p3 = bool((trs["min"] == trs["max"]).all()) and \
            set(trs.index[trs["max"] == 1]) == EXPOSED_TC
        say("GATE exposure is constant within center and the exposed centers are 3600 and 3700: %s"
            % ("PASS" if p3 else "FAIL"))
        if not (p1 and p2 and p3):
            ok = False
            say("GATE FAILED: nothing further reported for this window.")
            continue

        # (a) CRV1 on centers, pyfixest's small-sample factors
        mc = pf.feols("y ~ tr:post | key + qi", data=d, weights="w",
                      vcov={"CRV1": "tc"})
        tc_ = mc.tidy()
        se_c = float(tc_["Std. Error"].iloc[0])
        t_c = est / se_c
        p_t3 = 2 * stats.t.sf(abs(t_c), 3)
        say()
        say("(a) clustered on the 4 centers: se %.4f, t %.2f, p %.3f on 3 df"
            % (se_c, t_c, p_t3))

        # (b) WCR bootstrap, all Webb vectors
        _, s_obs, _ = f.beta_t(x)
        t_obs = b0 / s_obs
        u_r = f.yt  # restricted residual under beta = 0 after the fixed effects
        tstars = []
        for v in itertools.product(range(6), repeat=f.G):
            vv = WEBB[np.array(v)][f.g]
            ys = demean2(u_r * vv, f.a, f.b, f.w)
            bs, ss, _ = f.beta_t(x, yt=ys)
            tstars.append(bs / ss)
        tstars = np.array(tstars)
        p_wcr = float(np.mean(np.abs(tstars) >= abs(t_obs) - 1e-12))
        say("(b) wild cluster restricted bootstrap, Webb weights, %d of %d vectors"
            " enumerated: p %.3f (t %.2f)" % (len(tstars), 6 ** f.G, p_wcr, t_obs))
        say("    distinct |t*| values: %d" % len(np.unique(np.round(np.abs(tstars), 8))))

        # (c) randomization over two-of-four assignments
        perms = []
        for pair in itertools.combinations(tcs, 2):
            trp = d["tc"].isin(pair).astype(int).to_numpy()
            bp, _, _ = f.beta_t(trp * d["post"].to_numpy(float))
            perms.append((pair, bp))
        bobs = b0
        p_ri = float(np.mean([abs(bp) >= abs(bobs) - 1e-12 for _, bp in perms]))
        say("(c) randomization over the 6 assignments of two exposed centers:")
        for pair, bp in perms:
            say("    exposed %s: %+.4f%s" % ("+".join(pair), bp,
                                             "   (actual)" if set(pair) == EXPOSED_TC else ""))
        say("    two-sided p %.3f; the smallest attainable is %.3f"
            % (p_ri, 2.0 / len(perms)))
        recs += [dict(window=wname, quantity="estimate", value=est),
                 dict(window=wname, quantity="se_artunit", value=se),
                 dict(window=wname, quantity="se_center", value=se_c),
                 dict(window=wname, quantity="p_center_t3", value=p_t3),
                 dict(window=wname, quantity="p_wcr_webb", value=p_wcr),
                 dict(window=wname, quantity="p_randomization", value=p_ri)]
    say()
    say("ALL GATES PASSED" if ok else "SOME GATES FAILED")
    os.makedirs(os.path.dirname(out_txt), exist_ok=True)
    with open(out_txt, "w", encoding="ascii", errors="replace") as fh:
        fh.write("\n".join(lines) + "\n" + ("EXIT 0" if ok else "EXIT 1") + "\n")
    pd.DataFrame(recs).to_csv(out_csv, index=False)
    return 0 if ok else 1


def selftest():
    fails = 0

    def check(c, msg):
        nonlocal fails
        print(("  PASS  " if c else "  FAIL  ") + msg)
        fails += (not c)

    rng = np.random.default_rng(3)
    rows = []
    for tc in ("16", "17", "36", "37"):
        for au in range(8):
            key = tc + str(10 + au)
            tr = int(tc in EXPOSED_TC)
            for qi in list(range(E0 - 22, E0 + REF + 1)) + list(range(E0, E0 + KMAX + 1)):
                y = 0.6 + 0.02 * au + 0.001 * qi + (-0.05 * tr * (qi >= E0)) \
                    + rng.normal(0, 0.01)
                n = int(rng.integers(50, 300))
                rows.append(dict(key=key, qi=qi, tr=tr, n_disp=n, s_grant=y * n))
    d = frame(pd.DataFrame(rows), -22)
    f = FWL(d)
    x = (d["tr"] * d["post"]).to_numpy(float)
    b, s, _ = f.beta_t(x)
    check(abs(b + 0.05) < 0.005, "FWL recovers a known effect of -0.05 (%.4f)" % b)
    try:
        import pyfixest as pf
        m = pf.feols("y ~ tr:post | key + qi", data=d, weights="w", vcov={"CRV1": "key"})
        check(abs(float(m.tidy()["Estimate"].iloc[0]) - b) < 1e-8,
              "FWL equals pyfixest to 1e-8")
    except Exception as e:
        print("  SKIP  pyfixest comparison (%s)" % e)
    check(len(list(itertools.product(range(6), repeat=f.G))) == 1296,
          "four centers give 1,296 Webb vectors")
    pairs = list(itertools.combinations(sorted(d["tc"].unique()), 2))
    check(len(pairs) == 6, "four centers give six two-center assignments")
    # complementary assignments give estimates of opposite sign and equal size
    bp = {p: f.beta_t(d["tc"].isin(p).astype(int).to_numpy() * d["post"].to_numpy(float))[0]
          for p in pairs}
    check(abs(bp[("16", "17")] + bp[("36", "37")]) < 1e-10,
          "an assignment and its complement give equal and opposite estimates,"
          " so the two-sided permutation p cannot fall below 2/6")
    print("SELF-TEST %s" % ("PASSED" if not fails else "FAILED: %d" % fails))
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells-artunit", default=None)
    ap.add_argument("--out-txt", default=os.path.join(HERE, "_records", "center_inference.txt"))
    ap.add_argument("--out-csv", default=os.path.join(HERE, "_records", "center_inference.csv"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    if not a.cells_artunit or not os.path.exists(a.cells_artunit):
        sys.exit("--cells-artunit is required and must exist")
    sys.exit(run(a.cells_artunit, a.out_txt, a.out_csv))


if __name__ == "__main__":
    main()
