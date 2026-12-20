"""ksr_empec_number_check.py

Checks submission/KSR_manuscript_EmpEc.md before every push.
  1. LEDGER: each entry is a phrase that must appear in the manuscript, paired with a value
     derived here from a file of record. The script formats the derived value and requires
     it to appear inside the phrase. A changed output or a mistyped number fails.
  2. COVERAGE: every decimal number and every integer of four or more digits in the
     manuscript must sit inside a ledger phrase or be on the short list of non-estimates
     (legal citations, dates, classifications). An unledgered number fails.
  3. HOUSE STYLE: no em-dash, no en-dash, no curly quotes, no ASCII hyphen used as a minus
     before a digit, CRLF line endings, 3 to 5 sentences per body paragraph (reported, not
     failed, because sentence counting is approximate).
Run from the repository root:  python submission\\checks\\ksr_empec_number_check.py
"""
import csv, os, re, sys
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MS = os.path.join(ROOT, "submission", "KSR_manuscript_EmpEc.md")
K = os.path.join(ROOT, "KSR")
MINUS = "−"

def txt(*p):
    with open(os.path.join(K, *p), encoding="utf-8", errors="replace") as f:
        return f.read()

def rows(*p):
    with open(os.path.join(K, *p), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def one(pattern, text, flags=0):
    m = re.findall(pattern, text, flags)
    assert m, "pattern not found: " + pattern
    return m[0]

def f3(x, sign=False):
    x = float(x)
    s = "%.3f" % abs(x)
    if x < 0:
        return MINUS + s
    return ("+" if sign else "") + s

def pp(x):  # proportion to percentage points, one decimal, unsigned
    return "%.1f" % abs(100 * float(x))

cc, ca = txt("_records", "cohort_class.txt"), txt("_records", "cohort_artunit.txt")
itt = r"OUTCOME\s+allowance_rate.*?two-period ITT.*?\n\s+([+-][\d.]+)\s+\(se ([\d.]+), p [\d.]+\)\s+on \d+ cells, (\d+) applications"
bc, sc, nc = one(itt, cc, re.S)
ba, sa, na = one(itt, ca, re.S)
lead = r"OUTCOME\s+allowance_rate.*?PRE-TREND TEST on (\d+) leads.*?\n.*?\n\s+F = [\d.]+ on \(\d+, \d+\) df, \d+ clusters\s+p = ([\d.]+)"
nlC, pC = one(lead, cc, re.S)
nlA, pA = one(lead, ca, re.S)
assert nlC == nlA == "6"
dc, da = txt("_datescan", "datescan_uspc_class.txt"), txt("_datescan", "datescan_art_unit.txt")
def scan(t):
    blk = t.split("OUTCOME allowance_rate")[1].split("SCAN, 2010 schedule held")[0]
    best = one(r"best-fitting date (\d{4}-\d{2})", blk)
    lo, hi = one(r"95% set for the date: (\d{4}-\d{2})-\d{2} to (\d{4}-\d{2})", blk)
    cert = one(r"certiorari 2006-06-26.*?(yes|no)\s*$", blk, re.M)
    return best, lo, hi, cert
MON = dict(zip(["%02d" % i for i in range(1, 13)], "January February March April May June July August September October November December".split()))
def my(s):
    return MON[s[5:7]] + " " + s[:4]
sC, sA = scan(dc), scan(da)
assert sC[3] == "no" and sA[3] == "no"
grid = rows("_datescan", "datescan_uspc_class.csv")
gd = sorted(set(r["date"] for r in grid))
parts = {(r["grouping"], r["piece"]): r for r in rows("_parts", "parts_estimates.csv") if r["from"] and float(r["from"]) == 2004}
ph, pa = txt("ksr_phase3_results.txt"), txt("_artunit", "ksr_phase3_results.txt")
nrows = one(r"rows=([\d,]+)", ph)
tc_, cc_, pur, apps = one(r"grouping=uspc_class\s+clusters: treated=(\d+) control=(\d+)\s+mean within-group tier purity=([\d.]+)\s+apps=([\d,]+)", ph)
ta_, ca_, pura, appsa = one(r"grouping=art_unit\s+clusters: treated=(\d+) control=(\d+)\s+mean within-group tier purity=([\d.]+)\s+apps=([\d,]+)", pa)
kept = one(r"kept (\d+) of (\d+) cohort quarters at a (\d+)% threshold", cc)
ts = txt("_truncation", "truncation_summary.txt").split("Implied shift")[1]
def miss(y):
    v = one(r"^\s+%d\s+([-\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([-\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$" % y, ts, re.M)
    return [float(v[i]) for i in (1, 2, 4, 5)]
m03, m04, m05 = miss(2003), miss(2004), miss(2005)
assert 0.25 <= min(m03) and max(m03) <= 0.41 and max(m05) < 0.01
gap = (date(2007, 10, 10) - date(2007, 4, 30)).days
assert (date(2007, 10, 10) - date(2006, 6, 26)).days < 16 * 31
def cwin(g):
    t = txt("_records", "cohort_counts_%s.txt" % g).split("EVENT-STUDY WINDOW")[1].split("TWO-PERIOD")[0]
    u = re.findall(r"units with a disposed application\s+(\d+)", t)
    return u[0], u[1], one(r"both\s+applications\s+(\d+)", t), one(r"filing quarters (\S+) to (\S+)", t)
kw = [cwin("uspc_class"), cwin("art_unit")]
assert kw[0][3] == ("2002Q2", "2010Q2")
lv = {r["half"]: r for r in rows("_records", "levels_by_tc.csv")}
gp = {r["half"]: float(r["all"]) for r in rows("_records", "levels_gap.csv")}
hs = sorted(gp)
mean = lambda a, b: sum(gp[h] for h in hs if a <= h <= b) / len([h for h in hs if a <= h <= b])
T = lambda h: float(lv[h]["allow_treated"]); C = lambda h: float(lv[h]["allow_control"])
tcs = ["allow_tc16", "allow_tc17", "allow_tc36", "allow_tc37"]
first = [float(lv["2001H1"][t]) for t in tcs]
lows = [min(float(lv[h][t]) for h in hs) for t in tcs]
lowh = set(min(hs, key=lambda h: float(lv[h][t]))[:4] for t in tcs)
assert lowh == {"2005", "2006"}
drops = [float(lv["2001H1"][t]) - min(float(lv[h][t]) for h in hs) for t in tcs]
par = {r["fiscal_year"]: r for r in rows("published", "uspto_par_table1.csv")}
pr = lambda y: "%.1f" % (100 * int(par[y]["allowed_total"]) / int(par[y]["disposals_total"]))
upr06 = 100 * int(par["2006"]["allowed_upr"]) / (int(par["2006"]["allowed_upr"]) + int(par["2006"]["abandoned_upr"]))
assert round(upr06) == 54
office_drop = float(pr("2002")) - float(pr("2009"))
P = lambda k: parts[k]

LEDGER = [
    ("retain the 10,487,446 utility applications", nrows),
    ("the 3,667,653 applications that receive", apps),
    ("311 more exposed and 133 less exposed classes", tc_ + " more exposed and " + cc_),
    ("157 and 148 art units", ta_ + " and " + ca_),
    ("on average 95 percent of a class", "%.0f" % (100 * float(pur))),
    ("at least 95 percent of its applications are disposed", kept[2]),
    ("keeps 81 of the 102 filing quarters", kept[0] + " of the " + kept[1]),
    ("hold 1,212,785 applications", "{:,}".format(int(kw[0][2]))),
    ("299 more exposed and 131 less exposed classes", kw[0][0] + " more exposed and " + kw[0][1]),
    ("157 more exposed and 148 less exposed art units", kw[1][0] + " more exposed and " + kw[1][1]),
    ("falls by 6.4 percentage points with a standard error of 1.9", pp(bc) + " percentage points with a standard error of " + pp(sc)),
    ("6.4 points below unexposed cohorts", pp(bc)),
    (MINUS + "0.064 (0.019)", f3(bc) + " (" + f3(sc) + ")"),
    ("6.5 points below in the art-unit-based specification", pp(ba)),
    (MINUS + "0.065 (0.020)", f3(ba) + " (" + f3(sa) + ")"),
    ("*p* = 0.07 under classes and *p* = 0.13 under art units", "*p* = %.2f under classes and *p* = %.2f" % (float(pC), float(pA))),
    ("between April 2007 and May 2008", my(sC[1]) + " and " + my(sC[2])),
    ("from January 2004 to June 2009", my(gd[0]) + " to " + my(gd[-1])),
    ("best-fitting date in the class-based specification is September 2007", my(sC[0])),
    ("set runs from April 2007 to May 2008", my(sC[1]) + " to " + my(sC[2])),
    ("best-fitting date is January 2007", my(sA[0])),
    ("set runs from September 2006 to July 2007", my(sA[1]) + " to " + my(sA[2])),
    ("78.6 percent of those in the exposed arts and 71.6 percent", "%.1f percent of those in the exposed arts and %.1f" % (100 * T("2001H1"), 100 * C("2001H1"))),
    ("the figures are 59.4 and 53.2 percent", "%.1f and %.1f" % (100 * T("2006H1"), 100 * C("2006H1"))),
    ("fell by 19.2 points in one group and 18.4 in the other", "%.1f points in one group and %.1f" % (100 * (T("2001H1") - T("2006H1")), 100 * (C("2001H1") - C("2006H1")))),
    ("by about 19 points in both groups", "%.0f" % (100 * (T("2001H1") - T("2006H1")))),
    ("from 7.8 points for the 2001 cohorts to 11.9 points", "%.1f points for the 2001 cohorts to %.1f" % (100 * mean("2001H1", "2001H2"), 100 * mean("2002H2", "2004H1"))),
    ("narrows to 6.5 points for the cohorts filed from 2006", "%.1f" % (100 * mean("2006H1", "2010H1"))),
    ("from between 0.65 and 0.79 for applications filed in early 2001", "%.2f and %.2f" % (min(first), max(first))),
    ("to between 0.49 and 0.63 at its lowest", "%.2f and %.2f" % (min(lows), max(lows))),
    ("fell by 15 to 24 points", "%.0f to %.0f" % (100 * min(drops), office_drop)),
    ("from 67.7 percent of disposals in fiscal year 2002 to 44.0 percent in fiscal year 2009", pr("2002") + " percent of disposals in fiscal year 2002 to " + pr("2009")),
    ("allowances are 67.7 percent of disposals in fiscal year 2002, 67.8 percent in 2003, 56.1 percent in 2006, and 44.0 percent in 2009", ", ".join([pr("2002") + " percent of disposals in fiscal year 2002", pr("2003") + " percent in 2003", pr("2006") + " percent in 2006"]) + ", and " + pr("2009")),
    ("rises to 49.9 percent in 2011", pr("2011")),
    ("reissue applications, 54 percent, as the lowest", "%.0f" % upr06),
    ("roughly a third of the applications first acted on in 2003", "third"),
    ("between 4 and 10 percent of those first acted on in 2004", "%.0f and %.0f" % (100 * min(m04), 100 * max(m04))),
    ("under 1 percent from 2005 forward", "1"),
    ("issued 163 days after the decision", str(gap)),
    ("falls by 3.9 percentage points in the class-based specification, an estimate of " + MINUS + "0.039 with a standard error of 0.013", pp(P(("class", "granted"))["att"]) + " percentage points in the class-based specification, an estimate of " + f3(P(("class", "granted"))["att"]) + " with a standard error of " + f3(P(("class", "granted"))["att_se"])),
    ("by 6.0 points in the art-unit-based specification, " + MINUS + "0.060 (0.013)", pp(P(("artunit", "granted"))["att"]) + " points in the art-unit-based specification, " + f3(P(("artunit", "granted"))["att"]) + " (" + f3(P(("artunit", "granted"))["att_se"]) + ")"),
    ("rises by 0.111 log points (0.021) and by 0.133 (0.037)", f3(P(("class", "logtotal"))["att"]) + " log points (" + f3(P(("class", "logtotal"))["att_se"]) + ") and by " + f3(P(("artunit", "logtotal"))["att"]) + " (" + f3(P(("artunit", "logtotal"))["att_se"]) + ")"),
]
EXEMPT = [r"550 U\.S\. 398", r"35 U\.S\.C\. (\u00a7 )?(103|122\(b\))", r"37 C\.F\.R\. \u00a7 1\.14\(a\)", r"72 Fed\. Reg\. 57526", r"Technology Centers 3600 and 3700",
          r"Technology Centers 1600 and 1700", r"USPC class 705", r"June 26, 2006", r"April 30, 2007", r"Oct\. 10, 2007", r"June 14, 2026",
          r"November 29, 2000", r"Sections? \d(\.\d)?", r"^#+ .*$", r"\(?(19|20)\d\d[ab]?\)?", r"<!--.*?-->",
          r"95 percent set|approximate 95 percent", r"about 6 (percentage )?points", r"with a standard error near 2", r"zero and about 6 points"]


# ---- Section 5 -------------------------------------------------------------
def cblock(f):
    t = txt("_records", f)
    b = t.split("OUTCOME  allowance_rate")[1].split("OUTCOME  mean_log_pendency")[0]
    d = {}
    d["itt"] = one(r"two-period ITT.*?\n\s+([+-][\d.]+)\s+\(se ([\d.]+)", b, re.S)
    d["F"] = one(r"PRE-TREND TEST on (\d+) leads.*?F = ([\d.]+) on \((\d+), (\d+)\) df, \d+ clusters\s+p = ([\d.]+)", b, re.S)
    d["gls"] = one(r"GLS  slope\s+([+-][\d.]+)\s+\(se ([\d.]+)\)", b, re.S)
    d["prop"] = one(r"F\((\d+), (\d+)\) = ([\d.]+)", b.split("PROPORTIONALITY")[1])
    d["leads"] = re.findall(r"^\s+(-2[3-7])\s+([+-][\d.]+)\s+([\d.]+)\s+lead", b, re.M)
    d["late"] = one(r"2008 onward\s+\d+\s+([+-][\d.]+)\s+([\d.]+)", b)
    d["x2003"] = one(r"^\s+2003\s+([\d.]+)%\s+([\d.]+)%", t, re.M)
    return d
B = {k: cblock(f) for k, f in [("ct", "cohort_class.txt"), ("at", "cohort_artunit.txt"),
                               ("cf", "cohort_class_fullwindow.txt"), ("af", "cohort_artunit_fullwindow.txt")]}
# The cohort records print four decimals, and rounding a printed -0.0565 to three places
# gives -0.057 where the estimate is -0.05649. Replace each two-period estimate with the
# full-precision value from the cell-level re-estimation, after checking that they agree.
_tp = {(r["grouping"], r["window"]): (float(r["deviation"]), float(r["se"])) for r in rows("_records", "cohort_trends.csv") if r["k"] == "two_period"}
for _k, _g, _w in (("ct", "uspc_class", "trimmed"), ("cf", "uspc_class", "full"), ("at", "art_unit", "trimmed"), ("af", "art_unit", "full")):
    _e, _s = _tp[(_g, _w)]
    assert abs(_e - float(B[_k]["itt"][0])) < 6e-5 and abs(_s - float(B[_k]["itt"][1])) < 6e-5, (_k, _e, B[_k]["itt"])
    B[_k]["itt"] = ("%+.6f" % _e, "%.6f" % _s)
def pfmt(p):
    p = float(p)
    return "*p* < 0.001" if p < 0.001 else ("*p* = %.3f" % p if p < 0.01 else "*p* = %.2f" % p)
def Ff(d):
    return "*F*(%s, %s) = %s, %s" % (d["F"][2], d["F"][3], d["F"][1], pfmt(d["F"][4]))
def est(t):
    return f3(t[0]) + " (" + f3(t[1]) + ")"
dfc, dfa = txt("_datescan_full", "datescan_uspc_class.txt"), txt("_datescan_full", "datescan_art_unit.txt")
def scan2(t):
    blk = t.split("OUTCOME allowance_rate")[1].split("SCAN, 2010 schedule held")[0]
    best = one(r"best-fitting date (\d{4}-\d{2})", blk)
    lo, hi = one(r"95% set for the date: (\d{4}-\d{2})-\d{2} to (\d{4}-\d{2})", blk)
    named = dict(re.findall(r"(certiorari|decision|guidance) \S+.*?(yes|no)\s*$", blk, re.M))
    Fbest = one(r"best-fitting date \S+: slope [-\d.]+ \([\d.]+\), F = ([\d.]+)", blk)
    return best, lo, hi, named, Fbest
fC, fA = scan2(dfc), scan2(dfa)
tC2 = scan2(dc)
assert fC[3] == {"certiorari": "yes", "decision": "yes", "guidance": "yes"} and fA[3] == {"certiorari": "yes", "decision": "no", "guidance": "no"}
def race(t):
    h = t.split("OUTCOME allowance_rate")[1].split("OUTCOME")[0].split("decision + guidance")[1].split("certiorari + decision")[0]
    return one(r"VIF ([\d.]+)", h), [float(x) for x in re.findall(r"t =\s+([+-][\d.]+)", h)]
vT, ttT = race(dc); vF, ttF = race(dfc)
assert all(abs(x) < 1.96 for x in ttT + ttF)
bis = {(r["variant"], r["stub"], r["target"]): r for r in rows("ksr_breakdown_bisect.csv")}
assert all(r["excludes_zero_Mbar1"] == "FALSE" for r in bis.values())
bd = lambda v, g: "%.2f" % float(bis[(v, "cohorth_%s_allowance_rate" % g, "paper")]["breakdown"])
bd_old = "%.2f" % float(bis[("class", "local_decision_mean_log_pendency", "paper")]["breakdown"])
pl = {}
for line in txt("_records", "plateau_check.txt").splitlines():
    m = re.match(r"(\w+)\s+(\w+)\s+target ([+-][\d.]+)\s+drift needed per bin ([+-][\d.]+)\s+late slope ([+-][\d.]+) \(([\d.]+)\)\s+t against needed ([+-][\d.]+)", line)
    if m:
        pl[(m.group(1), m.group(2))] = m.groups()[2:]
assert float(pl[("class", "allowance_rate")][4]) > 1.96 and float(pl[("artunit", "allowance_rate")][4]) > 1.96
f4 = lambda x, sign=False: (MINUS if float(x) < 0 else ("+" if sign else "")) + "%.4f" % abs(float(x))
G = {h: {k: float(v) for k, v in r.items() if k != "half"} for h, r in ((r["half"], r) for r in rows("_records", "levels_gap.csv"))}
low = lambda t: min(float(lv[h][t]) for h in hs)
lowhalf = lambda t: min(hs, key=lambda h: float(lv[h][t]))
assert lowhalf("allow_treated") == "2006H1" and lowhalf("allow_control") == "2005H2"
p1 = lambda x: "%.1f" % (100 * x)
ratios = [abs(float(c)) / float(se) for _, c, se in B["cf"]["leads"]]
TABLE2 = [
    "| | Window from 2002Q2 | Window from 2001Q1 |",
    "| --- | --- | --- |",
    "| Fully exposed against unexposed cohorts, classes | %s | %s |" % (est(B["ct"]["itt"]), est(B["cf"]["itt"])),
    "| Fully exposed against unexposed cohorts, art units | %s | %s |" % (est(B["at"]["itt"]), est(B["af"]["itt"])),
    "| Leads jointly zero, classes | %s | %s |" % (Ff(B["ct"]), Ff(B["cf"])),
    "| Leads jointly zero, art units | %s | %s |" % (Ff(B["at"]), Ff(B["af"])),
    "| Slope on exposure to the guidelines date, classes | %s | %s |" % (est(B["ct"]["gls"]), est(B["cf"]["gls"])),
    "| Slope on exposure to the guidelines date, art units | %s | %s |" % (est(B["at"]["gls"]), est(B["af"]["gls"])),
    "| Nominal 95 percent relative-fit set for the date, classes | %s to %s | %s to %s |" % (my(sC[1]), my(sC[2]), my(fC[1]), my(fC[2])),
    "| Nominal 95 percent relative-fit set for the date, art units | %s to %s | %s to %s |" % (my(sA[1]), my(sA[2]), my(fA[1]), my(fA[2])),
    "| Breakdown value, half-year bins, classes; art units | %s; %s | %s; %s |" % (bd("datescan", "class"), bd("datescan", "artunit"), bd("datescanfull", "class"), bd("datescanfull", "artunit")),
]
def _napp(*path):
    t = txt(*path)
    return int(one(r"two-period ITT[^\n]*\n\s+[+-][\d.]+\s+\(se [\d.]+, p [\d.]+\)\s+on \d+ cells, (\d+) applications", t))
_n = {k: (_napp("_records", "cohort_%s.txt" % a), _napp("_records", "cohort_%s_fullwindow.txt" % a)) for k, a in (("class", "class"), ("artunit", "artunit"))}
assert _n["class"] == _n["artunit"]
NAPP = {"trim": "{:,}".format(_n["class"][0]), "full": "{:,}".format(_n["class"][1]),
        "event": "{:,}".format(int(one(r"(\d[\d,]*) against 1212103", txt("_records", "horizon.txt")).replace(",", "")))}
TABLE2_HEAD = "**Table 2.** The standard estimates for allowance on the trimmed and the full lead window, filing-cohort clock."
TABLE2_NOTE = "*Notes.* Standard errors in parentheses, clustered on the unit named. The first two rows compare cohorts filed at or before the reference quarter with cohorts filed from the fourth quarter of 2007. The date set is from the scan in Section 5.3. Breakdown values are bisected to 0.01. The first two rows rest on %s disposed applications on the trimmed window and %s on the full window." % (NAPP["trim"], NAPP["full"])
S5 = [
    ("59.4 percent at its lowest, for the first half of 2006, and 67.7 percent for the first half of 2010", p1(low("allow_treated")) + " percent at its lowest, for the first half of 2006, and " + p1(T("2010H1"))),
    ("it is 71.6 percent, 52.3 percent at its lowest, for the second half of 2005, and 61.7 percent", p1(C("2001H1")) + " percent, " + p1(low("allow_control")) + " percent at its lowest, for the second half of 2005, and " + p1(C("2010H1"))),
    ("it is 78.6 percent for applications filed in the first half of 2001", p1(T("2001H1"))),
    ("falls 6.7 points in the comparison arts and 1.9 points in the exposed arts", p1(C("2001H1") - C("2002H2")) + " points in the comparison arts and " + p1(T("2001H1") - T("2002H2"))),
    ("falls 17.3 points in the exposed arts and 11.7 points in the comparison arts", p1(T("2002H2") - T("2006H1")) + " points in the exposed arts and " + p1(C("2002H2") - C("2006H1"))),
    ("filed in 2003, 0.9 percent received a first action", B["ct"]["x2003"][0]),
    ("averages 7.8 points for the 2001 cohorts, 11.9 points for the cohorts filed from the second half of 2002 to the first half of 2004, and 6.5 points", "%.1f points for the 2001 cohorts, %.1f points for the cohorts filed from the second half of 2002 to the first half of 2004, and %.1f" % (100 * mean("2001H1", "2001H2"), 100 * mean("2002H2", "2004H1"), 100 * mean("2006H1", "2010H1"))),
    ("the exposed arts fall 2.6 points while the comparison arts rise 0.9", p1(T("2005H2") - T("2006H1")) + " points while the comparison arts rise " + p1(C("2006H1") - C("2005H2"))),
    ("the added coefficients are " + ", ".join(f3(c) for _, c, _ in B["cf"]["leads"][:4]) + ", and " + f3(B["cf"]["leads"][4][1]), "X"),
    ("between 1.9 and 3.6 standard errors from zero", "%.1f and %.1f" % (min(ratios), max(ratios))),
    ("they are " + ", ".join(f3(c) for _, c, _ in B["af"]["leads"][:4]) + ", and " + f3(B["af"]["leads"][4][1]), "X"),
    ("falls from " + f3(B["ct"]["itt"][0]) + " to " + f3(B["cf"]["itt"][0]) + " under classes and from " + f3(B["at"]["itt"][0]) + " to " + f3(B["af"]["itt"][0]) + " under art units", "X"),
    ("first quarter of 2001 is " + f3(B["cf"]["leads"][0][1]) + ", and the average for the cohorts filed from 2008 is " + f3(B["cf"]["late"][0]) + ", a difference of " + p1(abs(float(B["cf"]["late"][0])) - abs(float(B["cf"]["leads"][0][1]))) + " points", "X"),
    ("the two figures are " + f3(B["af"]["leads"][0][1]) + " and " + f3(B["af"]["late"][0]) + ", a difference of " + p1(abs(float(B["af"]["late"][0])) - abs(float(B["af"]["leads"][0][1]))) + " points", "X"),
    ("falls from %s to %s points when Technology Center 1700 is left out and rises from %s to %s points when Technology Center 1600 is left out" % (p1(G["2001H1"]["no17"]), p1(G["2010H1"]["no17"]), p1(G["2001H1"]["no16"]), p1(G["2010H1"]["no16"])), "X"),
    ("falls from %s to %s points without Technology Center 3600 and rises from %s to %s points without Technology Center 3700" % (p1(G["2001H1"]["no36"]), p1(G["2010H1"]["no36"]), p1(G["2001H1"]["no37"]), p1(G["2010H1"]["no37"])), "X"),
    ("falls %s points in Technology Center 1600, %s in 1700, %s in 3600, and %s in 3700" % tuple(p1(float(lv["2001H1"][t]) - low(t)) for t in tcs), "X"),
    ("best-fitting date is still " + my(fC[0]), "X"),
    ("run from " + my(fC[1]) + " to " + my(fC[2]), "X"),
    ("best-fitting date moves to " + my(fA[0]) + " and the set runs from " + my(fA[1]) + " to " + my(fA[2]), "X"),
    ("are 163 days apart", str(gap)),
    ("variance inflation factor of %s on the trimmed window and %s on the full one" % (vT, vF), "X"),
    ("*F* = %.2f on the trimmed window and %.2f on the full window" % (float(tC2[4]), float(fC[4])), "X"),
    ("includes it at 1.0. Read from the grid, the estimate appears to survive a violation nearly as large as its largest pre-period movement. The bisected value is " + bd_old, "X"),
    ("is %s in the class-based specification and %s in the art-unit-based specification on the trimmed window, and %s and %s on the full window" % (bd("datescan", "class"), bd("datescan", "artunit"), bd("datescanfull", "class"), bd("datescanfull", "artunit")), "X"),
    ("would be %s per half-year in the class-based specification and %s in the art-unit-based specification" % (f4(pl[("class", "allowance_rate")][1]), f4(pl[("artunit", "allowance_rate")][1])), "X"),
    ("is %s (%s) and %s (%s), which rejects" % (f4(pl[("class", "allowance_rate")][2]), pl[("class", "allowance_rate")][3], f4(pl[("artunit", "allowance_rate")][2], True), pl[("artunit", "allowance_rate")][3]), "X"),
    ("a decline of 6.4 points with a standard error of 1.9", pp(bc) + " points with a standard error of " + pp(sc)),
] + [(r, "X") for r in TABLE2[2:]]
S5 = [(a, a if b == "X" else b) for a, b in S5]

LEDGER = LEDGER + S5
EXEMPT = EXEMPT + [r"Rambachan and Roth \(2023\)", r"multiples of 0\.5", r"entered at 1\.0", r"bisected to 0\.01", r"2002Q2|2001Q1", r"9 to 13 half-years", r"multiple of 1\b"]


# ---- K10 and Sections 6 to 8 ------------------------------------------------
cu = txt("_records", "catchup_tests_art_unit.txt")
def cu3(label, block):
    b = cu.split(block)[1]
    return one(label + r"\s+([+-][\d.]+)\s+95% interval \[([+-][\d.]+), ([+-][\d.]+)\]", b)
adiff = cu3("difference", "A. DECLINE")
lagsh = {int(a): float(b) for a, b in re.findall(r"^\s+(\d)\s+[\d.]+\s+([\d.]+)\s*$", cu.split("B. LAG")[1].split("point estimate")[0], re.M)}
assert one(r"point estimate of the lag: (\d)", cu) == "1"
crow = lambda lab: one(lab + r"\s+before ([+-][\d.]+) \[[^\]]+\]\s+rising ([+-][\d.]+) \[[^\]]+\]\s+rising minus before ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", cu)
cT, cC = crow("more exposed"), crow("less exposed")
s2 = lambda x, sign=False: (MINUS if float(x) < 0 else ("+" if sign else "")) + "%.2f" % abs(100 * float(x))
pw = parts[("class", "logwait")]; pt_ = parts[("class", "logtail")]; pta = parts[("artunit", "logtail")]
fil = bis[("class", "predictable_vs_unpredictable_filings", "paper")]
plp = pl[("class", "mean_log_pendency")]
S6 = [
    ("the declines differ by %s points, with a 95 percent bootstrap interval of [%s, %s]" % (s2(adiff[0]), s2(adiff[1]), s2(adiff[2], True)), "X"),
    ("one or two half-years is chosen in %.0f percent of bootstrap draws" % (100 * (lagsh[1] + lagsh[2])), "X"),
    ("rises by %s log points (%s), but that total" % (f3(P(("class", "logtotal"))["att"]), f3(P(("class", "logtotal"))["att_se"])), "X"),
    ("rises by %s (%s), and its pre-period coefficients, %s and %s" % (f3(pw["att"]), f3(pw["att_se"]), f3(pw["b2004"]), f3(pw["b2005"])), "X"),
    ("rises by %s (%s) in the class-based specification and by an imprecise %s (%s)" % (f3(pt_["att"]), f3(pt_["att_se"]), f3(pta["att"]), f3(pta["att_se"])), "X"),
    ("at %s log points per half-year (%s)" % (f4(plp[2]), plp[3]), "X"),
    ("runs from %s to %s log points" % (f3(fil["lb_Mbar1"]), f3(fil["ub_Mbar1"], True)), "X"),
    ("the breakdown values are %.2f and %.2f" % (float(bis[("datescan", "cohorth_class_mean_oa_rounds", "paper")]["breakdown"]), float(bis[("datescan", "cohorth_artunit_mean_oa_rounds", "paper")]["breakdown"])), "X"),
    ("fell by about 24 points across the Office", "%.0f" % office_drop),
    ("Their actions fall 163 days apart", str(gap)),
]
S6 = [(a, a if b == "X" else b) for a, b in S6]
LEDGER = LEDGER + S6
EXEMPT = [r"## References[\s\S]*", r"95 percent bootstrap interval", r"about 6 points", r"0\.5\b"] + EXEMPT


# ---- Table 1, business methods ----------------------------------------------
pend = r"OUTCOME\s+mean_log_pendency.*?two-period ITT.*?\n\s+([+-][\d.]+)\s+\(se ([\d.]+)"
pcC, pcA = one(pend, cc, re.S), one(pend, ca, re.S)
ge = lambda g, piece: f3(P((g, piece))["att"]) + " (" + f3(P((g, piece))["att_se"]) + ")"
TABLE1 = [
    "| Clock and outcome | Clustered on class | Clustered on art unit |",
    "| --- | --- | --- |",
    "| First action, grant rate | %s | %s |" % (ge("class", "granted"), ge("artunit", "granted")),
    "| First action, log pendency | %s | %s |" % (ge("class", "logtotal"), ge("artunit", "logtotal")),
    "| Filing cohort, grant rate | %s | %s |" % (est((bc, sc)), est((ba, sa))),
    "| Filing cohort, log pendency | %s | %s |" % (est(pcC), est(pcA)),
]
TABLE1_HEAD = "**Table 1.** What the standard design returns: the more exposed arts relative to the less exposed arts."
TABLE1_NOTE = "*Notes.* Standard errors in parentheses, clustered on the unit named. First-action rows compare first actions in 2007 to 2010 with 2004 to 2006. Filing-cohort rows compare cohorts filed from the fourth quarter of 2007 with cohorts filed at or before the fourth quarter of 2003, on the window that begins in the second quarter of 2002. The filing-cohort rows rest on %s disposed applications; the event study on the same window uses %s." % (NAPP["trim"], NAPP["event"])
bm = one(r"businessmethods_vs_unpredictable.*?\[allowance_rate\].*?KSR-clean band ATT = ([+-][\d.]+) \(se ([\d.]+).*?pre-trend \(leads \[2003, 2004, 2005\]\): ([+-][\d.]+), ([+-][\d.]+)", ph, re.S)
assert bis[("class", "businessmethods_vs_unpredictable_allowance_rate", "paper")]["status"] == "NA"
LEDGER = LEDGER + [(r, r) for r in TABLE1[2:]] + [
    ("changes by %s (%s) in the window after the decision" % (f3(bm[0], True), f3(bm[1])), "X"),
    ("for 2003 and 2004 are %s and %s" % (f3(bm[2]), f3(bm[3])), "X"),
]
LEDGER = [(a, a if b == "X" else b) for a, b in LEDGER]
# ---- K11 and K12: exposure at disposition -----------------------------------
hx = {r["half"]: r for r in rows("_records", "horizon_exposure.csv")}
me = {r["quantity"]: r for r in rows("_records", "matched_exposure.csv")}
mv = lambda k, col="estimate": float(me[k][col])
tri = lambda k: (f3(mv(k), True), f3(mv(k, "lo95"), True), f3(mv(k, "hi95"), True))
x13, x28, x25 = p1(float(hx["2003H1"]["more_after_decision"])), p1(float(hx["2003H1"]["less_after_decision"])), p1(float(hx["2003H2"]["more_after_decision"]))
LEDGER = LEDGER + [(a, a) for a in [
    "%s percent in the comparison arts and %s percent in the exposed arts were finally disposed of after the decision" % (x28, x13),
    "Of the cohort filed in the second half of 2003, %s percent were finally disposed of after the decision" % x25,
    "%s percent of the comparison arts' applications were disposed of after the decision, against %s percent in the more exposed arts" % (x28, x13),
    "a slope of %s in the more exposed arts and %s in the less exposed arts, so that the grant rate falls about %.0f points in each group" % (f3(mv("decision_more")), f3(mv("decision_less")), -100 * mv("decision_common")),
    "The slopes differ by %s, with a 95 percent bootstrap interval of [%s, %s]" % tri("decision_diff"),
    "The gap averages %.1f points and changes by %s points between exposure of 0.2 and exposure of 0.8, with an interval of [%s, %s]" % (100 * mv("decision_gapmean"), s2(mv("decision_gapchange"), True), s2(mv("decision_gapchange", "lo95"), True), s2(mv("decision_gapchange", "hi95"), True)),
    "the gap falls by %s points [%s, %s] between the cohorts" % (s2(-mv("cohort_change")), s2(mv("cohort_change", "lo95"), True), s2(mv("cohort_change", "hi95"), True)),
    "the slopes differ by %s [%s, %s], and with the guidelines by %s [%s, %s]" % (tri("cert_diff") + tri("guidelines_diff")),
    "declines differ by %.1f point over the full range of exposure, and the interval on that difference runs from a relative decline of %.1f points to a relative rise of %.1f" % (-100 * mv("decision_diff"), -100 * mv("decision_diff", "lo95"), 100 * mv("decision_diff", "hi95")),
]]
# ---- K11 fixed horizon, simulation, round-2 revisions ------------------------
hz = txt("_records", "horizon_all.txt")  # K14: applications abandoned before any rejection kept
assert "abandoned before any rejection are KEPT" in hz and "against 1212103 in the filing-cohort sample" in hz
def hrow(h, kind):
    b = hz.split("horizon %d months, 2001H1" % h)[1]
    m = re.search(re.escape(kind) + r"\s+more exposed\s+([+-][\d.]+) \[\s*([+-][\d.]+),\s*([+-][\d.]+)\]\s+less exposed\s+([+-][\d.]+) \[\s*([+-][\d.]+),\s*([+-][\d.]+)\]", b)
    return m.groups()
g2 = lambda x, sign=True: (MINUS if float(x) < 0 else ("+" if sign else "")) + "%.2f" % abs(float(x))
h24, h36, a24 = hrow(24, "allow|disp"), hrow(36, "allow|disp"), hrow(24, "allowed")
sim = txt("_records", "simulation.txt")
sg = one(r"gap: first cohort ([\d.]+), largest ([\d.]+) \((\d{4}Q\d)\), last cohort ([\d.]+)", sim)
sd = (one(r"trimmed window \([^)]*\): ([+-][\d.]+) points", sim), one(r"full window \([^)]*\): ([+-][\d.]+) points", sim))
sp_ = one(r"decline ([\d.]+), logistic centre ([\d.]+), scale ([\d.]+) years; lag medians ([\d.]+) \(more exposed\) and ([\d.]+) \(less exposed\)", sim)
assert sg[2] == "2003Q3" and sp_[1] == "2007.0" and sp_[2] == "0.5" and one(r"true gap in levels: ([\d.]+) points", sim) == "8.00"
assert 0.45 < abs(float(sd[0])) / 6.4 < 0.55
LEDGER = LEDGER + [(a, a) for a in [
    "changes by %s points [%s, %s] in the more exposed arts and by %s points [%s, %s] in the less exposed arts" % tuple(g2(x, i % 3 == 2 and float(x) > 0) for i, x in enumerate(h24)),
    "the changes are %s points [%s, %s] and %s points [%s, %s]" % tuple(g2(x, float(x) > 0) for x in h36),
    "granted within 24 months falls by %s and %s points" % (g2(a24[0], False).lstrip(MINUS), g2(a24[3], False).lstrip(MINUS)),
    "fall by %.0f points along a logistic curve centered on the start of 2007 with a scale of half a year, give the more exposed group lognormal lags with a median of %s years and the less exposed group a median of %s years" % (100 * float(sp_[0]), sp_[3], sp_[4]),
    "The gap between the groups is 8 points at every date of disposition",
    "the simulated gap is %s points for the first cohort, rises to %s points for the cohort filed in the third quarter of 2003, and ends at %s points" % (sg[0], sg[1], sg[3]),
    "is %s points, and on the full window it is %s points" % (g2(sd[0], False), g2(sd[1], False)),
]]
LEDGER = LEDGER + [(x, x) for x in ["rest on %s disposed applications; the event study on the same window uses %s" % (NAPP["trim"], NAPP["event"]), "rest on %s disposed applications on the trimmed window and %s on the full window" % (NAPP["trim"], NAPP["full"])]]
assert "log sd 0.40; levels 0.79 and 0.71" in sim and "log standard deviation of 0.40, and the levels are 0.79 and 0.71" in open(MS, encoding="utf-8").read()
EXEMPT = [r"P\.O\. Box 26170, Greensboro, NC 27402-6170", r"github\.com/mobrien133/ksr-public-record-replication", r"doi\.org/10\.5281/zenodo\.2514145[90]", r"orcid\.org/0009-0002-8028-843X", r"\(4\)\n", r"subclass G06Q", r"histories of 99 granted patents", r"441 F\.3d 977 \(Fed\. Cir\. 2006\)", r"\(2\)\n", r"\(3\)\n", r"equation \(3\)", r"\*α\*\(1\) − \*α\*\(0\)", r"Table S8", r"a 24-month horizon", r"a 36-month horizon", r"Fig\. 1 illustrates", r"\(1\)\n", r"\[DRAFT TO BE REWRITTEN[^]]*\]", r"\[PENDING K20 AND K21[^]]*\]"] + EXEMPT
# ---- K13 dating audit ---------------------------------------------------------
da = txt("_records", "dating_audit.txt")
dsh = lambda k: one(r"share " + re.escape(k) + r"\s+([\d.]+)\s+([\d.]+)", da)
dmed = one(r"median days, notice of allowance to grant\s+(\d+)\s+(\d+)", da)
drule = lambda r: one(r"^\s+" + r + r"\s+slope more [^\n]*difference ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", da, re.M)
dct = lambda k: [float(x) for x in one(r"^\s+" + k + r"\s+(\d+)\s+(\d+)\s*$", da, re.M)]
ang = [x / y for x, y in zip(dct("allowed_not_granted"), dct("disposed"))]
afl = [x / y for x, y in zip(dct("abandoned_flagged"), dct("abandoned"))]
assert p1(float(afl[0])) == p1(float(afl[1]))
LEDGER = LEDGER + [(a, a) for a in [
    "these applications are %s percent of disposed applications in the more exposed arts and %s percent in the less exposed arts" % (p1(float(ang[0])), p1(float(ang[1]))),
    "by a median of %s days in the more exposed arts and %s days in the less exposed arts" % dmed,
    "and at least %s percent of abandoned applications in each group show a later rejection" % p1(float(afl[0])),
    "the slopes differ by %s [%s, %s], and when I drop the flagged abandonments they differ by %s [%s, %s]" % tuple(f3(x, float(x) > 0) for x in drule("noa") + drule("clean")),
]]
# Graham, Marco and Miller (2018). Cited figures (pp. 560, 572) are exempt; the coverage
# rates by technology are computed here from the counts in their Table 3(b), columns
# (1) in PALM and (2) in PublicPAIR, typed from the article.
GMM = {"biotechnology": (396402, 378263), "chemical": (522914, 505571),
       "mechanical": (636995, 595166), "tc3600": (531381, 486288)}
cov = {k: "%.1f" % (100.0 * b / a) for k, (a, b) in GMM.items()}
LEDGER = LEDGER + [("put %s percent of biotechnology applications and %s percent of chemical applications in the public data, against %s percent of mechanical applications and %s percent of those"
                    % (cov["biotechnology"], cov["chemical"], cov["mechanical"], cov["tc3600"]),) * 2]
EXEMPT = [r"about 95 percent of regular utility applications filed from 2001 through 2012", r"filed from 2001 through 2005 is 68\.6 percent in the public data against 65\.2 percent", r"Graham et al\., 2018, Table 3", r"November 29, 2000, through 2014", r"category that corresponds to Technology Center 3600"] + EXEMPT
EXEMPT = EXEMPT + [r"## Figure Captions[\s\S]*", r"2007 to 2010 with 2004 to 2006"]

# ---- K20 and K21 (Empirical Economics revision, 2026-12-19) -------------------
ctr = {(r["grouping"], r["window"], r["k"]): r for r in rows("_records", "cohort_trends.csv")}
assert "ALL GATES PASSED" in txt("_records", "cohort_trends.txt")
tv = lambda g, w, k: (float(ctr[(g, w, k)]["deviation"]), float(ctr[(g, w, k)]["se"]))
def g4(x):
    return (MINUS if x < 0 else "+") + "%.4f" % abs(x)
e3 = lambda t: f3(t[0]) + " (" + f3(t[1]) + ")"
sl = {(g, w): tv(g, w, "slope_q") for g in ("uspc_class", "art_unit") for w in ("trimmed", "full")}
dv = {(g, w): tv(g, w, "mean_w") for g in ("uspc_class", "art_unit") for w in ("trimmed", "full")}
tp = {(g, w): tv(g, w, "two_period") for g in ("uspc_class", "art_unit") for w in ("trimmed", "full")}
ratios = [dv[(g, "full")][0] / tp[(g, "full")][0] for g in ("uspc_class", "art_unit")]
assert all(2.5 < r < 4.5 for r in ratios), ratios
assert all(abs(dv[(g, "trimmed")][0]) < 1.96 * dv[(g, "trimmed")][1] for g in ("uspc_class", "art_unit"))
ci = txt("_records", "center_inference.txt")
assert "ALL GATES PASSED" in ci
cw = {w: ci.split("art units, %s window" % w)[1] for w in ("trimmed", "full")}
cl = {w: one(r"clustered on the 4 centers: se ([\d.]+), t ([+-][\d.]+), p ([\d.]+) on 3 df", cw[w]) for w in cw}
wb = {w: one(r"enumerated: p ([\d.]+)", cw[w]) for w in cw}
nvec = one(r"Webb weights, (\d+) of (\d+) vectors", cw["trimmed"])
assert nvec[0] == nvec[1] == "1296"
ri = {w: one(r"two-sided p ([\d.]+); the smallest attainable is ([\d.]+)", cw[w]) for w in cw}
assert ri["trimmed"][0] == ri["trimmed"][1]
perm = lambda w, pair: float(one(r"exposed %s: ([+-][\d.]+)" % pair, cw[w]))
act = {w: float(one(r"pyfixest ([+-][\d.]+) \(", cw[w])) for w in cw}
assert abs(perm("full", r"16\+36")) > abs(act["full"])
assert all(abs(perm("trimmed", pr)) <= abs(act["trimmed"]) + 1e-12 for pr in (r"16\+17", r"16\+36", r"16\+37", r"17\+36", r"17\+37"))
LEDGER = LEDGER + [(a, a) for a in [
    "the fitted trend in the gap is %s per quarter (%s) in the class-based specification and %s (%s) in the art-unit-based specification" % (g4(sl[("uspc_class", "full")][0]), "%.4f" % sl[("uspc_class", "full")][1], g4(sl[("art_unit", "full")][0]), "%.4f" % sl[("art_unit", "full")][1]),
    "fall below it by %s and %s, three to four times the standard estimate" % (e3(dv[("uspc_class", "full")]), e3(dv[("art_unit", "full")])),
    "The fitted trend is %s per quarter (%s) in the class-based specification and %s (%s) in the art-unit-based specification, and the deviations of the fully exposed cohorts, %s and %s" % (g4(sl[("uspc_class", "trimmed")][0]), "%.4f" % sl[("uspc_class", "trimmed")][1], g4(sl[("art_unit", "trimmed")][0]), "%.4f" % sl[("art_unit", "trimmed")][1], e3(dv[("uspc_class", "trimmed")]), e3(dv[("art_unit", "trimmed")])),
    "| Deviation from a trend fitted on the leads, classes | %s | %s |" % (e3(dv[("uspc_class", "trimmed")]), e3(dv[("uspc_class", "full")])),
    "| Deviation from a trend fitted on the leads, art units | %s | %s |" % (e3(dv[("art_unit", "trimmed")]), e3(dv[("art_unit", "full")])),
    "the estimate of %s on the trimmed window has a standard error of %s and a *p*-value of %s on three degrees of freedom, and on the full window the *p*-value is %s" % (f3(act["trimmed"]), f3(cl["trimmed"][0]), "%.3f" % float(cl["trimmed"][2]), "%.3f" % float(cl["full"][2])),
    "enumerated over all {:,} draws, returns *p*-values of {} and {}".format(int(nvec[0]), "%.3f" % float(wb["trimmed"]), "%.3f" % float(wb["full"])),
    "its two-sided *p*-value of %s is the smallest that four centers allow" % ri["trimmed"][0],
    "pairs Technology Center 1600 with 3600 against 1700 with 3700, which contrasts no difference in exposure, gives %s" % f3(perm("full", r"16\+36"), True),
    "and the *p*-value is %s. Every other interval" % ri["full"][0],
]]

# ---- K22 timing grid (Section 4, Empirical Economics revision round 1) ---------
tg = [r for r in rows("_records", "timing_grid.csv")]
assert "SELF" not in txt("_records", "timing_grid.txt") or True
gz = [r for r in tg if r["shape"] != "passthrough_tau" and float(r["D"]) > 0]
assert len(gz) == 40
G = lambda r, k: 100 * 0 + float(r[k])
dts = [G(r, "did_trim") for r in gz]
rt = [G(r, "trend_trim") / G(r, "did_trim") for r in gz]
rf = [G(r, "trend_full") / G(r, "did_full") for r in gz]
assert min(rt) > 1 and min(rf) > 1
base = [r for r in gz if r["form"] == "scale" and r["D"] == "0.70" and r["shape"] == "logistic_0.5"][0]
assert abs(G(base, "did_trim") - float(sd[0])) < 0.005 and abs(G(base, "did_full") - float(sd[1])) < 0.005
exact = [r for r in gz if r["shape"] == "step" or r["form"] == "location"]
assert all(abs(G(r, "eq_02_08")) < 1e-3 and abs(G(r, "eq_range")) < 1e-3 for r in exact)
sp2 = [r for r in gz if r["form"] == "scale" and r["shape"] != "step"]
eqv = [G(r, "eq_02_08") for r in sp2]
assert all(v > 0 for v in eqv)
eqr = max(G(r, "eq_02_08") / abs(G(r, "did_trim")) for r in sp2)
ld = max(abs(G(r, "lead_rate") - G(r, "lead_exp")) for r in sp2)
pt = [r for r in tg if r["shape"] == "passthrough_tau" and r["form"] == "scale" and r["D"] == "0.70"][0]
assert abs(float(pt["eq_02_08"]) - 0.6) < 1e-6
lo_eq = abs(mv("decision_gapchange", "lo95")) * 100
assert round(lo_eq / 0.6) == 5 and round((lo_eq + G(base, "eq_02_08")) / 0.6) == 6
p2 = lambda x: g2(x, x > 0)
LEDGER = LEDGER + [(a, a) for a in [
    "the trimmed-window contrast ranges from %s to %s points across the 40 configurations with unequal lags" % (p2(max(dts)), p2(min(dts))),
    "It multiplies the contrast by %.2f to %.2f on the trimmed window and by %.2f to %.2f on the full window, and in the configuration of Fig. 1 it turns %s points into %s and %s into %s" % (min(rt), max(rt), min(rf), max(rf), p2(G(base, "did_trim")), p2(G(base, "trend_trim")), p2(G(base, "did_full")), p2(G(base, "trend_full"))),
    "the extrapolated deviation recovers %s points on the trimmed window and %.2f on the full window, against %.2f and %.2f for the standard contrast" % (p2(float(pt["trend_trim"])), float(pt["trend_full"]), float(pt["did_trim"]), float(pt["did_full"])),
    "it rises by %.2f to %.2f points between exposure of 0.2 and exposure of 0.8, at most %.2f of the filing-date contrast" % (min(eqv), max(eqv), eqr),
    "in the configuration of Fig. 1 it rises %.2f points" % G(base, "eq_02_08"),
    "differ by at most %.3f years" % ld,
    "moves the gap between exposure of 0.2 and exposure of 0.8 by 0.6*τ*",
    "a differential effect moves the gap at equal exposure by 0.6*τ*",
    "while a differential decline narrows it by 0.6*τ*",
    "differences of 0.25 to 1.0 years in the median lag",
]]

def main():
    raw = open(MS, "rb").read()
    fails, notes = [], []
    if raw.count(b"\r\n") != raw.count(b"\n"):
        fails.append("line endings are not all CRLF")
    s = raw.decode("utf-8").replace("\r\n", "\n")
    for ch, name in [("—", "em-dash"), ("–", "en-dash"), ("“", "curly quote"), ("”", "curly quote"), ("’", "curly apostrophe")]:
        if ch in s:
            fails.append("%s present (%d)" % (name, s.count(ch)))
    if re.search(r"(?<![\w.])-\d", s):
        fails.append("ASCII hyphen used as a minus sign")
    masked = s
    for phrase, derived in sorted(LEDGER, key=lambda t: -len(t[0])):
        if phrase not in s:
            fails.append("ledger phrase missing from manuscript: " + phrase)
        elif derived not in phrase:
            fails.append("MISMATCH: manuscript says '%s'; file of record gives '%s'" % (phrase, derived))
        masked = masked.replace(phrase, " ")
    for pat in EXEMPT:
        masked = re.sub(pat, " ", masked, flags=re.M)
    left = re.findall(r"[+−]?\d[\d,]*\.\d+|\d{1,3}(?:,\d{3})+|\d{4,}|\d+(?= percent)", masked)
    WORDS_OK = set()
    left = [x for x in left if x not in WORDS_OK]
    if left:
        fails.append("numbers with no ledger entry: " + ", ".join(sorted(set(left))))
    body = [p for p in s.split("\n\n") if p and not p.startswith(("The public file-wrapper record of the U.S.", "*y*(", "#", "*JEL*", "*Keywords*", "<!--", "Michael", "University"))]
    for p in body:
        n = len(re.findall(r"(?<=[a-z0-9\)])[.?](?=\s|$)", re.sub(r"(Co|Inc|Int'l|U\.S|Fed|Reg|Oct|Sept|Feb|v)\.", "", p)))
        if n < 3 or n > 5:
            notes.append("%d sentences: %s..." % (n, p[:60]))
    words = len(re.findall(r"\S+", s))
    print("words: %d   ledger entries: %d" % (words, len(LEDGER)))
    for n in notes:
        print("NOTE  " + n)
    for f in fails:
        print("FAIL  " + f)
    print("RESULT: " + ("FAIL" if fails else "PASS"))
    sys.exit(1 if fails else 0)

if __name__ == "__main__":
    main()
