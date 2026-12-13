#!/usr/bin/env python3
"""
ksr_07_logged_reruns.py
Reruns the KSR scripts that print to the console and write no file, and keeps
what they print.

WHY THIS RUN EXISTS
  Pass 1 on the KSR paper (claude/KSR_PASS1_CODE_AUDIT_RECORD.md) found that
  the numbers the abstract leads with have no output file anywhere in the
  repository. The decision-against-guidance difference (0.122, s.e. 0.022),
  the exposure intercepts and slopes, the first-action-interval windows and
  every figure in Appendix B come from four scripts that print and exit. Their
  results survive only as text pasted into chat and copied into records. A
  number of record needs a file of record.

WHAT IT DOES
  Runs each command below with the same interpreter, captures standard output
  and standard error together, and writes them to KSR\\_records\\<tag>.txt
  under a header giving the command, the start time, the Python and pyfixest
  versions and the script's size and modification time. After each run it
  looks in the captured text for figures already published from that run and
  prints FOUND or NOT FOUND for each.

LOCKED DESIGN DECISIONS
  1. The scripts are run as they stand. Nothing is patched, and the panel is
     only read.
  2. Everything written goes to KSR\\_records inside the repository.
  3. Resumable: a run whose record ends with the line "EXIT 0" is skipped.
     Delete the record to force a rerun.
  4. A figure NOT FOUND is reported and does not stop the batch. It means
     either the invocation below is not the one that produced the published
     number or the number has moved, and either is something to know.
  5. The invocations are the ones the records give: the cohort script at
     --queue-lag 16 --lead-from -22 --exposure-gls (KSR_PASS2_RECORD section
     2), the inference and interval scripts at their defaults, each under
     both groupings.
  6. The first command run is the shortest, so the cost of one pass over the
     panel is measured before the rest are started.

USAGE (single line each, no caret continuation):
  python ksr_07_logged_reruns.py --selftest
  python ksr_07_logged_reruns.py --in-csv "E:\\Storage\\Google Drive\\Dissertation\\KSR\\ksr_app_level.csv"
  python ksr_07_logged_reruns.py --in-csv "..." --only pass10_class,interval_class
ASCII only.
"""

import argparse
import datetime as dt
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ARCH = os.path.normpath(os.path.join(HERE, "..", "submission", "Archive"))

# tag, script path, extra arguments, figures already published from this run
RUNS = [
    ("lagprobe", os.path.join(ARCH, "ksr_pass6_lag_probe.py"), [], []),
    ("interval_class", os.path.join(HERE, "ksr_pendency_interval.py"), [],
     ["0.0556", "0.1780"]),
    ("interval_artunit", os.path.join(HERE, "ksr_pendency_interval.py"),
     ["--grouping", "art_unit"], ["0.0570", "0.1796"]),
    ("pass10_class", os.path.join(ARCH, "ksr_pass10_inference.py"), [],
     ["0.0224", "29.78", "0.0138", "0.1354"]),
    ("pass10_artunit", os.path.join(ARCH, "ksr_pass10_inference.py"),
     ["--grouping", "art_unit"], ["0.0235", "27.227", "0.0292", "0.1880"]),
    ("pass10_aggregate", os.path.join(ARCH, "ksr_pass10_inference.py"),
     ["--wide-treated"], ["0.0183", "0.0332"]),
    ("dosetest", os.path.join(ARCH, "ksr_pass4_dose_test.py"), [], []),
    ("cohort_class", os.path.join(HERE, "ksr_cohort_outcomes.py"),
     ["--queue-lag", "16", "--lead-from", "-22", "--exposure-gls"],
     ["0.0640", "0.0928", "0.0689"]),
    ("cohort_artunit", os.path.join(HERE, "ksr_cohort_outcomes.py"),
     ["--queue-lag", "16", "--lead-from", "-22", "--exposure-gls",
      "--grouping", "art_unit"], ["0.0650", "0.1494", "0.0782"]),
    # K8: the full lead window, from the first quarter of the record (2001Q1, k = -27)
    ("cohort_class_fullwindow", os.path.join(HERE, "ksr_cohort_outcomes.py"),
     ["--queue-lag", "16", "--exposure-gls"], ["0.0483"]),
    ("cohort_artunit_fullwindow", os.path.join(HERE, "ksr_cohort_outcomes.py"),
     ["--queue-lag", "16", "--exposure-gls", "--grouping", "art_unit"], []),
]


def header(cmd, script):
    try:
        import pyfixest
        pfv = pyfixest.__version__
    except Exception as e:  # reported, not hidden
        pfv = "not importable (%s)" % e
    st = os.stat(script) if os.path.exists(script) else None
    lines = ["# record written by ksr_07_logged_reruns.py",
             "# command: " + " ".join('"%s"' % c if " " in c else c for c in cmd),
             "# started: " + dt.datetime.now().isoformat(timespec="seconds"),
             "# python: " + sys.version.split()[0] + "   pyfixest: " + pfv,
             "# script: %s" % script,
             "# script bytes: %s   modified: %s" % (
                 st.st_size if st else "MISSING",
                 dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds") if st else "MISSING"),
             "# " + "-" * 70, ""]
    return "\n".join(lines)


def finished(path):
    if not os.path.exists(path):
        return False
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        tail = fh.read().rstrip().splitlines()[-1:]
    return tail == ["EXIT 0"]


def run_one(tag, cmd, script, expect, out_dir):
    """Returns (status, seconds, found, missing)."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, tag + ".txt")
    if finished(path):
        return "skipped", 0.0, [], []
    t0 = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(header(cmd, script))
        fh.flush()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             cwd=os.path.dirname(script) or None, env=env)
        for raw in p.stdout:
            line = raw.decode("utf-8", errors="replace")
            fh.write(line.replace("\r\n", "\n"))
            sys.stdout.write("    " + line.replace("\r\n", "\n"))
        rc = p.wait()
        fh.write("\nEXIT %d\n" % rc)
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read().split("# " + "-" * 70, 1)[-1]
    found = [e for e in expect if e in text]
    missing = [e for e in expect if e not in text]
    return ("ok" if rc == 0 else "exit %d" % rc), time.time() - t0, found, missing


def selftest():
    fails = []

    def check(cond, msg):
        print(("  ok    " if cond else "  FAIL  ") + msg)
        if not cond:
            fails.append(msg)

    d = tempfile.mkdtemp(prefix="ksr07_")
    good = os.path.join(d, "good.py")
    bad = os.path.join(d, "bad.py")
    with open(good, "w") as fh:
        fh.write("print('estimate +0.1234 (0.0100)')\n")
    with open(bad, "w") as fh:
        fh.write("import sys\nprint('about to fail')\nsys.exit(3)\n")
    out = os.path.join(d, "_records")
    s, _, f, m = run_one("good", [sys.executable, good], good, ["0.1234", "9.9999"], out)
    check(s == "ok" and f == ["0.1234"] and m == ["9.9999"],
          "a clean run is recorded and its published figure is found, an absent one reported")
    text = open(os.path.join(out, "good.txt")).read()
    check("# command:" in text and text.rstrip().endswith("EXIT 0"),
          "the record carries the command and the exit line")
    s2, _, _, _ = run_one("good", [sys.executable, good], good, [], out)
    check(s2 == "skipped", "a finished record is not rerun")
    s3, _, _, _ = run_one("bad", [sys.executable, bad], bad, [], out)
    check(s3 == "exit 3", "a failing script is recorded as failing")
    s4, _, _, _ = run_one("bad", [sys.executable, bad], bad, [], out)
    check(s4 == "exit 3", "a failed record is rerun, not skipped")
    check("0.1234" not in open(os.path.join(out, "good.txt")).read().split("# " + "-" * 70)[0],
          "the header cannot satisfy a figure check")
    check(all(os.path.exists(r[1]) for r in RUNS),
          "every script in the batch exists: " + ", ".join(
              os.path.basename(r[1]) for r in RUNS if not os.path.exists(r[1])))
    print("SELF-TEST %s" % ("PASSED" if not fails else "FAILED: %d" % len(fails)))
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", default=None)
    ap.add_argument("--only", default=None, help="comma list of tags")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "_records"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    if not a.in_csv or not os.path.exists(a.in_csv):
        sys.exit("--in-csv is required and must exist")
    only = set(a.only.split(",")) if a.only else None
    unknown = (only or set()) - {r[0] for r in RUNS}
    if unknown:
        sys.exit("unknown tag(s): %s" % ", ".join(sorted(unknown)))
    summary = []
    for tag, script, extra, expect in RUNS:
        if only and tag not in only:
            continue
        if not os.path.exists(script):
            sys.exit("script not found: %s" % script)
        cmd = [sys.executable, script, "--in-csv", a.in_csv] + extra
        print("\n=== %s" % tag, flush=True)
        status, secs, found, missing = run_one(tag, cmd, script, expect, a.out_dir)
        print("=== %s: %s in %.1f minutes; published figures FOUND: %s; NOT FOUND: %s"
              % (tag, status, secs / 60, ", ".join(found) or "none listed",
                 ", ".join(missing) or "none"), flush=True)
        summary.append((tag, status, secs / 60, found, missing))
    print("\nSUMMARY")
    for tag, status, mins, found, missing in summary:
        print("  %-18s %-8s %6.1f min   found %d   not found %s"
              % (tag, status, mins, len(found), ", ".join(missing) or "-"))
    print("records are in %s" % a.out_dir)


if __name__ == "__main__":
    main()
