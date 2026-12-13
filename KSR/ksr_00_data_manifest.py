#!/usr/bin/env python3
"""
ksr_00_data_manifest.py  -  K15: manifest of the input data and the software

PURPOSE
  Write KSR/_records/data_manifest.txt: for each bulk archive and for the
  application panel, the file name, size in bytes, modification date and
  SHA-256; the number of data rows in the panel; and the versions of Python,
  the Python packages and (if Rscript is on the PATH) R and HonestDiD.
  A reader who downloads the archives can compare checksums before rebuilding.

LOCKED DESIGN DECISIONS
  1. Inputs are only read. The files written are inside the repository.
  2. Self-test first: the hashing routine is checked against a known digest.
  3. Resumable: a file already hashed, with the same size and modification
     time, is not hashed again (delete data_manifest_state.json to force it).
  4. Time is measured, not guessed: the script prints the rate after the
     first 2 GB of each file so the length of the run is known early.
  5. Gate: the panel must have 10,487,446 data rows (the count printed by
     ksr_03_estimate.py in ksr_phase3_results.txt). PASS or FAIL is written.

USAGE (single line each):
  python KSR\\ksr_00_data_manifest.py --selftest
  python KSR\\ksr_00_data_manifest.py --bulk-dir "<folder with the three zip files>" --in-csv "E:\\Storage\\Google Drive\\Dissertation\\KSR\\ksr_app_level.csv"
ASCII only.
"""
import argparse, datetime as dt, glob, hashlib, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "_records", "data_manifest.txt")
STATE = os.path.join(HERE, "_records", "data_manifest_state.json")
PANEL_ROWS = 10487446
CHUNK = 16 * 1024 * 1024


def sha256(path, count_lines=False, progress=True):
    h, n, lines, t0, told = hashlib.sha256(), 0, 0, time.time(), False
    with open(path, "rb") as fh:
        while True:
            b = fh.read(CHUNK)
            if not b:
                break
            h.update(b)
            n += len(b)
            if count_lines:
                lines += b.count(b"\n")
            if progress and not told and n >= 2 * 1024 ** 3:
                rate = n / (time.time() - t0)
                left = (os.path.getsize(path) - n) / rate
                print("    %.0f MB/s measured; about %.1f minutes left for this file" % (rate / 1e6, left / 60), flush=True)
                told = True
    return h.hexdigest(), lines


def selftest():
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), "t.csv")
    with open(p, "wb") as fh:
        fh.write(b"a,b\n1,2\n3,4\n")
    d, lines = sha256(p, count_lines=True, progress=False)
    assert d == hashlib.sha256(b"a,b\n1,2\n3,4\n").hexdigest() and lines == 3, "hash or line count wrong"
    assert hashlib.sha256(b"abc").hexdigest().startswith("ba7816bf8f01cfea"), "sha256 not standard"
    print("SELF-TEST PASS")


def versions():
    out = ["python %s" % sys.version.split()[0]]
    for m in ("numpy", "pandas", "pyfixest", "ijson", "openpyxl", "matplotlib"):
        try:
            mod = __import__(m)
            out.append("%s %s" % (m, getattr(mod, "__version__", "version not exposed")))
        except Exception as e:
            out.append("%s not importable (%s)" % (m, type(e).__name__))
    try:
        r = subprocess.run(["Rscript", "-e", "cat(R.version.string, '; HonestDiD ', as.character(packageVersion('HonestDiD')), sep='')"],
                           capture_output=True, text=True, timeout=120)
        out.append(r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else "R: Rscript ran but reported nothing (%s)" % r.stderr.strip()[:80])
    except Exception as e:
        out.append("R: Rscript not found on PATH (%s); record the R and HonestDiD versions by hand" % type(e).__name__)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--bulk-dir")
    ap.add_argument("--in-csv")
    a = ap.parse_args()
    selftest()
    if a.selftest:
        return
    if not (a.bulk_dir and a.in_csv):
        raise SystemExit("give --bulk-dir and --in-csv")
    zips = sorted(glob.glob(os.path.join(a.bulk_dir, "*patent-filewrapper-full-json*.zip")))
    if len(zips) != 3:
        raise SystemExit("expected 3 bulk archives named *patent-filewrapper-full-json*.zip in %s, found %d" % (a.bulk_dir, len(zips)))
    if not os.path.exists(a.in_csv):
        raise SystemExit("panel not found: %s" % a.in_csv)
    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    rows = []
    for p, is_panel in [(z, False) for z in zips] + [(a.in_csv, True)]:
        st = os.stat(p)
        key = "%s|%d|%d" % (os.path.basename(p), st.st_size, int(st.st_mtime))
        if key in state:
            print("already hashed: %s" % os.path.basename(p))
        else:
            print("hashing %s (%.1f GB)" % (os.path.basename(p), st.st_size / 1e9), flush=True)
            t0 = time.time()
            d, lines = sha256(p, count_lines=is_panel)
            state[key] = {"sha256": d, "lines": lines, "seconds": round(time.time() - t0)}
            os.makedirs(os.path.dirname(STATE), exist_ok=True)
            json.dump(state, open(STATE, "w"), indent=1)
        s = state[key]
        rows.append((os.path.basename(p), st.st_size, dt.date.fromtimestamp(st.st_mtime).isoformat(), s["sha256"], s["lines"], is_panel))
    n = [r[4] - 1 for r in rows if r[5]][0]
    gate = "PASS" if n == PANEL_ROWS else "FAIL"
    L = ["ksr_00_data_manifest.py  written %s" % dt.datetime.now().isoformat(timespec="seconds"), "",
         "INPUT FILES (name; bytes; modified; SHA-256)"]
    for r in rows:
        L.append("  %s; %d; %s; %s" % r[:4])
    L += ["", "panel data rows: %d, against %d expected: GATE %s" % (n, PANEL_ROWS, gate), "", "SOFTWARE"] + ["  " + v for v in versions()]
    open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("wrote KSR/_records/data_manifest.txt")
    if gate != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
