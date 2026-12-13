#!/usr/bin/env python3
"""
ksr_01_ingest.py  —  KSR (2007) app-level ingest (Phase 1)
==========================================================

PURPOSE
    Stream the ODP Patent File Wrapper historical bulk (PTFWPRE:
    2001-2010-... / 2011-2020-...-full-json.zip) into one app-level CSV for the
    KSR window (default filing years 2003-2012), extracting the fields the
    tech-area panel and the two-clock event study need — including a
    cost-of-performance proxy derived from each record's eventDataBag, which the
    Phase-0 probe showed runs back to ~2005 (so no OARD is required for office-
    action COUNTS / timing; OARD would only add the statutory rejection basis,
    which the event log does not carry and which therefore stays out of scope).

DESIGN DECISIONS / CONVENTIONS (locked; several settled by the Phase-0 probe)
    * Bulk shape is {"count", "patentFileWrapperDataBag":[ {record}, ... ]} and is
      streamed with ijson so a 1.7 GB zip never lands in memory. The same
      parse_record() runs in --selftest against the search API, so the extraction
      is validated on real records before any multi-GB pass.
    * TECH SPINE: native 3-digit USPC `class` (e.g. 705). CPC kept as a list for
      a G06Q cross-check. Tech-AREA grouping is deliberately NOT done here; it is
      an editable map applied at the panel step. This file emits raw class only.
    * ENTITY: entityStatusData.businessEntityStatusCategory. small_entity = 1 for
      {Small, Micro}, 0 for "Regular Undiscounted". NOTE: this is the LATEST
      status, not status-at-filing (probe found "Micro" on 2010 filings, which
      post-dates filing); treated as a filing-time proxy, flagged for a later
      fee-event reconstruction robustness check.
    * DISPOSITION: granted = patentNumber or grantDate present (clean grant flag,
      robust to post-grant status churn like "Patent Expired ... NonPayment").
      abandoned = not granted AND status/event indicates abandonment. These old
      cohorts are ~fully resolved.
    * COST PROXY from eventDataBag: count CTNF (non-final) and CTFR (final) action
      events — NOT the MCTNF/MCTFR mail duplicates — for office-action rounds;
      count RCE and restriction events; capture first-OA / allowance / abandon
      dates; pendency = disposition_date - filing_date. The OA-date fields exist
      precisely to let the examination outcome run on the office-action clock
      (examiner applied KSR on 2007-04-30) while filings run on the filing clock.
    * Resumable: per-input-file '.done' marker in the output dir; a completed zip
      is skipped on restart. CSV is append-mode with a single header.
    * House style: locked docstring, auto-locate inputs, streamed I/O, self-test,
      results to a text/CSV file. Read-only on inputs; never deletes.

USAGE
    python ksr_01_ingest.py --selftest          # ~300 apps via API -> sample CSV
    python ksr_01_ingest.py --bulk-dir .\\bulk    # stream every *full-json.zip there
    python ksr_01_ingest.py --bulk-dir .\\bulk --from-year 2003 --to-year 2012
"""

import os
import csv
import sys
import json
import time
import glob
import argparse
import zipfile
import datetime as dt
import urllib.request
import urllib.error

API_URL   = "https://api.uspto.gov/api/v1/patent/applications/search"
OUT_CSV   = "ksr_app_level.csv"
SAMPLE    = "ksr_app_level_sample.csv"
DONE_DIR  = "ksr_ingest_done"
FROM_YEAR = 2001
TO_YEAR   = 2026

COLUMNS = ["app_number", "filing_date", "filing_year", "filing_quarter",
           "effective_filing_date", "app_type",
           "uspc_class", "uspc_subclass", "uspc_symbol",
           "cpc_primary", "is_business_method",
           "entity_category", "small_entity",
           "art_unit", "national_stage",
           "granted", "grant_date", "patent_number",
           "abandoned", "status_text", "status_code",
           "first_oa_date", "n_nonfinal", "n_final", "n_office_actions",
           "n_rce", "n_restriction",
           "allowance_date", "abandon_date", "disposition_date", "pendency_days"]


# ---------------------------------------------------------------- helpers ----
def parse_date(s):
    if not s:
        return None
    try:
        return dt.date.fromisoformat(str(s)[:10])
    except ValueError:
        return None


def quarter(d):
    return f"{d.year}Q{(d.month - 1)//3 + 1}" if d else ""


def first_class(uspc_symbol, uspc_class):
    if uspc_class:
        return str(uspc_class).strip()
    if uspc_symbol and "/" in str(uspc_symbol):
        return str(uspc_symbol).split("/")[0].strip()
    return ""


def parse_record(rec):
    """One file-wrapper record dict -> one flat row dict (or None to drop)."""
    md = rec.get("applicationMetaData") or {}
    if (md.get("applicationTypeCode") or "").upper() != "UTL" and \
       (md.get("applicationTypeLabelName") or "") != "Utility":
        return None

    fdate = parse_date(md.get("filingDate"))
    if not fdate:
        return None

    uspc_symbol = md.get("uspcSymbolText") or ""
    uspc_class  = first_class(uspc_symbol, md.get("class"))
    uspc_sub    = md.get("subclass") or (uspc_symbol.split("/")[1]
                                         if "/" in uspc_symbol else "")
    cpc_bag     = md.get("cpcClassificationBag") or []
    cpc_primary = (cpc_bag[0] if cpc_bag else "").replace(" ", "")
    is_bm = 1 if (uspc_class == "705" or
                  any(str(c).replace(" ", "").startswith("G06Q") for c in cpc_bag)) else 0

    ent = md.get("entityStatusData") or {}
    cat = ent.get("businessEntityStatusCategory") if isinstance(ent, dict) else str(ent)
    small = 1 if cat in ("Small", "Micro") else 0

    patent_number = md.get("patentNumber")
    gdate = parse_date(md.get("grantDate"))
    granted = 1 if (patent_number or gdate) else 0

    status_text = md.get("applicationStatusDescriptionText") or ""
    status_code = md.get("applicationStatusCode")
    abandoned = 1 if (not granted and "abandon" in status_text.lower()) else 0

    # ---- event log: office-action rounds, RCEs, milestone dates ----
    n_nf = n_f = n_rce = n_restr = 0
    first_oa = allow_d = aband_d = None
    for ev in (rec.get("eventDataBag") or []):
        code = (ev.get("eventCode") or "").strip()
        desc = (ev.get("eventDescriptionText") or "").lower()
        edate = parse_date(ev.get("eventDate"))
        if code == "CTNF":
            n_nf += 1
            if edate and (first_oa is None or edate < first_oa):
                first_oa = edate
        elif code == "CTFR":
            n_f += 1
            if edate and (first_oa is None or edate < first_oa):
                first_oa = edate
        elif code == "CTRS" or "restriction" in desc:
            n_restr += 1
        elif "continued examination" in desc or code.startswith("RCE"):
            n_rce += 1
        if "notice of allowance" in desc and edate:
            allow_d = edate if (allow_d is None or edate < allow_d) else allow_d
        if ("abandon" in desc or code in ("ABN2", "MABN2") or "aband." in desc) and edate:
            aband_d = edate if (aband_d is None or edate < aband_d) else aband_d

    disp = gdate or aband_d or parse_date(md.get("applicationStatusDate"))
    pend = (disp - fdate).days if disp else ""

    return {
        "app_number": rec.get("applicationNumberText") or md.get("applicationNumberText") or "",
        "filing_date": fdate.isoformat(), "filing_year": fdate.year,
        "filing_quarter": quarter(fdate),
        "effective_filing_date": (parse_date(md.get("effectiveFilingDate")) or "").__str__()
            if md.get("effectiveFilingDate") else "",
        "app_type": "Utility",
        "uspc_class": uspc_class, "uspc_subclass": uspc_sub, "uspc_symbol": uspc_symbol,
        "cpc_primary": cpc_primary, "is_business_method": is_bm,
        "entity_category": cat or "", "small_entity": small,
        "art_unit": md.get("groupArtUnitNumber") or "",
        "national_stage": 1 if md.get("nationalStageIndicator") else 0,
        "granted": granted, "grant_date": gdate.isoformat() if gdate else "",
        "patent_number": patent_number or "",
        "abandoned": abandoned, "status_text": status_text, "status_code": status_code,
        "first_oa_date": first_oa.isoformat() if first_oa else "",
        "n_nonfinal": n_nf, "n_final": n_f, "n_office_actions": n_nf + n_f,
        "n_rce": n_rce, "n_restriction": n_restr,
        "allowance_date": allow_d.isoformat() if allow_d else "",
        "abandon_date": aband_d.isoformat() if aband_d else "",
        "disposition_date": disp.isoformat() if disp else "",
        "pendency_days": pend,
    }


# ----------------------------------------------------------- API self-test --
def api_key():
    for v in ("USPTO_API_KEY", "USPTO_ODP_KEY", "X_API_KEY", "ODP_API_KEY"):
        if os.environ.get(v):
            return os.environ[v].strip()
    raise SystemExit("No API key in env (USPTO_API_KEY).")


def api_pull(frm, to, n, key, page=100):
    out, offset = [], 0
    while len(out) < n:
        lim = min(page, n - len(out))
        body = {"filters": [{"name": "applicationMetaData.applicationTypeLabelName",
                             "value": ["Utility"]}],
                "rangeFilters": [{"field": "applicationMetaData.filingDate",
                                  "valueFrom": frm, "valueTo": to}],
                "pagination": {"offset": offset, "limit": lim},
                "sort": [{"field": "applicationMetaData.filingDate", "order": "Asc"}]}
        req = urllib.request.Request(
            API_URL, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "X-API-KEY": key}, method="POST")
        with urllib.request.urlopen(req, timeout=90) as r:
            recs = json.loads(r.read().decode()).get("patentFileWrapperDataBag", [])
        if not recs:
            break
        out.extend(recs); offset += len(recs); time.sleep(0.4)
    return out


def selftest():
    key = api_key()
    print("[selftest] pulling ~150 apps each from 2006 and 2010 via API ...")
    recs = api_pull("2006-01-01", "2006-12-31", 150, key) + \
           api_pull("2010-01-01", "2010-12-31", 150, key)
    rows = [r for r in (parse_record(x) for x in recs) if r]
    with open(SAMPLE, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS); w.writeheader(); w.writerows(rows)
    n = len(rows)
    print(f"[selftest] parsed {n}/{len(recs)} Utility rows -> {SAMPLE}")
    if n:
        g = sum(r["granted"] for r in rows)
        s = sum(r["small_entity"] for r in rows)
        bm = sum(r["is_business_method"] for r in rows)
        oa = sum(r["n_office_actions"] for r in rows) / n
        with_oa = sum(1 for r in rows if r["first_oa_date"])
        print(f"[selftest] granted {100*g/n:.0f}% | small {100*s/n:.0f}% | "
              f"business-method {bm} | mean OA rounds {oa:.2f} | "
              f"first_oa_date present {100*with_oa/n:.0f}%")
        print("[selftest] eyeball the sample CSV: tech class spread, entity, OA counts, dates.")


# --------------------------------------------------------------- bulk pass --
def stream_zip(path, w, frm_y, to_y, counters):
    try:
        import ijson
    except ImportError:
        raise SystemExit("ijson required for bulk streaming: pip install ijson")
    with zipfile.ZipFile(path) as z:
        members = [m for m in z.namelist() if m.lower().endswith(".json")]
        for m in members:
            print(f"   member {m}")
            with z.open(m) as fh:
                for rec in ijson.items(fh, "patentFileWrapperDataBag.item"):
                    counters["seen"] += 1
                    row = parse_record(rec)
                    if not row:
                        continue
                    if not (frm_y <= row["filing_year"] <= to_y):
                        continue
                    w.writerow(row); counters["kept"] += 1
                    if counters["seen"] % 200000 == 0:
                        print(f"      seen {counters['seen']:,}  kept {counters['kept']:,}")


def bulk(bulk_dir, frm_y, to_y):
    os.makedirs(DONE_DIR, exist_ok=True)
    zips = sorted(glob.glob(os.path.join(bulk_dir, "*full-json.zip")) or
                  glob.glob(os.path.join(bulk_dir, "*.zip")))
    if not zips:
        raise SystemExit(f"No *.zip found in {bulk_dir}")
    fresh = not os.path.exists(OUT_CSV)
    counters = {"seen": 0, "kept": 0}
    with open(OUT_CSV, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        if fresh:
            w.writeheader()
        for zp in zips:
            marker = os.path.join(DONE_DIR, os.path.basename(zp) + ".done")
            if os.path.exists(marker):
                print(f"[skip] {os.path.basename(zp)} (already done)"); continue
            print(f"[zip] {os.path.basename(zp)}")
            stream_zip(zp, w, frm_y, to_y, counters)
            fh.flush()
            open(marker, "w").write(dt.datetime.now().isoformat())
    print(f"[done] seen {counters['seen']:,}  kept {counters['kept']:,}  -> {OUT_CSV}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--bulk-dir")
    ap.add_argument("--from-year", type=int, default=FROM_YEAR)
    ap.add_argument("--to-year", type=int, default=TO_YEAR)
    args = ap.parse_args()
    if args.selftest:
        selftest()
    elif args.bulk_dir:
        bulk(args.bulk_dir, args.from_year, args.to_year)
    else:
        ap.error("give --selftest or --bulk-dir")


if __name__ == "__main__":
    main()