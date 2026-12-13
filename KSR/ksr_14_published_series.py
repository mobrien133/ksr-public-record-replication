"""ksr_14_published_series.py

Builds the file of record for the Office's published examining totals.

  Fiscal years 2007 to 2025: read from Table 1 of the FY 2025 Workload Tables, the USPTO's
    own spreadsheet (KSR/published/USPTOFY25WorkloadTables.xlsx, from
    https://www.uspto.gov/sites/default/files/documents/USPTOFY25WorkloadTables.xlsx).
  Fiscal years 2002 to 2006: Table 1 of the FY 2006 Performance and Accountability Report,
    typed in below. These five rows were read from the PDF through a summary tool and are
    checked against an image of the PDF page supplied by the author, 2026-12-11
    (all 25 values match; the report marks FY 2006 as preliminary).

Check: where the earlier transcription of the FY 2011 report overlaps the spreadsheet
(2007 to 2011 allowed, abandoned and disposal totals), the two must agree exactly.
Output: KSR/published/uspto_par_table1.csv
Run from the repository folder:  python KSR\\ksr_14_published_series.py
"""
import csv
import os

import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.join(HERE, "published", "USPTOFY25WorkloadTables.xlsx")
OUT = os.path.join(HERE, "published", "uspto_par_table1.csv")
PAR2006 = {  # year: allowed_total, abandoned_total, disposals_total, allowed_upr, abandoned_upr
    2002: (189191, 90092, 279297, 171814, 88417),
    2003: (205879, 97745, 303635, 188283, 96176),
    2004: (195611, 109295, 304921, 179349, 107824),
    2005: (182254, 116564, 298838, 164093, 115232),
    2006: (186593, 145912, 332535, 165872, 143787),
}
PAR2011 = {  # earlier transcription, kept only as a check on the spreadsheet read
    2007: (195530, 166690, 362227), 2008: (187607, 208610, 396228), 2009: (214523, 272607, 487140),
    2010: (264119, 289419, 553549), 2011: (266580, 267353, 533943),
}


def main():
    ws = openpyxl.load_workbook(XLSX, data_only=True)["Table 1 (Patents)"]
    rows = list(ws.iter_rows(values_only=True))
    hdr = next([(i, int(v)) for i, v in enumerate(r) if isinstance(v, (int, float)) and 1990 < v < 2030]
               for r in rows if sum(isinstance(v, (int, float)) and 1990 < v < 2030 for v in r) > 5)
    got, sec = {}, None
    for r in rows:
        lab = str(r[0]).strip() if r[0] else ""
        if lab.startswith("Patent Application Disposals, Total"):
            got["disp"] = r
        elif lab.startswith("Allowed Patent Applications, Total"):
            got["allowed"], sec = r, "allowed"
        elif lab.startswith("Abandoned, Total"):
            got["aband"], sec = r, "aband"
        elif lab.startswith("Utility, Plant, and Reissue") and sec in ("allowed", "aband"):
            got[sec + "_upr"] = r
            sec = None
    assert set(got) == {"disp", "allowed", "aband", "allowed_upr", "aband_upr"}, sorted(got)
    out = []
    for y, v in sorted(PAR2006.items()):
        out.append([y, v[0], v[1], v[2], v[3], v[4], "FY2006 PAR Table 1 (checked against the page 2026-12-11; FY2006 preliminary)"])
    for i, y in hdr:
        row = [y] + [int(got[k][i]) for k in ("allowed", "aband", "disp", "allowed_upr", "aband_upr")]
        if y in PAR2011:
            assert tuple(row[1:4]) == PAR2011[y], (y, row[1:4], PAR2011[y])
        out.append(row + ["FY2025 Workload Tables, Table 1"])
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fiscal_year", "allowed_total", "abandoned_total", "disposals_total", "allowed_upr", "abandoned_upr", "source"])
        w.writerows(out)
    for r in out:
        print("%d  allowed/disposals %.1f%%   UPR allowed/(allowed+abandoned) %.1f%%" % (r[0], 100 * r[1] / r[3], 100 * r[4] / (r[4] + r[5])))
    print("2007 to 2011 agree with the FY 2011 report transcription: PASS")
    print("wrote " + OUT)


if __name__ == "__main__":
    main()
