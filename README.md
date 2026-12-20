# Replication files: Processing Lags and Difference-in-Differences in Administrative Data

Michael O'Brien. Code and output files for the article "Processing Lags and
Difference-in-Differences in Administrative Data: Evidence from Patent Examination after
*KSR v. Teleflex*", an earlier version of which was titled "Administrative Timing and the
Identification of Doctrinal Change: Evidence from *KSR v. Teleflex*".

Versions: v1.0.0 and v1.1.0 hold identical files and accompany the earlier version.
v1.2.0 adds the cell files and the two checks of the current version (group-specific
linear trends and inference across the four Technology Centers; Section 4 below), the
`--dump-cells` option of `KSR/ksr_cohort_outcomes.py`, which changes no estimate, and the
current checker. Cite all versions by the concept DOI, https://doi.org/10.5281/zenodo.25141459.

This deposit holds every script that produced a number in the article and its supplement,
and every output file those numbers are read from. It does not hold the application panel
(10,487,446 rows) or the bulk archives it is built from, which are public and too large to
deposit. Section 3 gives the steps that rebuild the panel.

## 1. What can be checked without the data

Four steps need only this deposit and take under a minute each.

```
python submission/checks/build_ksr_empec_online_resource.py
python submission/figures_ksr_empec/build_figures.py
python KSR/ksr_18_simulation.py
python KSR/ksr_22_timing_grid.py
```

The first rebuilds Online Resource 1 from the output files, the second rebuilds Figs. 1 to
6 in the numbering of the current version, the third reruns the simulation of Section 4
of the article, and the fourth recomputes the grid of Section 4.4 and Table S15; neither uses
random numbers. Run with the versions in `requirements.txt`, the text and CSV outputs come back
unchanged; the PNG and PDF figures can differ at the byte level under another version of
matplotlib or its fonts, although their content does not. The builders for the
earlier version, `submission/checks/build_ksr_jlea_supplement.py` and
`submission/figures_ksr_jlea/build_figures.py`, remain; their figure files number the
simulation Figure 6. `submission/checks/build_ksr_empec_word.py` assembles the Word files
from the article's Markdown source and the figures, and runs once that source is added.

`submission/checks/ksr_empec_number_check.py` derives each number in the current version
from the output files and fails if the text and the files disagree. It reads the article's
Markdown source, `submission/KSR_manuscript_EmpEc.md`; `ksr_jlea_number_check.py` does the
same for the earlier version. The article is under review and its text is not in this deposit; the checker is included so that its ledger can be read, and it will run once the published text is added.

## 2. Software

Python 3.13 with numpy, pandas, pyfixest 0.50.1, ijson, openpyxl, and matplotlib
(`requirements.txt`). R with the package HonestDiD 0.2.8 for one script.
`KSR/_records/data_manifest.txt`, if present, records the exact versions and the
checksums of the input files on the machine that produced the outputs.

## 3. Rebuilding the application panel

The source is the Patent File Wrapper bulk data set of the USPTO Open Data Portal
(https://data.uspto.gov). The outputs here were built from three archives whose names
carry the date June 14, 2026:

```
2001-2010-patent-filewrapper-full-json-20260614.zip
2011-2020-patent-filewrapper-full-json-20260614.zip
2021-2026-patent-filewrapper-full-json-20260614.zip
```

The Office reissues these archives, and a later issue can differ in records whose status
changed after that date. Place the three archives in one folder and run, from the `KSR`
folder:

```
python ksr_01_ingest.py --bulk-dir "<folder with the archives>"
```

The script streams each archive and appends to `ksr_app_level.csv` in the current folder.
It marks each finished archive and skips it on a restart. Every later script takes the
path of that file as `--in-csv`.

## 4. The sequence

Run from the root of the deposit. `PANEL` stands for the path of `ksr_app_level.csv`.
Each script that reads the panel runs a self-test first, checks its sample against a
known count before it estimates, and writes only inside the `KSR` folder.

| Step | Command | Writes |
| --- | --- | --- |
| Panel diagnostics and the first-action-clock panel | `python KSR/ksr_02_panel.py --in-csv PANEL` | `KSR/ksr_panel_diagnostics.txt`, panel CSV files |
| Estimates on the first-action clock | `python KSR/ksr_03_estimate.py --in-csv PANEL` (see the note below) | `KSR/ksr_phase3_results.txt`, `KSR/ksr_es_*` |
| Truncation at the start of the record | `python KSR/ksr_05_truncation_probe.py --in-csv PANEL` | `KSR/_truncation` |
| Filing-cohort estimates, both windows, both clusterings | `python KSR/ksr_07_logged_reruns.py --in-csv PANEL` | `KSR/_records/cohort_*.txt`, `pass10_*.txt`, `interval_*.txt`, `lagprobe.txt`, `dosetest.txt` |
| Date scan, trimmed window | `python KSR/ksr_08_date_scan.py --in-csv PANEL`, then again with `--grouping art_unit` | `KSR/_datescan` |
| Date scan, full window | the two commands above with `--lead-from -27` | `KSR/_datescan_full` |
| Parts of pendency | `python KSR/ksr_09_parts_and_dose.py --in-csv PANEL` | `KSR/_parts` |
| Plateau of the date scan | `python KSR/ksr_10_plateau_check.py` | `KSR/_records/plateau_check.txt` |
| Cohort counts | `python KSR/ksr_11_cohort_counts.py --in-csv PANEL`, then again with `--grouping art_unit` | `KSR/_records/cohort_counts_*.txt` |
| Levels by group and Technology Center | `python KSR/ksr_12_levels.py --in-csv PANEL` | `KSR/_records/levels*` |
| Equal declines and lead | `python KSR/ksr_13_catchup_tests.py --in-csv PANEL`, then again with `--grouping art_unit` | `KSR/_records/catchup_tests_*.txt` |
| Published allowance figures | `python KSR/ksr_14_published_series.py` | `KSR/published/uspto_par_table1.csv` |
| Exposure at disposition and fixed horizons | `python KSR/ksr_15_horizon.py --in-csv PANEL`, then again with `--keep-preexam` | `KSR/_records/horizon*.{txt,csv}` |
| Grant rate against exposure at disposition | `python KSR/ksr_16_matched_exposure.py --in-csv PANEL` | `KSR/_records/matched_exposure.*` |
| Simulation | `python KSR/ksr_18_simulation.py` | `KSR/_records/simulation.*` |
| Timing grid (Section 4.4, Table S15) | `python KSR/ksr_22_timing_grid.py` | `KSR/_records/timing_grid.*` |
| Audit of disposition dates | `python KSR/ksr_19_dating_audit.py --in-csv PANEL` | `KSR/_records/dating_audit.*` |
| Breakdown values | in R, from the root: `source("KSR/ksr_06_honestdid_bisect.R")` | `KSR/ksr_breakdown_bisect*.csv` |
| Cell files for the two checks below | `python KSR/ksr_cohort_outcomes.py --in-csv PANEL --grouping uspc_class --dump-cells KSR/_records/cells_uspc_class.csv.gz`, then again with `--grouping art_unit` and `cells_art_unit.csv.gz` | `KSR/_records/cells_*.csv.gz` |
| Linear trend for the exposed group fitted on the leads | `python KSR/ksr_20_cohort_trends.py --cells-class KSR/_records/cells_uspc_class.csv.gz --cells-artunit KSR/_records/cells_art_unit.csv.gz` | `KSR/_records/cohort_trends.*` |
| Inference across the four Technology Centers | `python KSR/ksr_21_center_inference.py --cells-artunit KSR/_records/cells_art_unit.csv.gz` | `KSR/_records/center_inference.*` |
| Supplement, figures | the commands of Section 1 | `submission/` |

Order matters in three places. `ksr_12_levels.py` runs before `ksr_13`, `ksr_15` and
`ksr_16`, which read its output. `ksr_15_horizon.py` runs before `ksr_16` and `ksr_19`.
The two cell files are included, so `ksr_20` and `ksr_21` run without the panel; each
first reproduces the published two-period estimates from the cells and reports nothing
else if it cannot. The R script runs after every script that writes `ksr_es_*_betahat.csv` files, and it
skips rows already present in `ksr_breakdown_bisect.csv`; delete that file to recompute
every value.

Note on `ksr_03_estimate.py`. The output of record, `KSR/ksr_phase3_results.txt`, states
its settings in its third line (treated Technology Centers 3600 and 3700, reference year
2006). The folders `KSR/_artunit` and `KSR/_ref2005` hold the same estimates under
art-unit clustering and with 2005 as the reference year. The article's main estimates are
on the filing-cohort clock and come from `ksr_07_logged_reruns.py`, whose records carry
the full command line, the software versions, and the exit status of each run.

`ksr_07_logged_reruns.py` calls `KSR/ksr_cohort_outcomes.py`,
`KSR/ksr_pendency_interval.py`, and three scripts in `submission/Archive`.
`KSR/published/USPTOFY25WorkloadTables.xlsx` is the Office's fiscal year 2025 workload
table file, read by `ksr_14_published_series.py`; fiscal years 2002 to 2006 in
`uspto_par_table1.csv` were typed from Table 1 of the Office's fiscal year 2006
Performance and Accountability Report.

## 5. Which file supports which number

Table 3 of the article lists each check, its script, and its output. Online Resource 1
(`submission/KSR_EmpEc_OnlineResource1.md`) names the source file under each of its tables. The
checker's ledger pairs each sentence of the article that carries a number with the file
and the expression that produce it.

## 6. License and citation

Code is under the MIT License (`LICENSE`). The USPTO data are in the public domain. To
cite the deposit, use the Zenodo record for this repository.
