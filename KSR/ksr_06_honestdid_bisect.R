#!/usr/bin/env Rscript
# =====================================================================
# ksr_06_honestdid_bisect.R
# ---------------------------------------------------------------------
# Pass 7 instrument for the KSR paper. For every exported event study it
# reports (a) the breakdown found by bisection and (b) the robust
# confidence interval at Mbar = 1, under the three constructions the paper
# uses: class grouping, art-unit grouping, and the 2005 reference year.
#
# WHY THIS RUN EXISTS
#  ksr_honestdid.R reads the breakdown off the grid {0, 0.5, 1, 1.5, 2} and
#  records the SMALLEST grid value at which the robust set admits zero. The
#  manuscript reports the 2007 duration rung at 1.00 and says it "survives
#  a violation as large as its worst lead". Under that convention 1.00 is
#  the first grid point at which the set ADMITS zero: the file of record
#  has the interval at Mbar = 1 as [-0.0146, +0.1478] under classes. The
#  rung excludes zero at 0.5, so its breakdown lies in (0.5, 1.0] and the
#  grid cannot say where. This script says where, and writes the interval
#  the paper should quote.
#
# LOCKED DESIGN DECISIONS
#  1. Convention: the breakdown is the SMALLEST Mbar at which the robust
#     set first admits zero (Rambachan and Roth 2023), bisected to 0.01.
#     Both bracket ends are recorded; the paper reports hi_admits.
#  2. Restriction: relative magnitudes, alpha 0.05, as ksr_honestdid.R.
#  3. Target "paper": the average of the two post years ksr_honestdid.R
#     targets (2007 and 2008; 2011 and 2012 for the 2010 rung; 2024 and
#     2025 for the 2024 rung). Target "allpost": the average of every post
#     year in the file, run for the local rungs only, as an alternative
#     construction. The two are different estimands and are labelled.
#  4. Status codes, never a fallback zero:
#       value      a bisected breakdown
#       NA         the robust set at Mbar = 0 already includes zero
#       above_cap  still excludes zero at Mbar = 4
#       error      HonestDiD could not evaluate the cell
#  5. Robust interval at Mbar = 1 on a grid centred on zero with half-width
#     |estimate| + 40 standard deviations, doubled up to three times while
#     an end sits on the grid edge (E101_PASS7_RECORD). If the installed
#     HonestDiD takes no grid.lb and grid.ub the default grid is used and
#     the row says grid = "default".
#  6. Validation first. The class-grouping 2007 duration rung
#     (local_decision_mean_log_pendency, target paper) is on record as
#     excluding zero at 0.5 and admitting it at 1.0, with interval
#     [-0.0146, +0.1478] at Mbar = 1. Its bisected breakdown must fall in
#     (0.5, 1.0] and its interval at 1 must match to 0.003, or the script
#     stops. The time that one cell took is printed before the rest run.
#  7. Inputs are read, never written. Folders: KSR, KSR/_artunit,
#     KSR/_ref2005, and KSR/_truncation and KSR/_parts if
#     ksr_05_truncation_probe.py and ksr_09_parts_and_dose.py have been run,
#     and KSR/_datescan for the filing-cohort paths (ksr_08_date_scan.py).
#     Their index is the cohort quarter or half-year bin, not a year; the
#     target is the average over fully exposed cohorts (quarters 0 to 10,
#     bins 9 to 13). Files: ksr_es_<stub>_betahat.csv (event_year, coef, se,
#     period) and ksr_es_<stub>_sigma.csv (no header).
#  8. Resumable: one row is appended per finished cell and finished cells
#     are skipped on a rerun. Ctrl+C is safe.
#  9. THE REFERENCE YEAR IS LOCATED, NOT ASSUMED. HonestDiD assumes the
#     omitted period sits between the last lead and the first post
#     coefficient. The 2005-reference exports (KSR/_ref2005) mark 2003, 2004
#     AND 2006 as "pre" with 2005 omitted, and the 2024 rung marks 2021 and
#     2023 as "pre" with 2022 omitted, so ksr_honestdid.R was given a
#     reference in the middle of the pre-period and read the year after it
#     as the last lead. Here the omitted year is found from the gap in the
#     year sequence; years before it are leads and years after it are post
#     coefficients. Under the 2005 reference that makes the certiorari year
#     2006 a post coefficient, which is what a 2005 base means. Rows where
#     this differs from the file's own period column carry
#     period_relabelled = TRUE. The target years do not change.
#
# USAGE (RStudio, from the repository root):
#   setwd("E:/Github/Dissertation/dissertation"); source("KSR/ksr_06_honestdid_bisect.R")
# OUTPUT (in KSR/): ksr_breakdown_bisect.csv, ksr_breakdown_bisect_evals.csv,
#   ksr_breakdown_bisect_warnings.csv
# ASCII only.
# =====================================================================

suppressMessages(library(HonestDiD))

tol       <- 0.01
cap       <- 4
root      <- "KSR"
out_csv   <- file.path(root, "ksr_breakdown_bisect.csv")
evals_csv <- file.path(root, "ksr_breakdown_bisect_evals.csv")
warn_csv  <- file.path(root, "ksr_breakdown_bisect_warnings.csv")
if (!dir.exists(root)) stop("folder KSR not found: run from the repository root")

folders <- c(class = root, artunit = file.path(root, "_artunit"),
             ref2005 = file.path(root, "_ref2005"),
             truncation = file.path(root, "_truncation"),
             parts = file.path(root, "_parts"),
             datescan = file.path(root, "_datescan"),
             datescanfull = file.path(root, "_datescan_full"))
folders <- folders[dir.exists(folders)]

target_years <- function(stub) {
  # filing-cohort paths from ksr_08_date_scan.py: the fully exposed cohorts
  if (grepl("^cohortq_", stub)) return(0:10)
  if (grepl("^cohorth_", stub)) return(9:13)
  if (grepl("update2010", stub)) return(c(2011, 2012))
  if (grepl("update2024", stub)) return(c(2024, 2025))
  c(2007, 2008)
}

has_grid <- all(c("grid.lb", "grid.ub") %in%
                names(formals(createSensitivityResults_relativeMagnitudes)))
cat(sprintf("HonestDiD %s, tolerance %.2f, cap %g, custom grid supported: %s\n",
            as.character(packageVersion("HonestDiD")), tol, cap, has_grid))

# ---- work list --------------------------------------------------------
work <- data.frame()
for (v in names(folders)) {
  bf <- list.files(folders[[v]], pattern = "^ksr_es_.*_betahat\\.csv$", full.names = TRUE)
  if (length(bf) == 0) next
  stubs <- sub("^ksr_es_", "", sub("_betahat\\.csv$", "", basename(bf)))
  work <- rbind(work, data.frame(variant = v, stub = stubs, bf = bf, target = "paper",
                                 stringsAsFactors = FALSE))
  loc <- grepl("local_", stubs)
  if (any(loc)) work <- rbind(work, data.frame(variant = v, stub = stubs[loc], bf = bf[loc],
                                               target = "allpost", stringsAsFactors = FALSE))
}
is_corner_row <- work$variant == "class" & work$stub == "local_decision_mean_log_pendency" &
                 work$target == "paper"
if (!any(is_corner_row)) stop("validation cell class / local_decision_mean_log_pendency not found")
work <- rbind(work[is_corner_row, ], work[!is_corner_row, ])
cat(sprintf("%d cells in the work list\n\n", nrow(work)))

done <- character(0)
if (file.exists(out_csv)) {
  prev <- read.csv(out_csv, stringsAsFactors = FALSE)
  done <- paste(prev$variant, prev$stub, prev$target, sep = "|")
  cat(sprintf("resuming: %d cells already in %s\n", length(done), out_csv))
}

append_row <- function(row, path) {
  write.table(row, path, sep = ",", row.names = FALSE,
              col.names = !file.exists(path), append = file.exists(path),
              qmethod = "double")
}

warn_log <- character(0)
t_start <- Sys.time()
for (i in seq_len(nrow(work))) {
  v <- work$variant[i]; stub <- work$stub[i]; tg <- work$target[i]
  key <- paste(v, stub, tg, sep = "|")
  is_corner <- (i == 1)
  if (key %in% done && !is_corner) next
  cat(sprintf("[%d/%d] %-10s %-52s %-7s ", i, nrow(work), v, stub, tg)); flush.console()
  t_cell <- Sys.time()

  status <- "value"; lo <- NA; hi <- NA; evals <- 0
  theta <- NA; sdev <- NA; lb1 <- NA; ub1 <- NA; grid_used <- NA; open_edge <- NA
  nPre <- NA; nPost <- NA; lead_max <- NA; ref_year <- NA; relabelled <- NA

  res <- tryCatch({
    sf <- sub("_betahat\\.csv$", "_sigma.csv", work$bf[i])
    if (!file.exists(sf)) stop("no sigma file")
    bd <- read.csv(work$bf[i], stringsAsFactors = FALSE)
    bd_order <- order(bd$event_year)
    if (any(bd_order != seq_len(nrow(bd)))) stop("betahat rows are not in event-year order")
    sigma <- as.matrix(read.csv(sf, header = FALSE)); colnames(sigma) <- NULL
    betahat <- as.numeric(bd$coef)
    # HonestDiD takes the omitted reference to be the period between the last
    # lead and the first post coefficient. Locate the omitted year from the
    # gap in the sequence and split there, whatever the file's period column
    # says (decision 9).
    yrs <- as.integer(bd$event_year)
    ref_year <- setdiff(seq(min(yrs), max(yrs)), yrs)
    if (length(ref_year) != 1) stop("cannot locate exactly one omitted reference year")
    is_pre <- yrs < ref_year
    relabelled <- any((bd$period == "pre") != is_pre)
    nPre  <- sum(is_pre)
    nPost <- sum(!is_pre)
    if (nPre < 1 || nPost < 1 || nrow(sigma) != length(betahat)) stop("shape")
    post_years <- yrs[!is_pre]
    if (tg == "paper") {
      hit <- which(post_years %in% target_years(stub))
      if (length(hit) == 0) stop("target years not in file")
    } else {
      hit <- seq_len(nPost)
    }
    l_vec <- rep(0, nPost); l_vec[hit] <- 1 / length(hit)
    post  <- (nPre + 1):(nPre + nPost)
    theta <- sum(l_vec * betahat[post])
    sdev  <- sqrt(as.numeric(t(l_vec) %*% sigma[post, post] %*% l_vec))
    # largest first difference among the leads, with the reference at zero
    pre_path <- c(betahat[seq_len(nPre)], 0)
    lead_max <- max(abs(diff(pre_path)))

    rm_at <- function(M, wide = FALSE, half = NA) {
      set.seed(20261128)
      withCallingHandlers(
        if (wide && has_grid) createSensitivityResults_relativeMagnitudes(
              betahat = betahat, sigma = sigma, numPrePeriods = nPre,
              numPostPeriods = nPost, l_vec = l_vec, Mbarvec = c(M),
              alpha = 0.05, grid.lb = -half, grid.ub = half)
        else createSensitivityResults_relativeMagnitudes(
              betahat = betahat, sigma = sigma, numPrePeriods = nPre,
              numPostPeriods = nPost, l_vec = l_vec, Mbarvec = c(M), alpha = 0.05),
        warning = function(w) {
          warn_log <<- c(warn_log, conditionMessage(w))
          invokeRestart("muffleWarning")
        })
    }
    admits <- function(M) {
      r <- rm_at(M)
      evals <<- evals + 1
      ans <- !((r$lb[1] > 0) | (r$ub[1] < 0))
      append_row(data.frame(variant = v, stub = stub, target = tg, Mbar = M,
                            lb = r$lb[1], ub = r$ub[1], admits_zero = ans), evals_csv)
      ans
    }

    if (admits(0)) {
      status <- "NA"
    } else {
      lo <- 0; hi <- 0.5
      while (!admits(hi)) {
        lo <- hi; hi <- hi * 2
        if (hi > cap) { status <- "above_cap"; break }
      }
      if (status == "value") {
        while ((hi - lo) > tol) {
          mid <- (lo + hi) / 2
          if (admits(mid)) hi <- mid else lo <- mid
        }
      }
    }

    # robust interval at Mbar = 1 on a grid wide enough to hold both ends
    half <- abs(theta) + 40 * sdev
    tries <- 0; open_edge <- TRUE
    while (open_edge && tries < 4) {
      tries <- tries + 1
      r1 <- rm_at(1, wide = TRUE, half = half)
      lb1 <- r1$lb[1]; ub1 <- r1$ub[1]
      edge <- if (has_grid) half else 20 * sdev
      step <- 2 * edge / 1000
      open_edge <- (lb1 <= -edge + 1.5 * step) || (ub1 >= edge - 1.5 * step)
      if (open_edge && has_grid) half <- half * 2 else if (!has_grid) break
    }
    grid_used <- ifelse(has_grid, "wide", "default")
    "ok"
  }, error = function(e) {
    status <<- paste0("error: ", gsub("[\r\n,]", " ", conditionMessage(e)))
    "err"
  })

  bd2 <- if (status == "value") ceiling(hi * 100 - 1e-9) / 100 else NA
  secs <- as.numeric(difftime(Sys.time(), t_cell, units = "secs"))
  if (status == "value") {
    cat(sprintf("breakdown %.2f (excl %.3f, admits %.3f); at Mbar=1 [%+.4f, %+.4f]\n",
                bd2, lo, hi, lb1, ub1))
  } else if (res == "ok") {
    cat(sprintf("%s; at Mbar=1 [%+.4f, %+.4f]\n", status, lb1, ub1))
  } else cat(status, "\n")

  if (is_corner) {
    ok <- (status == "value") && (hi > 0.5) && (hi <= 1.0 + 1e-9) &&
          (abs(lb1 - (-0.0146)) <= 0.003) && (abs(ub1 - 0.1478) <= 0.003)
    cat(sprintf("VALIDATION (breakdown in (0.5, 1.0]; interval at 1 near [-0.0146, +0.1478]): %s\n",
                ifelse(ok, "PASS", "FAIL")))
    cat(sprintf("that cell took %.0f seconds and %d evaluations; %d cells remain\n\n",
                secs, evals, nrow(work) - 1 - sum(done %in% paste(work$variant, work$stub, work$target, sep = "|"))))
    if (!ok) stop("validation failed; nothing further was run. Report this output.")
    if (key %in% done) next
  }

  append_row(data.frame(
    variant = v, stub = stub, target = tg,
    ref_year = ifelse(length(ref_year) == 1, ref_year, NA), period_relabelled = relabelled,
    nPre = nPre, nPost = nPost,
    theta = round(theta, 5), sd = round(sdev, 5),
    largest_lead_step = round(lead_max, 5),
    status = status, breakdown = bd2,
    lo_excludes = ifelse(is.na(lo), NA, round(lo, 4)),
    hi_admits   = ifelse(is.na(hi) || status != "value", NA, round(hi, 4)),
    lb_Mbar1 = round(lb1, 5), ub_Mbar1 = round(ub1, 5),
    excludes_zero_Mbar1 = ifelse(is.na(lb1), NA, (lb1 > 0) | (ub1 < 0)),
    grid = grid_used, open_at_edge = open_edge,
    evals = evals, seconds = round(secs, 0),
    stringsAsFactors = FALSE), out_csv)
}

if (length(warn_log) > 0) {
  wt <- sort(table(warn_log), decreasing = TRUE)
  write.csv(data.frame(count = as.integer(wt), message = names(wt)), warn_csv, row.names = FALSE)
  cat(sprintf("\n%d warnings (%d distinct) saved to %s\n", length(warn_log), length(wt), warn_csv))
}
mins <- as.numeric(difftime(Sys.time(), t_start, units = "mins"))
cat(sprintf("\nFINISHED in %.0f minutes. Wrote %s\n", mins, out_csv))
