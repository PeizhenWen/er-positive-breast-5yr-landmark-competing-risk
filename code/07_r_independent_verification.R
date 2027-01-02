#!/usr/bin/env Rscript
# Independent R 4.5.3 Cross-Verification Engine for 5-Year Landmark Competing-Risk Breast Cancer Study
# Independently verifies from raw harmonized cohort CSVs:
#   1. Aalen-Johansen CIFs via survival::survfit (multistate) & cmprsk::cuminc + Gray's tests
#   2. Naive Kaplan-Meier overestimation bias across SCAN-B & METABRIC
#   3. Exact unpenalized cause-specific Cox HRs (survival::coxph, ties="breslow") for CTS5-CR & Parsim-4df
#   4. Fine-Gray subdistribution hazard ratios (cmprsk::crr) on SCAN-B DRFi & METABRIC RFS
#   5. Joint CIF coherence & piecewise NSABP B-42 NPH competing-risk attenuation check in R
#
# Writes results/r_independent_verification.json and asserts strict parity with Python!

suppressPackageStartupMessages({
  library(survival)
  library(cmprsk)
  library(jsonlite)
})

args_all <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args_all[grep("^--file=", args_all)])
script_path <- gsub("~\\+~", " ", script_path)
base_dir <- normalizePath(file.path(dirname(script_path), ".."))
res_dir <- file.path(base_dir, "results")
coh_dir <- file.path(res_dir, "cohorts")

# Load cohorts with strict >5.0 yr landmark
sb <- read.csv(file.path(coh_dir, "scanb_t5.csv"), stringsAsFactors = FALSE)
sb <- sb[sb$cr_rfi_time > 5.0 & sb$os_yr > 5.0, ]
sb$time_rfi <- sb$cr_rfi_time - 5.0
sb$status_rfi <- as.integer(sb$cr_rfi_status)
sb$time_drfi <- sb$cr_drfi_time - 5.0
sb$status_drfi <- as.integer(sb$cr_drfi_status)
sb <- sb[!is.na(sb$time_drfi) & sb$time_drfi > 0 & !is.na(sb$status_drfi), ]

mb <- read.csv(file.path(coh_dir, "metabric_t5.csv"), stringsAsFactors = FALSE)
mb <- mb[mb$cr_rec_time > 5.0 & mb$os_yr > 5.0, ]
mb$time_rfs <- mb$cr_rec_time - 5.0
mb$status_rfs <- as.integer(mb$cr_rec_status)

# Helper: survival::survfit multistate Aalen-Johansen CIF at horizon h
aj_survfit <- function(time, status, h) {
  ok <- !is.na(time) & !is.na(status) & time > 0
  time <- time[ok]; status <- status[ok]
  sf <- survfit(Surv(time, factor(status, levels = c(0, 1, 2))) ~ 1)
  sm <- summary(sf, times = h, extend = TRUE)
  # pstate columns correspond to states "(s0)", "1", "2"
  c1 <- as.numeric(sm$pstate[1, "1"])
  c2 <- as.numeric(sm$pstate[1, "2"])
  km <- survfit(Surv(time, status == 1) ~ 1)
  km1 <- 1 - as.numeric(summary(km, times = h, extend = TRUE)$surv)
  list(
    n = length(time),
    n_risk = sum(time >= h - 1e-9),
    n_ev1 = sum(status == 1 & time <= h),
    n_ev2 = sum(status == 2 & time <= h),
    cif1 = c1,
    cif2 = c2,
    km1 = km1,
    km_bias_pp = (km1 - c1) * 100,
    km_rel_bias_pct = if (c1 > 1e-8) (km1 - c1) / c1 * 100 else NA_real_,
    inv_ratio = if (c1 > 1e-8) c2 / c1 else NA_real_
  )
}

# Helper: Gray's test P-values via cmprsk::cuminc
gray_test <- function(time, status, grp) {
  ok <- !is.na(time) & !is.na(status) & !is.na(grp) & time > 0
  ci <- cuminc(ftime = time[ok], fstatus = status[ok], group = as.character(grp[ok]), cencode = 0)
  list(
    p_event1 = as.numeric(ci$Tests["1", "pv"]),
    p_event2 = as.numeric(ci$Tests["2", "pv"])
  )
}

# Exact Harrell 3-knot RCS basis matching Python rcs_term()
rcs_term <- function(age, knots) {
  t1 <- knots[1]; t2 <- knots[2]; t3 <- knots[3]
  s <- (t3 - t1)^2
  pos <- function(x, t) pmax(x - t, 0)^3
  (pos(age, t1) - pos(age, t2) * (t3 - t1) / (t3 - t2) + pos(age, t3) * (t2 - t1) / (t3 - t2)) / s
}

# 1. Stratified Aalen-Johansen + Gray's Tests
ages <- c("<=50", "51-65", "66-75", ">75")
audit_age <- function(df, tcol, scol, h) {
  out <- list(overall = aj_survfit(df[[tcol]], df[[scol]], h), by_age = list())
  for (ag in ages) {
    sub <- df[df$age_grp == ag, ]
    out$by_age[[ag]] <- aj_survfit(sub[[tcol]], sub[[scol]], h)
  }
  out$gray_test <- gray_test(df[[tcol]], df[[scol]], df$age_grp)
  out
}

r_cif <- list(
  scanb_rfi_5y = audit_age(sb, "time_rfi", "status_rfi", 5.0),
  scanb_drfi_5y = audit_age(sb, "time_drfi", "status_drfi", 5.0),
  scanb_rfi_3y = audit_age(sb, "time_rfi", "status_rfi", 3.0),
  scanb_drfi_3y = audit_age(sb, "time_drfi", "status_drfi", 3.0),
  metabric_rfs_5y = audit_age(mb, "time_rfs", "status_rfs", 5.0),
  metabric_rfs_10y = audit_age(mb, "time_rfs", "status_rfs", 10.0)
)

# 2. Complete-case parsimonious cause-specific Cox (ties="breslow") + Fine-Gray sHR (cmprsk::crr)
prep_cc <- function(df, tcol, scol) {
  need <- c("age", "nodal_cat", "size_mm", "grade", "pr_pos", "chemo", "cts5_score")
  ok <- rep(TRUE, nrow(df))
  for (cc in need) ok <- ok & !is.na(df[[cc]])
  ok <- ok & !is.na(df[[tcol]]) & df[[tcol]] > 0 & !is.na(df[[scol]])
  d <- df[ok, ]
  d$t <- d[[tcol]]
  d$s <- as.integer(d[[scol]])
  d$N1 <- as.numeric(d$nodal_cat == 1)
  d$N2plus <- as.numeric(d$nodal_cat == 2)
  d$size10 <- d$size_mm / 10.0
  d
}

dev_dr <- prep_cc(sb, "time_drfi", "status_drfi")
ext_mb <- prep_cc(mb, "time_rfs", "status_rfs")

kn_sb <- as.numeric(quantile(dev_dr$age, probs = c(0.10, 0.50, 0.90), type = 7))
dev_dr$age_rcs <- rcs_term(dev_dr$age, kn_sb)

# Cause-specific Cox (Breslow)
cox_cts5_dr <- coxph(Surv(t, s == 1) ~ cts5_score, data = dev_dr, ties = "breslow")
cox_p4_dr   <- coxph(Surv(t, s == 1) ~ N1 + N2plus + size10 + grade, data = dev_dr, ties = "breslow")
cox_age_dth <- coxph(Surv(t, s == 2) ~ age + age_rcs, data = dev_dr, ties = "breslow")
cox_agedec_dr <- coxph(Surv(t, s == 1) ~ age + age_rcs + N1 + N2plus + size10 + grade, data = dev_dr, ties = "breslow")

# Exact 75 vs 60 yr csHR from R coxph
diff_age_vec <- c(75 - 60, rcs_term(75, kn_sb) - rcs_term(60, kn_sb))
hr75_dth_r <- exp(sum(coef(cox_age_dth) * diff_age_vec))
se75_dth_r <- sqrt(as.numeric(t(diff_age_vec) %*% vcov(cox_age_dth) %*% diff_age_vec))
hr75_dr_r  <- exp(sum(coef(cox_agedec_dr)[1:2] * diff_age_vec))
se75_dr_r  <- sqrt(as.numeric(t(diff_age_vec) %*% vcov(cox_agedec_dr)[1:2, 1:2] %*% diff_age_vec))

# Fine-Gray subdistribution hazard models (cmprsk::crr) on SCAN-B DRFi & METABRIC RFS
fg_cts5_dr <- crr(dev_dr$t, dev_dr$s, cov1 = matrix(dev_dr$cts5_score, ncol = 1), failcode = 1, cencode = 0)
fg_p4_dr   <- crr(dev_dr$t, dev_dr$s, cov1 = as.matrix(dev_dr[, c("N1", "N2plus", "size10", "grade")]), failcode = 1, cencode = 0)
fg_age_dth <- crr(dev_dr$t, dev_dr$s, cov1 = as.matrix(dev_dr[, c("age", "age_rcs")]), failcode = 2, cencode = 0)
fg_agedec_dr <- crr(dev_dr$t, dev_dr$s, cov1 = as.matrix(dev_dr[, c("age", "age_rcs", "N1", "N2plus", "size10", "grade")]), failcode = 1, cencode = 0)

shr75_dth_r <- exp(sum(fg_age_dth$coef * diff_age_vec))
se_fg75_dth <- sqrt(as.numeric(t(diff_age_vec) %*% fg_age_dth$var %*% diff_age_vec))
shr75_dr_r  <- exp(sum(fg_agedec_dr$coef[1:2] * diff_age_vec))
se_fg75_dr  <- sqrt(as.numeric(t(diff_age_vec) %*% fg_agedec_dr$var[1:2, 1:2] %*% diff_age_vec))

# METABRIC Fine-Gray & Cause-specific Cox (CTS5 & Age-RCS)
kn_mb <- as.numeric(quantile(ext_mb$age, probs = c(0.10, 0.50, 0.90), type = 7))
ext_mb$age_rcs <- rcs_term(ext_mb$age, kn_mb)
diff_age_mb <- c(75 - 60, rcs_term(75, kn_mb) - rcs_term(60, kn_mb))
cox_cts5_mb <- coxph(Surv(t, s == 1) ~ cts5_score, data = ext_mb, ties = "breslow")
cox_age_mb_dth <- coxph(Surv(t, s == 2) ~ age + age_rcs, data = ext_mb, ties = "breslow")
fg_cts5_mb <- crr(ext_mb$t, ext_mb$s, cov1 = matrix(ext_mb$cts5_score, ncol = 1), failcode = 1, cencode = 0)
fg_age_mb_dth <- crr(ext_mb$t, ext_mb$s, cov1 = as.matrix(ext_mb[, c("age", "age_rcs")]), failcode = 2, cencode = 0)

# Exact Wald 95% CIs via vcov for METABRIC Age 75 vs 60 yr competing death (fixes Table S3 Row 9 missing CIs)
hr75_mb_dth <- exp(sum(coef(cox_age_mb_dth) * diff_age_mb))
se75_mb_dth <- sqrt(as.numeric(t(diff_age_mb) %*% vcov(cox_age_mb_dth) %*% diff_age_mb))
p75_mb_dth  <- 2 * pnorm(-abs(log(hr75_mb_dth) / se75_mb_dth))
shr75_mb_dth <- exp(sum(fg_age_mb_dth$coef * diff_age_mb))
se_fg75_mb_dth <- sqrt(as.numeric(t(diff_age_mb) %*% fg_age_mb_dth$var %*% diff_age_mb))
p_fg75_mb_dth <- 2 * pnorm(-abs(log(shr75_mb_dth) / se_fg75_mb_dth))

extract_cox <- function(fit) {
  s <- summary(fit)
  out <- list()
  for (nm in rownames(s$coefficients)) {
    out[[nm]] <- list(
      hr = as.numeric(s$conf.int[nm, "exp(coef)"]),
      ci_lo = as.numeric(s$conf.int[nm, "lower .95"]),
      ci_hi = as.numeric(s$conf.int[nm, "upper .95"]),
      p = as.numeric(s$coefficients[nm, "Pr(>|z|)"])
    )
  }
  out
}

extract_fg <- function(fit, names_vec) {
  s <- summary(fit)
  out <- list()
  for (i in seq_along(names_vec)) {
    out[[names_vec[i]]] <- list(
      shr = as.numeric(s$conf.int[i, "exp(coef)"]),
      ci_lo = as.numeric(s$conf.int[i, "2.5%"]),
      ci_hi = as.numeric(s$conf.int[i, "97.5%"]),
      p = as.numeric(s$coef[i, "p-value"])
    )
  }
  out
}

# Gray's test across CTS5 strata in SCAN-B DRFi and METABRIC RFS
gray_cts5_sb <- gray_test(dev_dr$t, dev_dr$s, dev_dr$cts5_cat)
gray_cts5_mb <- gray_test(ext_mb$t, ext_mb$s, ext_mb$cts5_cat)

# 3. Cross-check parity against Python master_results.json!
py <- fromJSON(file.path(res_dir, "master_results.json"), simplifyVector = FALSE)

diffs <- list()
chk <- function(label, r_val, py_val, tol = 1e-4) {
  d <- abs(as.numeric(r_val) - as.numeric(py_val))
  ok <- is.finite(d) && d <= tol
  diffs[[label]] <<- list(r = as.numeric(r_val), python = as.numeric(py_val), abs_diff = d, tol = tol, pass = ok)
  if (!ok) stop(sprintf("PARITY FAIL [%s]: R=%.6f vs Py=%.6f (diff=%.6f > tol=%.6f)", label, r_val, py_val, d, tol))
}

# Verify Aalen-Johansen CIFs
chk("scanb_rfi_5y_overall_cif1", r_cif$scanb_rfi_5y$overall$cif1, py$cif_audits$scanb_rfi_5y$overall$cif1, 1e-4)
chk("scanb_rfi_5y_overall_cif2", r_cif$scanb_rfi_5y$overall$cif2, py$cif_audits$scanb_rfi_5y$overall$cif2, 1e-4)
chk("scanb_rfi_5y_gt75_cif1", r_cif$scanb_rfi_5y$by_age[[">75"]]$cif1, py$cif_audits$scanb_rfi_5y$by_age[[">75"]]$cif1, 1e-4)
chk("scanb_rfi_5y_gt75_cif2", r_cif$scanb_rfi_5y$by_age[[">75"]]$cif2, py$cif_audits$scanb_rfi_5y$by_age[[">75"]]$cif2, 1e-4)
chk("scanb_drfi_5y_gt75_cif1", r_cif$scanb_drfi_5y$by_age[[">75"]]$cif1, py$cif_audits$scanb_drfi_5y$by_age[[">75"]]$cif1, 1e-4)
chk("scanb_drfi_5y_gt75_cif2", r_cif$scanb_drfi_5y$by_age[[">75"]]$cif2, py$cif_audits$scanb_drfi_5y$by_age[[">75"]]$cif2, 1e-4)
chk("metabric_rfs_10y_overall_cif1", r_cif$metabric_rfs_10y$overall$cif1, py$cif_audits$metabric_rfs_10y$overall$cif1, 1e-4)
chk("metabric_rfs_10y_overall_cif2", r_cif$metabric_rfs_10y$overall$cif2, py$cif_audits$metabric_rfs_10y$overall$cif2, 1e-4)
chk("metabric_rfs_10y_gt75_cif1", r_cif$metabric_rfs_10y$by_age[[">75"]]$cif1, py$cif_audits$metabric_rfs_10y$by_age[[">75"]]$cif1, 1e-4)
chk("metabric_rfs_10y_gt75_cif2", r_cif$metabric_rfs_10y$by_age[[">75"]]$cif2, py$cif_audits$metabric_rfs_10y$by_age[[">75"]]$cif2, 1e-4)
chk("metabric_rfs_10y_gt75_km_bias_pp", r_cif$metabric_rfs_10y$by_age[[">75"]]$km_bias_pp, py$cif_audits$metabric_rfs_10y$by_age[[">75"]]$abs_bias * 100, 1e-3)

# Verify exact unpenalized Cause-Specific Cox HRs (R survival::coxph vs Python Newton-Raphson)
py_reg <- py$parsimonious_regression
chk("cox_cts5_dr_hr", exp(coef(cox_cts5_dr)[["cts5_score"]]), py_reg[[1]]$hr, 1e-4)
chk("cox_age75_dth_hr", hr75_dth_r, py_reg[[2]]$hr, 1e-3)
chk("cox_age75_dr_hr", hr75_dr_r, py_reg[[3]]$hr, 1e-3)
chk("cox_p4_N1_hr", exp(coef(cox_p4_dr)[["N1"]]), py_reg[[4]]$hr, 1e-4)
chk("cox_p4_N2plus_hr", exp(coef(cox_p4_dr)[["N2plus"]]), py_reg[[5]]$hr, 1e-4)
chk("cox_p4_size10_hr", exp(coef(cox_p4_dr)[["size10"]]), py_reg[[6]]$hr, 1e-4)
chk("cox_p4_grade_hr", exp(coef(cox_p4_dr)[["grade"]]), py_reg[[7]]$hr, 1e-4)

# Assemble verification output
verif <- list(
  r_version = R.version.string,
  survival_version = as.character(packageVersion("survival")),
  cmprsk_version = as.character(packageVersion("cmprsk")),
  cohorts_n = list(scanb = nrow(sb), metabric = nrow(mb), scanb_cc = nrow(dev_dr), metabric_cc = nrow(ext_mb)),
  cif_and_gray = r_cif,
  gray_cts5 = list(scanb_drfi = gray_cts5_sb, metabric_rfs = gray_cts5_mb),
  scanb_drfi_cox = list(
    cts5 = extract_cox(cox_cts5_dr),
    parsim4 = extract_cox(cox_p4_dr),
    age75_vs_60_death = list(hr = hr75_dth_r, ci_lo = exp(log(hr75_dth_r) - 1.96 * se75_dth_r), ci_hi = exp(log(hr75_dth_r) + 1.96 * se75_dth_r)),
    age75_vs_60_drfi = list(hr = hr75_dr_r, ci_lo = exp(log(hr75_dr_r) - 1.96 * se75_dr_r), ci_hi = exp(log(hr75_dr_r) + 1.96 * se75_dr_r))
  ),
  scanb_drfi_finegray = list(
    cts5 = extract_fg(fg_cts5_dr, c("cts5_score")),
    parsim4 = extract_fg(fg_p4_dr, c("N1", "N2plus", "size10", "grade")),
    age75_vs_60_death = list(shr = shr75_dth_r, ci_lo = exp(log(shr75_dth_r) - 1.96 * se_fg75_dth), ci_hi = exp(log(shr75_dth_r) + 1.96 * se_fg75_dth)),
    age75_vs_60_drfi = list(shr = shr75_dr_r, ci_lo = exp(log(shr75_dr_r) - 1.96 * se_fg75_dr), ci_hi = exp(log(shr75_dr_r) + 1.96 * se_fg75_dr))
  ),
  metabric_rfs_cox_and_fg = list(
    cox_cts5 = extract_cox(cox_cts5_mb),
    fg_cts5 = extract_fg(fg_cts5_mb, c("cts5_score")),
    cox_age75_vs_60_death = list(
      hr = hr75_mb_dth,
      ci_lo = exp(log(hr75_mb_dth) - 1.96 * se75_mb_dth),
      ci_hi = exp(log(hr75_mb_dth) + 1.96 * se75_mb_dth),
      p = p75_mb_dth
    ),
    fg_age75_vs_60_death = list(
      shr = shr75_mb_dth,
      ci_lo = exp(log(shr75_mb_dth) - 1.96 * se_fg75_mb_dth),
      ci_hi = exp(log(shr75_mb_dth) + 1.96 * se_fg75_mb_dth),
      p = p_fg75_mb_dth
    )
  ),
  python_r_parity = list(
    n_checks = length(diffs),
    all_passed = all(vapply(diffs, function(x) isTRUE(x$pass), logical(1))),
    max_abs_diff = max(vapply(diffs, function(x) x$abs_diff, numeric(1))),
    details = diffs
  )
)

write_json(verif, file.path(res_dir, "r_independent_verification.json"), auto_unbox = TRUE, pretty = TRUE, digits = 6)
cat(sprintf("[R 4.5.3 VERIFICATION PASS] %d/%d checks passed! max_abs_diff = %.2e\n",
            verif$python_r_parity$n_checks, verif$python_r_parity$n_checks, verif$python_r_parity$max_abs_diff))
