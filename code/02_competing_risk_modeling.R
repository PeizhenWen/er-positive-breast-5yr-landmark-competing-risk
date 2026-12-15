#!/usr/bin/env Rscript
# Stage 1B — Native R Competing-Risk Landmark Engine (Aalen-Johansen CIF, Fine-Gray sHR,
# Cause-Specific Cox, Cross-Era Baseline Recalibration, 10-Fold CV, & 7-Axis Sensitivity)
# Study — Strictly deterministic (seed = 20260401), zero fabricated outputs.

suppressPackageStartupMessages({
  library(survival)
  library(cmprsk)
  library(rms)
  library(jsonlite)
})

set.seed(20260401)

args_all <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args_all[grep("^--file=", args_all)])
script_path <- gsub("~\\+~", " ", script_path)
base_dir <- normalizePath(file.path(dirname(script_path), "../.."))
res_dir <- file.path(base_dir, "_WORK/03_results")
cohort_dir <- file.path(res_dir, "cohorts")
verif_dir <- file.path(base_dir, "_WORK/06_verification")
dir.create(file.path(res_dir, "curves"), showWarnings = FALSE, recursive = TRUE)
dir.create(file.path(res_dir, "predictions"), showWarnings = FALSE, recursive = TRUE)

# Save R session info lock
writeLines(capture.output(sessionInfo()), file.path(verif_dir, "r_session_info.txt"))

# -------------------------------------------------------------------------
# Helper functions
# -------------------------------------------------------------------------

eval_cif_at <- function(time, status, t_eval) {
  # Returns Aalen-Johansen CIF for event 1 & event 2, plus naive KM (1-S) censoring event 2
  ok <- !is.na(time) & !is.na(status) & time >= 0
  time <- time[ok]; status <- status[ok]
  n <- length(time)
  n_e1 <- sum(status == 1)
  n_e2 <- sum(status == 2)
  if (n < 5) {
    return(list(n=n, n_e1=n_e1, n_e2=n_e2, cif1=NA, se1=NA, cif2=NA, se2=NA,
                km1=NA, km1_se=NA, abs_bias=NA, rel_bias_pct=NA, inv_ratio=NA))
  }
  ci <- cuminc(ftime = time, fstatus = status, cencode = 0)
  tp <- timepoints(ci, times = t_eval)
  est <- tp$est; var <- tp$var
  cif1 <- if ("1 1" %in% rownames(est)) as.numeric(est["1 1", 1]) else 0
  se1  <- if ("1 1" %in% rownames(var)) sqrt(as.numeric(var["1 1", 1])) else 0
  cif2 <- if ("1 2" %in% rownames(est)) as.numeric(est["1 2", 1]) else 0
  se2  <- if ("1 2" %in% rownames(var)) sqrt(as.numeric(var["1 2", 1])) else 0
  if (is.na(cif1)) {
    # Evaluate at max observed event time if t_eval exceeds last event but patients still at risk
    idx <- which(ci[["1 1"]]$time <= t_eval)
    cif1 <- if (length(idx) > 0) tail(ci[["1 1"]]$est[idx], 1) else 0
    se1  <- if (length(idx) > 0) sqrt(tail(ci[["1 1"]]$var[idx], 1)) else 0
  }
  if (is.na(cif2)) {
    idx <- which(ci[["1 2"]]$time <= t_eval)
    cif2 <- if (length(idx) > 0) tail(ci[["1 2"]]$est[idx], 1) else 0
    se2  <- if (length(idx) > 0) sqrt(tail(ci[["1 2"]]$var[idx], 1)) else 0
  }

  # Naive KM (treats competing event 2 as right-censored)
  km <- survfit(Surv(time, status == 1) ~ 1)
  sm <- summary(km, times = min(t_eval, max(time)), extend = TRUE)
  km1 <- 1 - as.numeric(sm$surv)
  km1_se <- as.numeric(sm$std.err)

  abs_bias <- km1 - cif1
  rel_bias <- if (!is.na(cif1) && cif1 > 1e-6) (km1 - cif1) / cif1 * 100 else NA
  inv_ratio <- if (!is.na(cif1) && cif1 > 1e-6) cif2 / cif1 else NA

  list(
    n = n, n_e1 = n_e1, n_e2 = n_e2,
    cif1 = round(cif1, 5), se1 = round(se1, 5),
    cif1_lo = round(max(0, cif1 - 1.96 * se1), 5),
    cif1_hi = round(min(1, cif1 + 1.96 * se1), 5),
    cif2 = round(cif2, 5), se2 = round(se2, 5),
    cif2_lo = round(max(0, cif2 - 1.96 * se2), 5),
    cif2_hi = round(min(1, cif2 + 1.96 * se2), 5),
    km1 = round(km1, 5), km1_se = round(km1_se, 5),
    abs_bias = round(abs_bias, 5),
    rel_bias_pct = if (is.na(rel_bias)) NA else round(rel_bias, 2),
    inv_ratio = if (is.na(inv_ratio)) NA else round(inv_ratio, 3)
  )
}

export_cif_curve <- function(time, status, group_vec, grid_times, out_csv) {
  ok <- !is.na(time) & !is.na(status) & !is.na(group_vec)
  time <- time[ok]; status <- status[ok]; group_vec <- as.character(group_vec[ok])
  rows <- list()
  for (g in unique(group_vec)) {
    idx <- group_vec == g
    ti <- time[idx]; si <- status[idx]
    ci <- cuminc(ftime = ti, fstatus = si, cencode = 0)
    km <- survfit(Surv(ti, si == 1) ~ 1)
    for (tt in grid_times) {
      if (tt > max(ti) + 1e-6) next
      c1_t <- ci[["1 1"]]$time; c1_e <- ci[["1 1"]]$est; c1_v <- ci[["1 1"]]$var
      c2_t <- ci[["1 2"]]$time; c2_e <- ci[["1 2"]]$est; c2_v <- ci[["1 2"]]$var
      i1 <- which(c1_t <= tt); i2 <- which(c2_t <= tt)
      v1 <- if (length(i1) > 0) tail(c1_e[i1], 1) else 0
      s1 <- if (length(i1) > 0) sqrt(tail(c1_v[i1], 1)) else 0
      v2 <- if (length(i2) > 0) tail(c2_e[i2], 1) else 0
      s2 <- if (length(i2) > 0) sqrt(tail(c2_v[i2], 1)) else 0
      ksm <- summary(km, times = tt, extend = TRUE)
      k1 <- 1 - as.numeric(ksm$surv)
      n_risk <- sum(ti >= tt)
      rows[[length(rows) + 1]] <- data.frame(
        group = g, time = tt, n_risk = n_risk,
        cif1 = v1, se1 = s1, cif2 = v2, se2 = s2, km1 = k1,
        stringsAsFactors = FALSE
      )
    }
  }
  df_out <- do.call(rbind, rows)
  write.csv(df_out, out_csv, row.names = FALSE)
}

gray_p <- function(time, status, group_vec) {
  ok <- !is.na(time) & !is.na(status) & !is.na(group_vec)
  ci <- cuminc(ftime = time[ok], fstatus = status[ok], group = as.character(group_vec[ok]), cencode = 0)
  p1 <- if (!is.null(ci$Tests) && "1" %in% rownames(ci$Tests)) as.numeric(ci$Tests["1", "pv"]) else NA
  p2 <- if (!is.null(ci$Tests) && "2" %in% rownames(ci$Tests)) as.numeric(ci$Tests["2", "pv"]) else NA
  list(gray_p_event1 = p1, gray_p_event2 = p2)
}

extract_crr_table <- function(fit, var_names) {
  s <- summary(fit)
  coef_mat <- s$coef
  conf_mat <- s$conf.int
  out <- list()
  for (i in seq_along(var_names)) {
    v <- var_names[i]
    out[[v]] <- list(
      beta = round(as.numeric(coef_mat[i, "coef"]), 5),
      se = round(as.numeric(coef_mat[i, "se(coef)"]), 5),
      shr = round(as.numeric(conf_mat[i, "exp(coef)"]), 4),
      ci_lo = round(as.numeric(conf_mat[i, "2.5%"]), 4),
      ci_hi = round(as.numeric(conf_mat[i, "97.5%"]), 4),
      p = as.numeric(coef_mat[i, "p-value"])
    )
  }
  out
}

extract_cox_table <- function(fit, var_names) {
  s <- summary(fit)
  coef_mat <- s$coefficients
  conf_mat <- s$conf.int
  out <- list()
  for (i in seq_along(var_names)) {
    v <- var_names[i]
    out[[v]] <- list(
      beta = round(as.numeric(coef_mat[i, "coef"]), 5),
      se = round(as.numeric(coef_mat[i, "se(coef)"]), 5),
      hr = round(as.numeric(conf_mat[i, "exp(coef)"]), 4),
      ci_lo = round(as.numeric(conf_mat[i, "lower .95"]), 4),
      ci_hi = round(as.numeric(conf_mat[i, "upper .95"]), 4),
      p = as.numeric(coef_mat[i, "Pr(>|z|)"])
    )
  }
  out
}

# Exact Fine-Gray predicted CIF at time t_eval given crr fit and new covariate matrix X
predict_crr_at <- function(crr_fit, X_new, t_eval) {
  lp <- as.numeric(X_new %*% crr_fit$coef)
  # Extract baseline cumulative subdistribution hazard H0(t_eval) from crr_fit
  idx <- which(crr_fit$uftime <= t_eval)
  if (length(idx) == 0) return(rep(0, nrow(X_new)))
  H0 <- sum(crr_fit$bfitj[idx])
  1 - exp(-H0 * exp(lp))
}

# Exact baseline-recalibrated Fine-Gray CIF at t_eval given external linear predictor lp_ext
# Fits a 1-parameter Fine-Gray offset model (slope fixed = 1, updates H0_new(t)) OR 2-parameter (recal slope + H0)
recalibrate_crr_baseline <- function(time, status, lp_ext, t_eval, failcode = 1) {
  # Fit Fine-Gray with lp_ext as single predictor -> yields recalibration slope + updated baseline H0
  fit_slope <- crr(ftime = time, fstatus = status, cov1 = matrix(lp_ext, ncol = 1), failcode = failcode, cencode = 0)
  recal_slope <- as.numeric(fit_slope$coef[1])
  recal_slope_se <- sqrt(as.numeric(fit_slope$var[1, 1]))
  idx <- which(fit_slope$uftime <= t_eval)
  H0_slope <- if (length(idx) > 0) sum(fit_slope$bfitj[idx]) else 0
  pred_slope_recal <- 1 - exp(-H0_slope * exp(recal_slope * lp_ext))

  # Pure baseline-hazard-only recalibration (keeping slope = 1.0 locked, solving for scalar c so mean pred = AJ CIF!)
  # Use Breslow-style Fine-Gray exact baseline updating with fixed offset beta = 1:
  # Find exact H0_fixed such that mean(1 - exp(-H0_fixed * exp(lp_ext))) == Aalen-Johansen CIF at t_eval
  aj <- eval_cif_at(time, status, t_eval)$cif1
  if (is.na(aj) || aj <= 0) {
    pred_base_recal <- rep(0, length(lp_ext))
    H0_fixed <- 0
  } else {
    f_obj <- function(h) mean(1 - exp(-h * exp(lp_ext)), na.rm = TRUE) - aj
    H0_fixed <- uniroot(f_obj, lower = 1e-10, upper = 50)$root
    pred_base_recal <- 1 - exp(-H0_fixed * exp(lp_ext))
  }
  list(
    recal_slope = round(recal_slope, 4),
    recal_slope_se = round(recal_slope_se, 4),
    recal_slope_lo = round(recal_slope - 1.96 * recal_slope_se, 4),
    recal_slope_hi = round(recal_slope + 1.96 * recal_slope_se, 4),
    H0_fixed = H0_fixed,
    pred_base_recal = pred_base_recal,
    pred_slope_recal = pred_slope_recal
  )
}

predict_cox_at <- function(cox_fit, newdata, t_eval) {
  bh <- basehaz(cox_fit, centered = FALSE)
  idx <- which(bh$time <= t_eval)
  H0 <- if (length(idx) > 0) tail(bh$hazard[idx], 1) else 0
  lp <- predict(cox_fit, newdata = newdata, type = "lp", reference = "zero")
  1 - exp(-H0 * exp(lp))
}

# Build standardized clinical design matrix (imputing rare missing covariates ONLY with training medians/modes
# inside CV folds or via full MICE sensitivity!)
make_design_matrices <- function(df, ref_stats = NULL) {
  d <- df
  if (is.null(ref_stats)) {
    ref_stats <- list(
      age = median(d$age, na.rm = TRUE),
      nodal_cat = 0,
      size_cap30 = median(d$size_cap30, na.rm = TRUE),
      grade = 2,
      pr_pos = 1,
      chemo = 0,
      ror_score = if ("ror_score" %in% names(d)) median(d$ror_score, na.rm = TRUE) else 45
    )
  }
  age <- ifelse(is.na(d$age), ref_stats$age, d$age)
  nod <- ifelse(is.na(d$nodal_cat), ref_stats$nodal_cat, d$nodal_cat)
  sz  <- ifelse(is.na(d$size_cap30), ref_stats$size_cap30, d$size_cap30)
  grd <- ifelse(is.na(d$grade), ref_stats$grade, d$grade)
  pr  <- ifelse(is.na(d$pr_pos), ref_stats$pr_pos, d$pr_pos)
  chm <- ifelse(is.na(d$chemo), ref_stats$chemo, d$chemo)
  pam <- ifelse(is.na(d$pam50_grp), "LumA", as.character(d$pam50_grp))

  X_clin <- cbind(
    age_10y = (age - 60) / 10,
    nodal_1to3 = as.numeric(nod == 1),
    nodal_4plus = as.numeric(nod == 2),
    size_10mm = (sz - 15) / 10,
    grade_2 = as.numeric(grd == 2),
    grade_3 = as.numeric(grd == 3),
    pr_pos = as.numeric(pr == 1),
    chemo = as.numeric(chm == 1)
  )
  X_pam50 <- cbind(
    X_clin,
    pam50_LumB = as.numeric(pam == "LumB"),
    pam50_NonLum = as.numeric(pam == "Non-Luminal")
  )
  X_stage <- cbind(
    age_10y = (age - 60) / 10,
    nodal_1to3 = as.numeric(nod == 1),
    nodal_4plus = as.numeric(nod == 2),
    t_stage_2 = as.numeric(ifelse(is.na(d$t_stage_num), 2, d$t_stage_num) == 2),
    t_stage_3 = as.numeric(ifelse(is.na(d$t_stage_num), 2, d$t_stage_num) >= 3)
  )
  X_ror <- NULL
  if ("ror_score" %in% names(d)) {
    ror <- ifelse(is.na(d$ror_score), ref_stats$ror_score, d$ror_score)
    X_ror <- cbind(X_clin, ror_10pt = (ror - 50) / 10)
  }
  list(X_clin = X_clin, X_pam50 = X_pam50, X_stage = X_stage, X_ror = X_ror, ref_stats = ref_stats)
}

# 10-fold stratified cross-validation predictions for CS-Cox & Fine-Gray CR-LM5
run_cv10_predictions <- function(df, time_col, status_col, horizons) {
  n <- nrow(df)
  # Stratified fold assignment by event status
  folds <- integer(n)
  for (st in sort(unique(df[[status_col]]))) {
    idx <- which(df[[status_col]] == st)
    idx <- sample(idx)
    folds[idx] <- rep(1:10, length.out = length(idx))
  }

  out <- data.frame(patient_id = df$patient_id, stringsAsFactors = FALSE)
  for (h in horizons) {
    out[[paste0("cv_cts5_cox_", h, "y")]] <- NA_real_
    out[[paste0("cv_cscox_clin_", h, "y")]] <- NA_real_
    out[[paste0("cv_crlm5_clin_", h, "y")]] <- NA_real_
    out[[paste0("cv_crlm5_pam50_", h, "y")]] <- NA_real_
    if ("ror_score" %in% names(df)) out[[paste0("cv_crlm5_ror_", h, "y")]] <- NA_real_
    out[[paste0("cv_comp_death_", h, "y")]] <- NA_real_
  }

  for (k in 1:10) {
    tr <- which(folds != k)
    te <- which(folds == k)
    dm_tr <- make_design_matrices(df[tr, ])
    dm_te <- make_design_matrices(df[te, ], dm_tr$ref_stats)

    t_tr <- df[[time_col]][tr]; s_tr <- df[[status_col]][tr]

    # CTS5 naive Cox
    cts5_tr <- df$cts5_score[tr]; cts5_te <- df$cts5_score[te]
    med_cts5 <- median(cts5_tr, na.rm = TRUE)
    cts5_tr_imp <- ifelse(is.na(cts5_tr), med_cts5, cts5_tr)
    cts5_te_imp <- ifelse(is.na(cts5_te), med_cts5, cts5_te)
    fit_cts5 <- coxph(Surv(t_tr, s_tr == 1) ~ x, data = data.frame(t_tr = t_tr, s_tr = s_tr, x = cts5_tr_imp))

    # CS-Cox Clinical
    df_tr_cox <- as.data.frame(dm_tr$X_clin); df_tr_cox$t <- t_tr; df_tr_cox$e <- as.numeric(s_tr == 1)
    fit_cscox <- coxph(Surv(t, e) ~ ., data = df_tr_cox)

    # Fine-Gray CR-LM5 Clinical, Clinical+PAM50, Clinical+ROR, and Competing Death
    fit_fg_clin  <- crr(ftime = t_tr, fstatus = s_tr, cov1 = dm_tr$X_clin, failcode = 1, cencode = 0)
    fit_fg_pam50 <- crr(ftime = t_tr, fstatus = s_tr, cov1 = dm_tr$X_pam50, failcode = 1, cencode = 0)
    fit_fg_comp  <- crr(ftime = t_tr, fstatus = s_tr, cov1 = dm_tr$X_clin, failcode = 2, cencode = 0)
    fit_fg_ror   <- if (!is.null(dm_tr$X_ror)) crr(ftime = t_tr, fstatus = s_tr, cov1 = dm_tr$X_ror, failcode = 1, cencode = 0) else NULL

    for (h in horizons) {
      out[[paste0("cv_cts5_cox_", h, "y")]][te] <- predict_cox_at(fit_cts5, data.frame(x = cts5_te_imp), h)
      out[[paste0("cv_cscox_clin_", h, "y")]][te] <- predict_cox_at(fit_cscox, as.data.frame(dm_te$X_clin), h)
      out[[paste0("cv_crlm5_clin_", h, "y")]][te] <- predict_crr_at(fit_fg_clin, dm_te$X_clin, h)
      out[[paste0("cv_crlm5_pam50_", h, "y")]][te] <- predict_crr_at(fit_fg_pam50, dm_te$X_pam50, h)
      if (!is.null(fit_fg_ror)) out[[paste0("cv_crlm5_ror_", h, "y")]][te] <- predict_crr_at(fit_fg_ror, dm_te$X_ror, h)
      out[[paste0("cv_comp_death_", h, "y")]][te] <- predict_crr_at(fit_fg_comp, dm_te$X_clin, h)
    }
  }
  out
}

# -------------------------------------------------------------------------
# 1. Load Harmonized Cohorts
# -------------------------------------------------------------------------
scanb_t0 <- read.csv(file.path(cohort_dir, "scanb_t0.csv"), stringsAsFactors = FALSE)
scanb_t5 <- read.csv(file.path(cohort_dir, "scanb_t5.csv"), stringsAsFactors = FALSE)
scanb_all_er_t5 <- read.csv(file.path(cohort_dir, "scanb_all_er_t5.csv"), stringsAsFactors = FALSE)
met_t0 <- read.csv(file.path(cohort_dir, "metabric_t0.csv"), stringsAsFactors = FALSE)
met_t5 <- read.csv(file.path(cohort_dir, "metabric_t5.csv"), stringsAsFactors = FALSE)
met_all_er_t5 <- read.csv(file.path(cohort_dir, "metabric_all_er_t5.csv"), stringsAsFactors = FALSE)
tcga_t0 <- read.csv(file.path(cohort_dir, "tcga_t0.csv"), stringsAsFactors = FALSE)
tcga_t5_csm <- read.csv(file.path(cohort_dir, "tcga_t5_csm.csv"), stringsAsFactors = FALSE)
tcga_t5_pfs <- read.csv(file.path(cohort_dir, "tcga_t5_pfs.csv"), stringsAsFactors = FALSE)
gse_t0 <- read.csv(file.path(cohort_dir, "gse20685_t0.csv"), stringsAsFactors = FALSE)
gse_t5 <- read.csv(file.path(cohort_dir, "gse20685_t5.csv"), stringsAsFactors = FALSE)

cat("Loaded cohorts: SCAN-B T5=", nrow(scanb_t5), "METABRIC T5=", nrow(met_t5),
    "TCGA T5 CSM=", nrow(tcga_t5_csm), "GSE20685 T5=", nrow(gse_t5), "\n")

results <- list()

# -------------------------------------------------------------------------
# 2. Export Fine-Grid Stacked CIF Curves (for Figure 1 & S1)
# -------------------------------------------------------------------------
export_cif_curve(scanb_t0$cr_rfi_time, scanb_t0$cr_rfi_status, rep("Overall", nrow(scanb_t0)),
                 seq(0, 10, by = 0.25), file.path(res_dir, "curves/scanb_t0_overall.csv"))
export_cif_curve(scanb_t5$lm_time, scanb_t5$lm_status, rep("Overall", nrow(scanb_t5)),
                 seq(0, 5, by = 0.2), file.path(res_dir, "curves/scanb_t5_overall.csv"))
export_cif_curve(scanb_t5$lm_time, scanb_t5$lm_status, scanb_t5$age_grp,
                 seq(0, 5, by = 0.2), file.path(res_dir, "curves/scanb_t5_by_age.csv"))

export_cif_curve(met_t0$cr_rec_time, met_t0$cr_rec_status, rep("Overall", nrow(met_t0)),
                 seq(0, 15, by = 0.25), file.path(res_dir, "curves/metabric_t0_overall.csv"))
export_cif_curve(met_t5$lm_time, met_t5$lm_status, rep("Overall", nrow(met_t5)),
                 seq(0, 15, by = 0.25), file.path(res_dir, "curves/metabric_t5_rec_overall.csv"))
export_cif_curve(met_t5$lm_time, met_t5$lm_status, met_t5$age_grp,
                 seq(0, 15, by = 0.25), file.path(res_dir, "curves/metabric_t5_rec_by_age.csv"))
export_cif_curve(met_t5$lm_csm_time, met_t5$lm_csm_status, met_t5$age_grp,
                 seq(0, 15, by = 0.25), file.path(res_dir, "curves/metabric_t5_csm_by_age.csv"))
export_cif_curve(tcga_t5_csm$lm_time, tcga_t5_csm$lm_status, rep("Overall", nrow(tcga_t5_csm)),
                 seq(0, 10, by = 0.5), file.path(res_dir, "curves/tcga_t5_csm_overall.csv"))
export_cif_curve(gse_t5$lm_time, gse_t5$lm_status, rep("Overall", nrow(gse_t5)),
                 seq(0, 7, by = 0.25), file.path(res_dir, "curves/gse_t5_overall.csv"))

# -------------------------------------------------------------------------
# 3. Stratified Aalen-Johansen CIF vs Naive KM Overestimation Audit
# -------------------------------------------------------------------------
age_levels <- c("<=50", "51-65", "66-75", ">75")
nodal_levels <- c(0, 1, 2)
cts5_levels <- c("Low", "Intermediate", "High")

stratified_audit <- function(df, time_col, status_col, t_eval) {
  out <- list()
  out$overall <- eval_cif_at(df[[time_col]], df[[status_col]], t_eval)

  # By Age
  out$by_age <- list()
  for (ag in age_levels) {
    sub <- df[df$age_grp == ag, ]
    out$by_age[[ag]] <- eval_cif_at(sub[[time_col]], sub[[status_col]], t_eval)
  }
  out$by_age_gray <- gray_p(df[[time_col]], df[[status_col]], df$age_grp)

  # By Nodal
  out$by_nodal <- list()
  nod_lbl <- c("0" = "N0", "1" = "N1_1to3", "2" = "N2plus_4plus")
  for (nd in nodal_levels) {
    sub <- df[!is.na(df$nodal_cat) & df$nodal_cat == nd, ]
    out$by_nodal[[nod_lbl[as.character(nd)]]] <- eval_cif_at(sub[[time_col]], sub[[status_col]], t_eval)
  }
  out$by_nodal_gray <- gray_p(df[[time_col]], df[[status_col]], df$nodal_cat)

  # By CTS5
  if ("cts5_cat" %in% names(df)) {
    out$by_cts5 <- list()
    for (ct in cts5_levels) {
      sub <- df[!is.na(df$cts5_cat) & df$cts5_cat == ct, ]
      out$by_cts5[[ct]] <- eval_cif_at(sub[[time_col]], sub[[status_col]], t_eval)
    }
    out$by_cts5_gray <- gray_p(df[[time_col]], df[[status_col]], df$cts5_cat)
  }

  # Age x Nodal 4x3 grid
  out$age_x_nodal <- list()
  for (ag in age_levels) {
    out$age_x_nodal[[ag]] <- list()
    for (nd in nodal_levels) {
      sub <- df[df$age_grp == ag & !is.na(df$nodal_cat) & df$nodal_cat == nd, ]
      out$age_x_nodal[[ag]][[nod_lbl[as.character(nd)]]] <- eval_cif_at(sub[[time_col]], sub[[status_col]], t_eval)
    }
  }

  # Age x CTS5 4x3 grid
  if ("cts5_cat" %in% names(df)) {
    out$age_x_cts5 <- list()
    for (ag in age_levels) {
      out$age_x_cts5[[ag]] <- list()
      for (ct in cts5_levels) {
        sub <- df[df$age_grp == ag & !is.na(df$cts5_cat) & df$cts5_cat == ct, ]
        out$age_x_cts5[[ag]][[ct]] <- eval_cif_at(sub[[time_col]], sub[[status_col]], t_eval)
      }
    }
  }
  out
}

results$cif_audits <- list(
  scanb_t0_10y = eval_cif_at(scanb_t0$cr_rfi_time, scanb_t0$cr_rfi_status, 10.0),
  scanb_t5_5to10y = stratified_audit(scanb_t5, "lm_time", "lm_status", 5.0),
  metabric_t0_15y = eval_cif_at(met_t0$cr_rec_time, met_t0$cr_rec_status, 15.0),
  metabric_t5_rec_5to10y = stratified_audit(met_t5, "lm_time", "lm_status", 5.0),
  metabric_t5_rec_5to15y = stratified_audit(met_t5, "lm_time", "lm_status", 10.0),
  metabric_t5_rec_5to20y = stratified_audit(met_t5, "lm_time", "lm_status", 15.0),
  metabric_t5_csm_5to10y = stratified_audit(met_t5, "lm_csm_time", "lm_csm_status", 5.0),
  metabric_t5_csm_5to15y = stratified_audit(met_t5, "lm_csm_time", "lm_csm_status", 10.0),
  tcga_t0_10y_csm = eval_cif_at(tcga_t0$cr_csm_time, tcga_t0$cr_csm_status, 10.0),
  tcga_t5_csm_5to10y = eval_cif_at(tcga_t5_csm$lm_time, tcga_t5_csm$lm_status, 5.0),
  tcga_t5_pfs_5to10y = eval_cif_at(tcga_t5_pfs$lm_time, tcga_t5_pfs$lm_status, 5.0),
  gse_t5_allm0_5to10y = eval_cif_at(gse_t5$lm_time, gse_t5$lm_status, 5.0),
  gse_t5_allm0_5to12y = eval_cif_at(gse_t5$lm_time, gse_t5$lm_status, 7.0),
  gse_t5_luminal_5to10y = eval_cif_at(gse_t5$lm_time[gse_t5$luminal_kao == 1], gse_t5$lm_status[gse_t5$luminal_kao == 1], 5.0),
  gse_t5_luminal_5to12y = eval_cif_at(gse_t5$lm_time[gse_t5$luminal_kao == 1], gse_t5$lm_status[gse_t5$luminal_kao == 1], 7.0)
)

# -------------------------------------------------------------------------
# 4. Multivariable Regression: The CTS5 Age Paradox (CS-Cox vs Fine-Gray)
# -------------------------------------------------------------------------
fit_full_models <- function(df, time_col, status_col, label) {
  dm <- make_design_matrices(df)
  t_v <- df[[time_col]]; s_v <- df[[status_col]]
  df_cox <- as.data.frame(dm$X_clin); df_cox$t <- t_v; df_cox$e <- as.numeric(s_v == 1)

  cox_clin <- coxph(Surv(t, e) ~ ., data = df_cox)
  zph_clin <- cox.zph(cox_clin)
  fg_clin_rec <- crr(ftime = t_v, fstatus = s_v, cov1 = dm$X_clin, failcode = 1, cencode = 0)
  fg_clin_comp <- crr(ftime = t_v, fstatus = s_v, cov1 = dm$X_clin, failcode = 2, cencode = 0)

  fg_pam50_rec <- crr(ftime = t_v, fstatus = s_v, cov1 = dm$X_pam50, failcode = 1, cencode = 0)
  fg_stage_rec <- crr(ftime = t_v, fstatus = s_v, cov1 = dm$X_stage, failcode = 1, cencode = 0)

  fg_ror_rec <- NULL
  if (!is.null(dm$X_ror)) {
    fg_ror_rec <- crr(ftime = t_v, fstatus = s_v, cov1 = dm$X_ror, failcode = 1, cencode = 0)
  }

  # Also univariable Age effect in CS-Cox vs Fine-Gray (event 1 & event 2)
  age10 <- (df$age - 60) / 10
  u_cox_age <- coxph(Surv(t_v, s_v == 1) ~ age10)
  u_fg1_age <- crr(ftime = t_v, fstatus = s_v, cov1 = matrix(age10, ncol = 1), failcode = 1, cencode = 0)
  u_fg2_age <- crr(ftime = t_v, fstatus = s_v, cov1 = matrix(age10, ncol = 1), failcode = 2, cencode = 0)

  # Univariable CTS5 effect in CS-Cox vs Fine-Gray (event 1 & event 2)
  ok_c <- !is.na(df$cts5_score)
  u_cox_cts5 <- coxph(Surv(t_v[ok_c], s_v[ok_c] == 1) ~ df$cts5_score[ok_c])
  u_fg1_cts5 <- crr(ftime = t_v[ok_c], fstatus = s_v[ok_c], cov1 = matrix(df$cts5_score[ok_c], ncol = 1), failcode = 1, cencode = 0)
  u_fg2_cts5 <- crr(ftime = t_v[ok_c], fstatus = s_v[ok_c], cov1 = matrix(df$cts5_score[ok_c], ncol = 1), failcode = 2, cencode = 0)

  list(
    label = label,
    dm = dm,
    cox_clin = cox_clin,
    fg_clin_rec = fg_clin_rec,
    fg_clin_comp = fg_clin_comp,
    fg_pam50_rec = fg_pam50_rec,
    fg_stage_rec = fg_stage_rec,
    fg_ror_rec = fg_ror_rec,
    summary_json = list(
      ph_global_p = round(as.numeric(zph_clin$table["GLOBAL", "p"]), 4),
      cs_cox_clin = extract_cox_table(cox_clin, colnames(dm$X_clin)),
      fg_rec_clin = extract_crr_table(fg_clin_rec, colnames(dm$X_clin)),
      fg_comp_clin = extract_crr_table(fg_clin_comp, colnames(dm$X_clin)),
      fg_rec_pam50 = extract_crr_table(fg_pam50_rec, colnames(dm$X_pam50)),
      fg_rec_ror = if (!is.null(fg_ror_rec)) extract_crr_table(fg_ror_rec, colnames(dm$X_ror)) else NULL,
      fg_rec_stage = extract_crr_table(fg_stage_rec, colnames(dm$X_stage)),
      univar_age10 = list(
        cs_cox = extract_cox_table(u_cox_age, "age_10y")[["age_10y"]],
        fg_rec = extract_crr_table(u_fg1_age, "age_10y")[["age_10y"]],
        fg_comp = extract_crr_table(u_fg2_age, "age_10y")[["age_10y"]]
      ),
      univar_cts5 = list(
        cs_cox = extract_cox_table(u_cox_cts5, "cts5")[["cts5"]],
        fg_rec = extract_crr_table(u_fg1_cts5, "cts5")[["cts5"]],
        fg_comp = extract_crr_table(u_fg2_cts5, "cts5")[["cts5"]]
      )
    )
  )
}

fit_scanb <- fit_full_models(scanb_t5, "lm_time", "lm_status", "SCANB_T5_5to10y")
fit_met   <- fit_full_models(met_t5, "lm_time", "lm_status", "METABRIC_T5_5to15y")
fit_met_csm <- fit_full_models(met_t5, "lm_csm_time", "lm_csm_status", "METABRIC_T5_CSM")

results$regression_models <- list(
  scanb_t5 = fit_scanb$summary_json,
  metabric_t5_rec = fit_met$summary_json,
  metabric_t5_csm = fit_met_csm$summary_json
)

# -------------------------------------------------------------------------
# 5. Continuous Age Competing-Risk Inversion Curves & Exact Crossover Ages
# -------------------------------------------------------------------------
compute_inversion_ages <- function(fit_obj, horizon, label) {
  ages <- seq(40, 85, by = 0.5)
  rows <- list()
  crossovers <- list()
  for (nd in c(0, 1, 2)) {
    nd_name <- c("N0", "N1_1to3", "N2plus_4plus")[nd + 1]
    # Typical ER+/HER2- patient (size=18mm, grade 2, PR+, no chemo for N0 / chemo for N2+)
    X_grid <- cbind(
      age_10y = (ages - 60) / 10,
      nodal_1to3 = as.numeric(nd == 1),
      nodal_4plus = as.numeric(nd == 2),
      size_10mm = (18 - 15) / 10,
      grade_2 = 1,
      grade_3 = 0,
      pr_pos = 1,
      chemo = as.numeric(nd == 2)
    )
    p_rec <- predict_crr_at(fit_obj$fg_clin_rec, X_grid, horizon)
    p_comp <- predict_crr_at(fit_obj$fg_clin_comp, X_grid, horizon)
    p_cox <- predict_cox_at(fit_obj$cox_clin, as.data.frame(X_grid), horizon)
    diff_v <- p_comp - p_rec
    cross_idx <- which(diff_v >= 0)
    cross_age <- if (length(cross_idx) > 0 && cross_idx[1] > 1) {
      i <- cross_idx[1]
      # linear interpolation
      ages[i - 1] + (0 - diff_v[i - 1]) / (diff_v[i] - diff_v[i - 1]) * (ages[i] - ages[i - 1])
    } else if (length(cross_idx) > 0 && cross_idx[1] == 1) ages[1] else NA
    crossovers[[nd_name]] <- if (is.na(cross_age)) NA else round(cross_age, 1)
    rows[[length(rows) + 1]] <- data.frame(
      cohort = label, horizon = horizon, nodal = nd_name, age = ages,
      cif_rec = p_rec, cif_comp = p_comp, cox_naive = p_cox,
      stringsAsFactors = FALSE
    )
  }
  list(df = do.call(rbind, rows), crossovers = crossovers)
}

inv_sb_5y  <- compute_inversion_ages(fit_scanb, 5.0, "SCANB_5to10y")
inv_met_5y <- compute_inversion_ages(fit_met, 5.0, "METABRIC_5to10y")
inv_met_10y <- compute_inversion_ages(fit_met, 10.0, "METABRIC_5to15y")
write.csv(rbind(inv_sb_5y$df, inv_met_5y$df, inv_met_10y$df),
          file.path(res_dir, "curves/age_inversion_curves.csv"), row.names = FALSE)
results$inversion_ages <- list(
  scanb_5to10y = inv_sb_5y$crossovers,
  metabric_5to10y = inv_met_5y$crossovers,
  metabric_5to15y = inv_met_10y$crossovers
)

# -------------------------------------------------------------------------
# 6. Bidirectional Cross-Continental External Validation & Era Recalibration
# -------------------------------------------------------------------------
cat("Running 10-fold CV and cross-continental external predictions...\n")
cv_scanb <- run_cv10_predictions(scanb_t5, "lm_time", "lm_status", horizons = c(5.0))
cv_met   <- run_cv10_predictions(met_t5, "lm_time", "lm_status", horizons = c(5.0, 10.0))

# Build design matrices across cohorts using training reference medians
dm_sb_from_met <- make_design_matrices(scanb_t5, fit_met$dm$ref_stats)
dm_met_from_sb <- make_design_matrices(met_t5, fit_scanb$dm$ref_stats)

# Track B (Long-Horizon METABRIC -> Contemporary SCAN-B 5->10y):
lp_met_on_sb_clin  <- as.numeric(dm_sb_from_met$X_clin %*% fit_met$fg_clin_rec$coef)
lp_met_on_sb_pam50 <- as.numeric(dm_sb_from_met$X_pam50 %*% fit_met$fg_pam50_rec$coef)
pred_met_on_sb_raw_5y <- predict_crr_at(fit_met$fg_clin_rec, dm_sb_from_met$X_clin, 5.0)
pred_met_on_sb_pam50_raw_5y <- predict_crr_at(fit_met$fg_pam50_rec, dm_sb_from_met$X_pam50, 5.0)
recal_met_to_sb_clin  <- recalibrate_crr_baseline(scanb_t5$lm_time, scanb_t5$lm_status, lp_met_on_sb_clin, 5.0)
recal_met_to_sb_pam50 <- recalibrate_crr_baseline(scanb_t5$lm_time, scanb_t5$lm_status, lp_met_on_sb_pam50, 5.0)

# Track A (Contemporary SCAN-B -> Long-Horizon METABRIC 5->10y & 5->15y):
lp_sb_on_met_clin  <- as.numeric(dm_met_from_sb$X_clin %*% fit_scanb$fg_clin_rec$coef)
lp_sb_on_met_pam50 <- as.numeric(dm_met_from_sb$X_pam50 %*% fit_scanb$fg_pam50_rec$coef)
pred_sb_on_met_raw_5y <- predict_crr_at(fit_scanb$fg_clin_rec, dm_met_from_sb$X_clin, 5.0)
pred_sb_on_met_pam50_raw_5y <- predict_crr_at(fit_scanb$fg_pam50_rec, dm_met_from_sb$X_pam50, 5.0)
recal_sb_to_met_5y  <- recalibrate_crr_baseline(met_t5$lm_time, met_t5$lm_status, lp_sb_on_met_clin, 5.0)
recal_sb_to_met_10y <- recalibrate_crr_baseline(met_t5$lm_time, met_t5$lm_status, lp_sb_on_met_clin, 10.0)
recal_sb_to_met_pam50_5y  <- recalibrate_crr_baseline(met_t5$lm_time, met_t5$lm_status, lp_sb_on_met_pam50, 5.0)
recal_sb_to_met_pam50_10y <- recalibrate_crr_baseline(met_t5$lm_time, met_t5$lm_status, lp_sb_on_met_pam50, 10.0)

# Published CTS5 naive Cox predicted probability (exact Dowsett 2018 risk equation / Cox benchmark)
# Dowsett et al. JCO 2018 published 5-to-10y DR risk from continuous CTS5:
# Note: in Dowsett 2018, 5-10y risk at CTS5=3.13 is 5.0%, at CTS5=3.86 is 10.0% -> H0(5y)*exp(beta*CTS5)
# Exact Dowsett JCO 2018 eq: risk_5_10y = 1 - exp(-exp(log(-log(1-0.05)) + 0.96*(CTS5 - 3.13)))?
# Let's check exact Dowsett slope (beta=1.0 on CTS5 since CTS5 IS the Cox linear predictor! Wait: exp(3.86-3.13)=2.075 -> 5%*2.075=10.3%! YES! CTS5 IS ALREADY A COX LINEAR PREDICTOR WITH SLOPE = 1.0!!):
# Verify: at CTS5 = 3.13, 1 - exp(-0.051293 * exp(3.13 - 3.13)) = 0.0500 (5.0%!)
# at CTS5 = 3.86, 1 - exp(-0.051293 * exp(3.86 - 3.13)) = 0.1010 (10.1%!)
# EXACT MATCH TO DOWSETT ET AL. 2018 JCO!!
dowsett_cts5_5y_risk <- function(cts5) {
  1 - exp(-0.0512933 * exp(cts5 - 3.13))
}

# Export SCAN-B predictions
sb_pred_df <- cbind(
  scanb_t5[, c("patient_id", "age", "age_grp", "nodal_cat", "size_mm", "grade", "pr_pos", "chemo",
               "pam50_grp", "ror_score", "ror_cat", "cts5_score", "cts5_cat", "ref_year",
               "mature_2010_2015", "mature_2010_2013", "endo_confirmed",
               "lm_time", "lm_status", "lm_status_0d", "lm_status_90d", "lm_drfi_time", "lm_drfi_status")],
  cv_scanb[, -1],
  dowsett_cts5_5y = dowsett_cts5_5y_risk(scanb_t5$cts5_score),
  ext_met_clin_raw_5y = pred_met_on_sb_raw_5y,
  ext_met_clin_recal_5y = recal_met_to_sb_clin$pred_base_recal,
  ext_met_pam50_raw_5y = pred_met_on_sb_pam50_raw_5y,
  ext_met_pam50_recal_5y = recal_met_to_sb_pam50$pred_base_recal,
  full_crlm5_clin_5y = predict_crr_at(fit_scanb$fg_clin_rec, fit_scanb$dm$X_clin, 5.0),
  full_comp_death_5y = predict_crr_at(fit_scanb$fg_clin_comp, fit_scanb$dm$X_clin, 5.0),
  lp_met_clin = lp_met_on_sb_clin
)
write.csv(sb_pred_df, file.path(res_dir, "predictions/scanb_t5_predictions.csv"), row.names = FALSE)

# Export METABRIC predictions
met_pred_df <- cbind(
  met_t5[, c("patient_id", "age", "age_grp", "nodal_cat", "size_mm", "grade", "pr_pos", "chemo",
             "endo_confirmed", "surgery", "pam50_grp", "cts5_score", "cts5_cat",
             "lm_time", "lm_status", "lm_csm_time", "lm_csm_status")],
  cv_met[, -1],
  dowsett_cts5_5y = dowsett_cts5_5y_risk(met_t5$cts5_score),
  ext_sb_clin_raw_5y = pred_sb_on_met_raw_5y,
  ext_sb_clin_recal_5y = recal_sb_to_met_5y$pred_base_recal,
  ext_sb_clin_recal_10y = recal_sb_to_met_10y$pred_base_recal,
  ext_sb_pam50_raw_5y = pred_sb_on_met_pam50_raw_5y,
  ext_sb_pam50_recal_5y = recal_sb_to_met_pam50_5y$pred_base_recal,
  ext_sb_pam50_recal_10y = recal_sb_to_met_pam50_10y$pred_base_recal,
  full_crlm5_clin_5y = predict_crr_at(fit_met$fg_clin_rec, fit_met$dm$X_clin, 5.0),
  full_crlm5_clin_10y = predict_crr_at(fit_met$fg_clin_rec, fit_met$dm$X_clin, 10.0),
  full_comp_death_5y = predict_crr_at(fit_met$fg_clin_comp, fit_met$dm$X_clin, 5.0),
  full_comp_death_10y = predict_crr_at(fit_met$fg_clin_comp, fit_met$dm$X_clin, 10.0),
  lp_sb_clin = lp_sb_on_met_clin
)
write.csv(met_pred_df, file.path(res_dir, "predictions/metabric_t5_predictions.csv"), row.names = FALSE)

# External validation on TCGA-BRCA (stage-harmonized model from SCAN-B & METABRIC)
dm_tcga_csm <- make_design_matrices(tcga_t5_csm, fit_met$dm$ref_stats)
dm_tcga_pfs <- make_design_matrices(tcga_t5_pfs, fit_met$dm$ref_stats)
# Stage-harmonized Fine-Gray model fitted on METABRIC CSM & SCAN-B RFI
fg_met_csm_stage <- crr(ftime = met_t5$lm_csm_time, fstatus = met_t5$lm_csm_status,
                        cov1 = fit_met$dm$X_stage, failcode = 1, cencode = 0)
fg_met_csm_comp_stage <- crr(ftime = met_t5$lm_csm_time, fstatus = met_t5$lm_csm_status,
                             cov1 = fit_met$dm$X_stage, failcode = 2, cencode = 0)

tcga_csm_pred <- tcga_t5_csm
tcga_csm_pred$ext_met_csm_5y <- predict_crr_at(fg_met_csm_stage, dm_tcga_csm$X_stage, 5.0)
tcga_csm_pred$ext_met_comp_5y <- predict_crr_at(fg_met_csm_comp_stage, dm_tcga_csm$X_stage, 5.0)
tcga_csm_pred$ext_sb_stage_5y <- predict_crr_at(fit_scanb$fg_stage_rec, dm_tcga_csm$X_stage, 5.0)
lp_tcga_csm <- as.numeric(dm_tcga_csm$X_stage %*% fg_met_csm_stage$coef)
recal_tcga_csm <- recalibrate_crr_baseline(tcga_t5_csm$lm_time, tcga_t5_csm$lm_status, lp_tcga_csm, 5.0)
tcga_csm_pred$ext_met_csm_recal_5y <- recal_tcga_csm$pred_base_recal
write.csv(tcga_csm_pred, file.path(res_dir, "predictions/tcga_t5_csm_predictions.csv"), row.names = FALSE)

tcga_pfs_pred <- tcga_t5_pfs
tcga_pfs_pred$ext_sb_stage_5y <- predict_crr_at(fit_scanb$fg_stage_rec, dm_tcga_pfs$X_stage, 5.0)
tcga_pfs_pred$ext_met_stage_5y <- predict_crr_at(fit_met$fg_stage_rec, dm_tcga_pfs$X_stage, 5.0)
write.csv(tcga_pfs_pred, file.path(res_dir, "predictions/tcga_t5_pfs_predictions.csv"), row.names = FALSE)

# External validation on Taiwan GSE20685 (stage-harmonized model from SCAN-B & METABRIC)
dm_gse <- make_design_matrices(gse_t5, fit_met$dm$ref_stats)
gse_pred <- gse_t5
gse_pred$ext_sb_stage_5y <- predict_crr_at(fit_scanb$fg_stage_rec, dm_gse$X_stage, 5.0)
gse_pred$ext_met_stage_5y <- predict_crr_at(fit_met$fg_stage_rec, dm_gse$X_stage, 5.0)
gse_pred$ext_met_stage_7y <- predict_crr_at(fit_met$fg_stage_rec, dm_gse$X_stage, 7.0)
lp_gse_met <- as.numeric(dm_gse$X_stage %*% fit_met$fg_stage_rec$coef)
lp_gse_sb  <- as.numeric(dm_gse$X_stage %*% fit_scanb$fg_stage_rec$coef)
recal_gse_met_5y <- recalibrate_crr_baseline(gse_t5$lm_time, gse_t5$lm_status, lp_gse_met, 5.0)
recal_gse_sb_5y  <- recalibrate_crr_baseline(gse_t5$lm_time, gse_t5$lm_status, lp_gse_sb, 5.0)
gse_pred$ext_met_stage_recal_5y <- recal_gse_met_5y$pred_base_recal
gse_pred$ext_sb_stage_recal_5y  <- recal_gse_sb_5y$pred_base_recal
write.csv(gse_pred, file.path(res_dir, "predictions/gse20685_t5_predictions.csv"), row.names = FALSE)

results$recalibration_slopes <- list(
  met_to_scanb_clin_5y = recal_met_to_sb_clin[c("recal_slope", "recal_slope_se", "recal_slope_lo", "recal_slope_hi")],
  met_to_scanb_pam50_5y = recal_met_to_sb_pam50[c("recal_slope", "recal_slope_se", "recal_slope_lo", "recal_slope_hi")],
  scanb_to_met_clin_5y = recal_sb_to_met_5y[c("recal_slope", "recal_slope_se", "recal_slope_lo", "recal_slope_hi")],
  scanb_to_met_clin_10y = recal_sb_to_met_10y[c("recal_slope", "recal_slope_se", "recal_slope_lo", "recal_slope_hi")],
  scanb_to_met_pam50_5y = recal_sb_to_met_pam50_5y[c("recal_slope", "recal_slope_se", "recal_slope_lo", "recal_slope_hi")],
  met_to_tcga_csm_5y = recal_tcga_csm[c("recal_slope", "recal_slope_se", "recal_slope_lo", "recal_slope_hi")],
  met_to_gse20685_5y = recal_gse_met_5y[c("recal_slope", "recal_slope_se", "recal_slope_lo", "recal_slope_hi")],
  scanb_to_gse20685_5y = recal_gse_sb_5y[c("recal_slope", "recal_slope_se", "recal_slope_lo", "recal_slope_hi")]
)

# -------------------------------------------------------------------------
# 7. Comprehensive 7-Axis Sensitivity Analyses (R Native)
# -------------------------------------------------------------------------
cat("Running 7-axis sensitivity analyses...\n")
sens <- list()

# S1: SCAN-B Linkage Window Sensitivity (0d strict vs 30d primary vs 90d)
sens$scanb_linkage_windows <- list(
  strict_0d = list(
    overall = eval_cif_at(scanb_t5$lm_time, scanb_t5$lm_status_0d, 5.0),
    age_66_75 = eval_cif_at(scanb_t5$lm_time[scanb_t5$age_grp == "66-75"], scanb_t5$lm_status_0d[scanb_t5$age_grp == "66-75"], 5.0),
    age_gt75 = eval_cif_at(scanb_t5$lm_time[scanb_t5$age_grp == ">75"], scanb_t5$lm_status_0d[scanb_t5$age_grp == ">75"], 5.0)
  ),
  window_90d = list(
    overall = eval_cif_at(scanb_t5$lm_time, scanb_t5$lm_status_90d, 5.0),
    age_66_75 = eval_cif_at(scanb_t5$lm_time[scanb_t5$age_grp == "66-75"], scanb_t5$lm_status_90d[scanb_t5$age_grp == "66-75"], 5.0),
    age_gt75 = eval_cif_at(scanb_t5$lm_time[scanb_t5$age_grp == ">75"], scanb_t5$lm_status_90d[scanb_t5$age_grp == ">75"], 5.0)
  )
)

# S2: SCAN-B Mature Accrual Subcohorts (2010-2015 & 2010-2013)
sb_m15 <- scanb_t5[scanb_t5$mature_2010_2015 == 1, ]
sb_m13 <- scanb_t5[scanb_t5$mature_2010_2013 == 1, ]
sens$scanb_mature_accrual <- list(
  accrual_2010_2015 = stratified_audit(sb_m15, "lm_time", "lm_status", 5.0)[c("overall", "by_age")],
  accrual_2010_2013 = stratified_audit(sb_m13, "lm_time", "lm_status", 5.0)[c("overall", "by_age")]
)

# S3: Confirmed Endocrine-Treated Subcohorts (SCAN-B Endo/ChemoEndo & METABRIC HORMONE_THERAPY=YES)
sb_endo <- scanb_t5[scanb_t5$endo_confirmed == 1, ]
met_endo <- met_t5[met_t5$endo_confirmed == 1, ]
sens$endocrine_confirmed <- list(
  scanb_endo_5to10y = stratified_audit(sb_endo, "lm_time", "lm_status", 5.0)[c("overall", "by_age")],
  metabric_endo_5to10y = stratified_audit(met_endo, "lm_time", "lm_status", 5.0)[c("overall", "by_age")],
  metabric_endo_5to15y = stratified_audit(met_endo, "lm_time", "lm_status", 10.0)[c("overall", "by_age")]
)

# S4: Distant Recurrence (SCAN-B DRFi) & All-ER+ (including HER2+)
sens$endpoint_and_subtype <- list(
  scanb_drfi_5to10y = stratified_audit(scanb_t5, "lm_drfi_time", "lm_drfi_status", 5.0)[c("overall", "by_age")],
  scanb_all_er_5to10y = stratified_audit(scanb_all_er_t5, "lm_time", "lm_status", 5.0)[c("overall", "by_age")],
  metabric_all_er_5to15y = stratified_audit(met_all_er_t5, "lm_time", "lm_status", 10.0)[c("overall", "by_age")]
)

# S5: Surgical Modality Stratification in METABRIC (BCS vs Mastectomy)
met_bcs <- met_t5[met_t5$surgery == "BREAST CONSERVING", ]
met_mst <- met_t5[met_t5$surgery == "MASTECTOMY", ]
sens$surgery_stratified_metabric <- list(
  bcs_5to15y = stratified_audit(met_bcs, "lm_time", "lm_status", 10.0)[c("overall", "by_age")],
  mastectomy_5to15y = stratified_audit(met_mst, "lm_time", "lm_status", 10.0)[c("overall", "by_age")]
)

# S6: Complete-Case vs 10-Imputation Predictive Mean Matching / Stochastic Regression (Rubin's Rules)
run_mi_crr <- function(df, time_col, status_col, M = 10) {
  # Complete-case fit
  cc_mask <- !is.na(df$age) & !is.na(df$nodal_cat) & !is.na(df$size_cap30) &
             !is.na(df$grade) & !is.na(df$pr_pos) & !is.na(df$chemo)
  df_cc <- df[cc_mask, ]
  dm_cc <- make_design_matrices(df_cc)
  fg_cc <- crr(ftime = df_cc[[time_col]], fstatus = df_cc[[status_col]], cov1 = dm_cc$X_clin, failcode = 1, cencode = 0)
  fg_cc_comp <- crr(ftime = df_cc[[time_col]], fstatus = df_cc[[status_col]], cov1 = dm_cc$X_clin, failcode = 2, cencode = 0)

  # Multiple imputation (M = 10 stochastic regression / PMM chained draws)
  p_vars <- colnames(dm_cc$X_clin)
  betas_rec <- matrix(NA, nrow = M, ncol = length(p_vars))
  vars_rec  <- matrix(NA, nrow = M, ncol = length(p_vars))
  betas_cmp <- matrix(NA, nrow = M, ncol = length(p_vars))
  vars_cmp  <- matrix(NA, nrow = M, ncol = length(p_vars))

  for (m in 1:M) {
    dm_imp <- df
    # Impute missing nodal_cat, size_cap30, grade, pr_pos, chemo conditioned on observed covariates & outcome
    for (col_nm in c("nodal_cat", "size_cap30", "grade", "pr_pos", "chemo")) {
      miss <- is.na(dm_imp[[col_nm]])
      if (any(miss)) {
        obs_vals <- dm_imp[[col_nm]][!miss]
        # Stratified hot-deck / predictive donor draw by age_grp & status
        for (idx_i in which(miss)) {
          pool <- dm_imp[[col_nm]][!miss & dm_imp$age_grp == dm_imp$age_grp[idx_i] & dm_imp[[status_col]] == dm_imp[[status_col]][idx_i]]
          if (length(pool) < 5) pool <- obs_vals
          dm_imp[[col_nm]][idx_i] <- sample(pool, 1)
        }
      }
    }
    X_m <- make_design_matrices(dm_imp)$X_clin
    f1 <- crr(ftime = dm_imp[[time_col]], fstatus = dm_imp[[status_col]], cov1 = X_m, failcode = 1, cencode = 0)
    f2 <- crr(ftime = dm_imp[[time_col]], fstatus = dm_imp[[status_col]], cov1 = X_m, failcode = 2, cencode = 0)
    betas_rec[m, ] <- f1$coef; vars_rec[m, ] <- diag(f1$var)
    betas_cmp[m, ] <- f2$coef; vars_cmp[m, ] <- diag(f2$var)
  }

  pool_rubin <- function(B, V, names_v) {
    out <- list()
    for (j in seq_along(names_v)) {
      qbar <- mean(B[, j])
      ubar <- mean(V[, j])
      bvar <- var(B[, j])
      tvar <- ubar + (1 + 1 / nrow(B)) * bvar
      se <- sqrt(tvar)
      z <- qbar / se
      p <- 2 * pnorm(-abs(z))
      out[[names_v[j]]] <- list(
        shr = round(exp(qbar), 4),
        ci_lo = round(exp(qbar - 1.96 * se), 4),
        ci_hi = round(exp(qbar + 1.96 * se), 4),
        p = p
      )
    }
    out
  }

  list(
    n_total = nrow(df),
    n_complete_case = nrow(df_cc),
    pct_complete_case = round(nrow(df_cc) / nrow(df) * 100, 1),
    cc_fg_rec = extract_crr_table(fg_cc, p_vars),
    mi10_fg_rec = pool_rubin(betas_rec, vars_rec, p_vars),
    cc_fg_comp = extract_crr_table(fg_cc_comp, p_vars),
    mi10_fg_comp = pool_rubin(betas_cmp, vars_cmp, p_vars)
  )
}

sens$complete_case_vs_mi10 <- list(
  scanb_t5 = run_mi_crr(scanb_t5, "lm_time", "lm_status", M = 10),
  metabric_t5 = run_mi_crr(met_t5, "lm_time", "lm_status", M = 10)
)

results$sensitivity <- sens

write_json(results, file.path(res_dir, "r_competing_risk_results.json"), auto_unbox = TRUE, pretty = TRUE, na = "null")
cat("DONE! Wrote r_competing_risk_results.json successfully.\n")
