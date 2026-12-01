# Aim 2 (protocol v0.4, sections 5.2.3, 5.3, 5.4.2; revision of 2026-11-30), step 2. Analysis frame.
#
# Samples (5.2.3)  S2 = S1 x Olink baseline (12,500).
#                  main = S2 passing sample QC (01_olink_qc.py: <= 1,000 assays missing, reported sex = genetic
#                         sex) with all five dimensions observed. Sexes pooled.
#                  ext  = S2 with all five dimensions, not sex-discordant, regardless of missing assays
#                         (sensitivity analysis "include samples failing sample QC", 5.8).
# Exposures (5.3)  primary   D1-D5, the five Part 1 dimensions (data/derived/aim1v04b_dimensions; standardised in S1).
#                  secondary 16 questionnaire exposures (main metric, 4.4.4) and 13 occupation scales (mean over the
#                            working years before the blood-draw year; CAMSIS = mean of the male and female
#                            scores), standardised in the whole of S1 (not by sex).
#                  ever      ever/never coding of the 13 zero-heavy exposures (A1-A10, B1, B2, C5).
#                  cum       cumulative exposure of the same 13 (C5: years unemployed), for dose-response.
# M2 adjustment (5.4.3)  primary: the other four dimensions (one joint model); secondary: the dimensions of the
#                  other domains.
# Covariates (5.4.2) M0: age spline, sex, age spline x sex (built in the engine), assessment centre, ethnic
#                  group, fasting time, season, date of blood draw (storage time), UKB-PPP group, Olink plate.
#                  M1: M0 + highest qualification + in work in the blood-draw year.
#                  Lifestyle / socioeconomic block (sensitivity): smoking status and pack-years, alcohol
#                  frequency, BMI, IPAQ group, Townsend index, household income.
#
# Output  data/derived/aim2v04b_frame.rds / .csv.gz, data/derived/aim2v04b_exposures.csv
#         results/aim2/tables/sample_flow.csv, exposure_distribution.csv
# Run from the project root:  Rscript code/aim2/02_frame.R

suppressPackageStartupMessages(library(data.table))
D <- "data/derived"; TAB <- "results/aim2/tables"
dir.create(TAB, recursive = TRUE, showWarnings = FALSE)
num <- function(x) suppressWarnings(as.numeric(x))
has_code <- function(x, codes) vapply(strsplit(fifelse(is.na(x), "", x), "|", fixed = TRUE), function(z) any(z %in% codes), NA)
zs1 <- function(x) (x - mean(x, na.rm = TRUE)) / sd(x, na.rm = TRUE)

# ---- exposure catalogue ---------------------------------------------------------------------------
DOM <- c("Physicochemical agents", "Working time", "Employment trajectory", "Occupational status", "Physical load", "Psychosocial")
CAT <- rbind(
  data.table(id = paste0("D", 1:5),
             src = c("dim_environment", "dim_chemical", "dim_shift", "dim_status", "dim_physical"),
             label = c("Physical environment", "Chemical agents", "Shift work", "Occupational status", "Physical load"),
             domain = DOM[c(1, 1, 2, 4, 5)], level = "primary", source = rep(c("individual factor", "occupation factor"), c(3, 2))),
  data.table(id = c(paste0("A", 1:10), "B1", "B2", "B4", "C2", "C4", "C5"),
             src = c("noise_mi", "cold_mi", "heat_mi", "dust_mi", "fumes_mi", "paints_mi", "asbestos_mi", "diesel_mi", "pesticides_mi", "shs_mi",
                     "shift_mi", "night_mi", "hours_mi", "occ_changes", "age_first_job", "unemp_years"),
             label = c("Noise", "Cold", "Heat", "Dust", "Chemical fumes", "Paints, thinners, glues", "Asbestos", "Diesel exhaust", "Pesticides",
                       "Second-hand smoke", "Shift work", "Night shifts", "Weekly hours", "Occupation changes", "Age at first job", "Unemployment"),
             domain = DOM[c(rep(1, 10), 2, 2, 2, 3, 3, 3)], level = "secondary", source = "questionnaire"),
  data.table(id = sprintf("O%02d", 1:13),
             src = c("occ_camsis", "occ_isei", "occ_siops", "occ_log_pay_hourly", "occ_complexity", "occ_static_strength",
                     "occ_dynamic_strength", "occ_handling", "occ_standing", "occ_walking", "occ_sitting", "occ_job_control", "occ_time_pressure"),
             label = c("CAMSIS", "ISEI", "SIOPS", "Hourly pay (log)", "Cognitive complexity", "Static strength", "Dynamic strength",
                       "Handling objects", "Standing", "Walking", "Sitting", "Job control", "Time pressure"),
             domain = DOM[c(4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 6, 6)], level = "secondary", source = "occupation scale"))
ZERO_HEAVY <- c(paste0("A", 1:10), "B1", "B2", "C5")
CAT[, zero_heavy := id %in% ZERO_HEAVY]
ddom <- setNames(CAT[level == "primary", domain], CAT[level == "primary", id])
CAT[, m2_adjust := vapply(seq_len(.N), function(i) {
  if (level[i] == "primary") paste(setdiff(names(ddom), id[i]), collapse = ";") else paste(names(ddom)[ddom != domain[i]], collapse = ";")
}, "")]
stopifnot(CAT[id == "A1", m2_adjust] == "D3;D4;D5", CAT[id == "B4", m2_adjust] == "D1;D2;D4;D5", CAT[id == "O01", m2_adjust] == "D1;D2;D3;D5",
          CAT[id == "O06", m2_adjust] == "D1;D2;D3;D4", CAT[id == "O12", m2_adjust] == "D1;D2;D3;D4;D5", CAT[id == "C2", m2_adjust] == "D1;D2;D3;D4;D5")
EVER <- c(A1 = "noise_ever", A2 = "cold_ever", A3 = "heat_ever", A4 = "dust_ever", A5 = "fumes_ever", A6 = "paints_ever", A7 = "asbestos_ever",
          A8 = "diesel_ever", A9 = "pesticides_ever", A10 = "shs_ever", B1 = "shift_ever", B2 = "night_ever", C5 = "unemp_ever")
CUM <- c(sub("_ever$", "_cum", EVER[1:12]), C5 = "unemp_years"); names(CUM) <- names(EVER)
CAT[, ever_src := fifelse(zero_heavy, EVER[id], NA_character_)]
CAT[, cum_src := fifelse(zero_heavy, CUM[id], NA_character_)]
CAT[, dose := fifelse(zero_heavy, "ever-exposed tertiles", "restricted cubic spline")]

# ---- S1 exposures, standardised in the whole of S1 ------------------------------------------------
DM <- readRDS(file.path(D, "aim1v04b_dimensions.rds"))
SE <- readRDS(file.path(D, "aim1v04b_single_exposures.rds"))
stopifnot(nrow(DM) == 117564L, nrow(SE) == 117564L, identical(DM$eid, SE$eid))
A <- readRDS(file.path(D, "wh_annual.rds"))[le_career_end == 1L & in_job == 1L & eid %in% SE$eid, .(eid, year)]
A[SE, blood_year := i.blood_year, on = "eid"]
work_blood <- A[year == blood_year, .(working_at_blood = 1L), by = eid]
rm(A); invisible(gc())
S1 <- merge(SE, DM[, c("eid", CAT[level == "primary", src], "n_imputed_individual"), with = FALSE], by = "eid", sort = FALSE)
S1 <- merge(S1, work_blood, by = "eid", all.x = TRUE, sort = FALSE)
S1[is.na(working_at_blood), working_at_blood := 0L]
for (i in seq_len(nrow(CAT))) {
  v <- S1[[CAT$src[i]]]
  set(S1, j = paste0("x_", CAT$id[i]), value = if (CAT$level[i] == "primary") v else zs1(v))
}
for (i in which(CAT$zero_heavy)) {
  set(S1, j = paste0("ev_", CAT$id[i]), value = as.integer(S1[[CAT$ever_src[i]]]))
  set(S1, j = paste0("cum_", CAT$id[i]), value = as.numeric(S1[[CAT$cum_src[i]]]))
}
stopifnot(all(abs(colMeans(S1[, paste0("x_", CAT$id), with = FALSE], na.rm = TRUE)) < 1e-6))
sdesc <- rbindlist(lapply(seq_len(nrow(CAT)), function(i) {
  v <- S1[[CAT$src[i]]]; data.table(id = CAT$id[i], n_S1 = sum(!is.na(v)), mean_S1 = mean(v, na.rm = TRUE), sd_S1 = sd(v, na.rm = TRUE))
}))

# ---- S2 covariates -------------------------------------------------------------------------------
bl <- readRDS(file.path(D, "baseline_v1.rds"))[S2 == 1L]
stopifnot(nrow(bl) == 12500L, all(bl$eid %in% S1$eid))
core <- fread(file.path(D, "ukb_baseline_core.csv"), select = c("eid", "22032-0.0"), colClasses = "character", na.strings = "")
xt <- fread(file.path(D, "ukb_aim2_extra.csv"), colClasses = "character", na.strings = "")
qc <- fread(file.path(D, "aim2v04b_olink_sample_qc.csv"), colClasses = c(eid = "character"))
f <- bl[, c("eid", "sex", "age_blood", "date_i0", "centre", "ethnic", "edu_rank", "fasting_time", "draw_hour", "olink_plate",
            "olink_consortium", "olink_i2", "olink_i3", "smoking", "pack_years", "bmi", "alcohol_freq", "townsend", "hh_income",
            paste0("pc", 1:20)), with = FALSE]
f[, `:=`(blood_time = as.numeric(date_i0 - as.IDate("2006-01-01")) / 365.25, doy = yday(date_i0))]
f[, `:=`(season_sin = sin(2 * pi * doy / 365.25), season_cos = cos(2 * pi * doy / 365.25), fasting_h = pmin(fasting_time, 24))]
f[, ppp_group := fifelse(olink_consortium == 1L, "consortium", fifelse(olink_i2 == 1L | olink_i3 == 1L, "covid_imaging", "random"))]
f[, ethnic4 := fifelse(is.na(ethnic), NA_character_, fifelse(ethnic %in% c("White", "Asian", "Black"), ethnic, "Other"))]
f[, female := as.integer(sex == "Female")]
f[smoking == 0 & is.na(pack_years), pack_years := 0]
f[core, ipaq := num(`i.22032-0.0`), on = "eid"]
f[xt, `:=`(diabetes = `i.2443-0.0` == "1", cancer = `i.2453-0.0` == "1",
           cvd = has_code(`i.6150-0.0`, c("1", "2", "3")), copd = has_code(`i.6152-0.0`, "6")), on = "eid"]
# chronic disease at baseline (self-reported doctor diagnosis: heart attack, angina, stroke, diabetes, cancer,
# emphysema / chronic bronchitis); a missing answer counts as no
f[, chronic_base := as.integer((!is.na(diabetes) & diabetes) | (!is.na(cancer) & cancer) | cvd | copd)]
f[, c("diabetes", "cancer", "cvd", "copd", "doy") := NULL]
f[qc, `:=`(n_missing = i.n_missing, n_missing_kept = i.n_missing_kept, step1_ok = i.step1_ok, sex_discordant = i.sex_discordant,
           genetic_sex_missing = i.genetic_sex_missing, qc_pass = i.qc_pass), on = "eid"]
stopifnot(!anyNA(f$qc_pass))
stopifnot(all((f$sex == "Female") == (qc[match(f$eid, eid), sex_reported] == 0L)))

keep <- c("eid", "blood_year", "work_years_pre", "working_at_blood", "n_imputed_individual", "sick_gap_years", "dk_share",
          "hours_banded_share", "coverage", "ever_concurrent_jobs", paste0("x_", CAT$id), paste0("ev_", ZERO_HEAVY), paste0("cum_", ZERO_HEAVY))
f <- merge(f, S1[, ..keep], by = "eid", sort = FALSE)
stopifnot(nrow(f) == 12500L)

# ---- analysis sets -------------------------------------------------------------------------------
PRIM <- paste0("x_D", 1:5)
f[, dims_ok := as.integer(rowSums(is.na(.SD)) == 0), .SDcols = PRIM]
f[, main := as.integer(qc_pass == 1L & dims_ok == 1L)]
f[, ext := as.integer(sex_discordant == 0L & dims_ok == 1L)]
f[, `:=`(never_smoker = as.integer(!is.na(smoking) & smoking == 0), white = as.integer(!is.na(ethnic) & ethnic == "White"),
         random_ppp = as.integer(ppp_group == "random"), no_health_gap = as.integer(sick_gap_years == 0), has_pcs = as.integer(!is.na(pc1)),
         no_imputed_indicator = as.integer(n_imputed_individual == 0))]
row <- function(step, e) { e <- substitute(e); m <- f[, eval(e)]
  data.table(step = step, total = sum(m), women = sum(m & f$sex == "Female"), men = sum(m & f$sex == "Male")) }
flow <- rbind(
  row("S2: S1 x Olink baseline", rep(TRUE, .N)),
  row("Excluded: sample QC, > 1,000 assays missing", step1_ok == 0L),
  row("Excluded: sample QC, reported sex differs from genetic sex", step1_ok == 1L & sex_discordant == 1L),
  row("Passing sample QC", qc_pass == 1L),
  row("  genetic sex missing (kept)", qc_pass == 1L & genetic_sex_missing == 1L),
  row("Excluded: any of the five dimensions missing", qc_pass == 1L & dims_ok == 0L),
  row("Main analysis set", main == 1L),
  row("  in work in the blood-draw year", main == 1L & working_at_blood == 1L),
  row("  never smokers", main == 1L & never_smoker == 1L),
  row("  no chronic disease at baseline", main == 1L & chronic_base == 0L),
  row("  no sickness/disability gap", main == 1L & no_health_gap == 1L),
  row("  UKB-PPP randomly selected", main == 1L & random_ppp == 1L),
  row("  White with genetic principal components", main == 1L & white == 1L & has_pcs == 1L),
  row("  no mean-imputed individual-level indicator", main == 1L & no_imputed_indicator == 1L),
  row("Sensitivity set: all five dimensions, any number of assays missing, sex concordant", ext == 1L))
fwrite(flow, file.path(TAB, "sample_flow.csv")); print(flow)
cat("S2 with all five dimensions (any QC):", f[dims_ok == 1L, .N], "; excluded by step-1 QC among them:", f[dims_ok == 1L & step1_ok == 0L, .N], "\n")

# ---- exposure distribution in the main set ---------------------------------------------------------
desc <- rbindlist(lapply(seq_len(nrow(CAT)), function(i) {
  m <- f[main == 1L]; x <- m[[paste0("x_", CAT$id[i])]]
  ev <- if (CAT$zero_heavy[i]) m[[paste0("ev_", CAT$id[i])]] else NULL
  data.table(id = CAT$id[i], n_main = sum(!is.na(x)), mean_z = mean(x, na.rm = TRUE), sd_z = sd(x, na.rm = TRUE),
             mean_z_women = mean(x[m$sex == "Female"], na.rm = TRUE), mean_z_men = mean(x[m$sex == "Male"], na.rm = TRUE),
             n_ever = if (is.null(ev)) NA_integer_ else sum(ev, na.rm = TRUE),
             n_ever_women = if (is.null(ev)) NA_integer_ else sum(ev[m$sex == "Female"], na.rm = TRUE),
             n_ever_men = if (is.null(ev)) NA_integer_ else sum(ev[m$sex == "Male"], na.rm = TRUE))
}))
CATw <- merge(CAT, merge(desc, sdesc, by = "id"), by = "id", sort = FALSE)
fwrite(CATw, file.path(D, "aim2v04b_exposures.csv"))
fwrite(CATw[, .(id, label, domain, level, n_main, mean_z, sd_z, mean_z_women, mean_z_men, n_ever, n_ever_women, n_ever_men)],
       file.path(TAB, "exposure_distribution.csv"))
options(width = 200)
print(CATw[, .(id, label, domain, m2_adjust, n_main, sd_z = round(sd_z, 2), mw = round(mean_z_women, 2), mm = round(mean_z_men, 2), n_ever)])

saveRDS(f, file.path(D, "aim2v04b_frame.rds")); fwrite(f, file.path(D, "aim2v04b_frame.csv.gz"))
cat("frame:", nrow(f), "x", ncol(f), "\n")
