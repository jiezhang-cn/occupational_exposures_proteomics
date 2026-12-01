# Aim 1, step 1. Exposure set S1, the 16 single exposures and the 13 occupation scales per person
# (protocol v0.4 revised 2026-11-29, sections 4.2.1, 4.3.3, 4.4, 4.5.1)
#
# Inputs (built by the data-preparation step, not part of this repository; see README)
#   wh_annual.rds   person-year panel, ages 16-75, main job per year, with le_career_end
#   wh_cohort.rds   one row per Category 130 participant (career end, coverage, 22599)
#   wh_jobs.rds     cleaned job spells
#   ukb_baseline_core.csv (fields 52, 53), olink_participants.csv
#   occ_scales_soc2000.csv, jem_onet_soc2000.csv   occupation-level scales
#
# Time window: calendar years strictly before the year of the baseline blood draw (field 53, instance 0).
# Per working year: agents 0/1/2 ("do not know" = missing); shift = shift level >= 1, night = shift level 2;
# weekly hours; the 13 occupation scales of the year's main SOC2000 code (CAMSIS = mean of the male and
# female scores, the same value for everyone).
# Metrics: mi = mean intensity over working years with a value (main); cum = sum; ever = any year >= 1;
# rec10 = sum over the 10 calendar years before the blood-draw year.
#
# Output  data/derived/aim1v04b_single_exposures.rds / .csv.gz   16 single exposures (main and secondary
#             metrics), 13 occupation scales (occ_*, working-year means), quality variables
#         data/derived/aim1v04b_occupation_table.csv             353 SOC2000 codes x 13 scales
#         results/aim1/tables/sample_flow.csv
# Run from the project root:  Rscript code/aim1/01_sample_single_exposures.R

source("code/aim1/_common.R")
A   <- readRDS(file.path(D, "wh_annual.rds"))
per <- readRDS(file.path(D, "wh_cohort.rds"))
jobs <- readRDS(file.path(D, "wh_jobs.rds"))
b <- fread(file.path(D, "ukb_baseline_core.csv"), colClasses = "character", na.strings = "",
           select = c("eid", "52-0.0", "53-0.0"))
setnames(b, c("eid", "mob", "blood_date"))
ol <- fread(file.path(D, "olink_participants.csv"), colClasses = c(eid = "character"))
ol0 <- ol[ins_index == 0, eid]
stopifnot(!anyDuplicated(per$eid))

# ---- S1 -----------------------------------------------------------------------------------------
wy <- A[le_career_end == 1L, .(work_years = sum(in_job)), by = eid]
per[wy, work_years_ce := i.work_years, on = "eid"]
flow <- data.table(
  step = c("Category 130 record", "Excluded: number of jobs (22599) = 0", "Excluded: number of jobs (22599) missing (late wave)",
           "  of whom with job records", "  of whom with job records and Olink", "Number of jobs >= 1",
           "Excluded: no usable job record after cleaning", "Excluded: no working year before career end",
           "S1 exposure set", "  women", "  men", "S2 = S1 x Olink baseline", "  women", "  men"),
  n = NA_integer_)
s1 <- per[!is.na(n_jobs_reported) & n_jobs_reported >= 1 & in_panel == 1L & !is.na(work_years_ce) & work_years_ce > 0]
flow$n <- c(nrow(per), per[n_jobs_reported == 0, .N], per[is.na(n_jobs_reported), .N],
            per[is.na(n_jobs_reported) & eid %in% jobs$eid, .N],
            per[is.na(n_jobs_reported) & eid %in% jobs$eid & eid %in% ol0, .N],
            per[n_jobs_reported >= 1, .N], per[n_jobs_reported >= 1 & in_panel == 0L, .N],
            per[n_jobs_reported >= 1 & in_panel == 1L & (is.na(work_years_ce) | work_years_ce == 0), .N],
            nrow(s1), s1[sex == "Female", .N], s1[sex == "Male", .N],
            s1[eid %in% ol0, .N], s1[eid %in% ol0 & sex == "Female", .N], s1[eid %in% ol0 & sex == "Male", .N])

s1 <- merge(s1[, .(eid, sex, yob, coverage)], b, by = "eid", all.x = TRUE)
s1[, blood_date := as.IDate(blood_date)]
s1[, blood_year := year(blood_date)]
s1[, age_blood := as.numeric(blood_date - as.IDate(sprintf("%d-%02d-15", as.integer(yob), as.integer(mob)))) / 365.25]
s1[, S2 := as.integer(eid %in% ol0)]
stopifnot(!anyNA(s1$blood_year))

# ---- working years before the blood-draw year ---------------------------------------------------
A <- A[le_career_end == 1L & eid %in% s1$eid]
A[s1, blood_year := i.blood_year, on = "eid"]
A <- A[year < blood_year]
P <- A[in_job == 1L]
P[, rec10 := year >= blood_year - 10L]
for (a in names(AGENTS)) setnames(P, paste0("exp_", AGENTS[[a]]), paste0("lv_", a))
P[, `:=`(lv_shift = as.numeric(shift_level >= 1), lv_night = as.numeric(shift_level == 2))]

out <- s1[, .(eid, sex, yob, blood_year, age_blood, S2, coverage)]
wk <- P[, .(work_years_pre = .N), by = eid]
out[wk, work_years_pre := i.work_years_pre, on = "eid"]
out[is.na(work_years_pre), work_years_pre := 0L]

# A1-A10, B1-B2: mean intensity + cumulative, ever, recent cumulative
for (v in c(names(AGENTS), "shift", "night")) {
  g <- P[, {
    x <- get(paste0("lv_", v)); ok <- !is.na(x)
    .(n = sum(ok), cum = sum(x[ok]), ever = as.integer(any(x[ok] >= 1)), rec10 = sum(x[ok & rec10]))
  }, by = eid]
  g[n == 0, `:=`(cum = NA_real_, ever = NA_integer_, rec10 = NA_real_)]
  g[, mi := fifelse(n > 0, cum / n, NA_real_)]
  setnames(g, c("mi", "cum", "ever", "rec10"), paste0(v, c("_mi", "_cum", "_ever", "_rec10")))
  out <- merge(out, g[, c("eid", paste0(v, c("_mi", "_cum", "_ever", "_rec10"))), with = FALSE], by = "eid", all.x = TRUE)
}
# B4: mean weekly hours
hr <- P[!is.na(hours), .(hours_mi = mean(hours), hours_banded_share = mean(is.na(hours_exact))), by = eid]
out <- merge(out, hr, by = "eid", all.x = TRUE)
# C2 occupation changes: adjacent working years whose main-job SOC2000 codes differ
setorder(P, eid, age)
P[, soc_prev := shift(soc4), by = eid]
mv <- P[, .(occ_changes = sum(!is.na(soc4) & !is.na(soc_prev) & soc4 != soc_prev)), by = eid]
out <- merge(out, mv, by = "eid", all.x = TRUE)
out[work_years_pre > 0 & is.na(occ_changes), occ_changes := 0L]
# C4 age at first job: jobs started before the blood-draw year
jobs[s1, blood_year := i.blood_year, on = "eid"]
jc <- jobs[!is.na(blood_year) & start < blood_year, .(age_first_job = min(start - yob)), by = eid]
out <- merge(out, jc, by = "eid", all.x = TRUE)
# C5 unemployment and the sickness/disability quality variable: gap years before the blood-draw year
gp <- A[in_job == 0L & in_gap == 1L, .(unemp_years = sum(gap_code == 107), sick_gap_years = sum(gap_code == 106)), by = eid]
out <- merge(out, gp, by = "eid", all.x = TRUE)
out[is.na(unemp_years), unemp_years := 0]; out[is.na(sick_gap_years), sick_gap_years := 0]
out[, unemp_ever := as.integer(unemp_years > 0)]

# ---- the 13 occupation scales: occupation table and person-level working-year means -------------
os <- fread(file.path(D, "occ_scales_soc2000.csv")); jo <- fread(file.path(D, "jem_onet_soc2000.csv"))
ONET <- setdiff(OCC$scale, c("camsis", "isei", "siops", "log_pay_hourly"))
OT <- merge(os[, .(soc4, title, mcamsis, fcamsis, isei, siops, log_pay_hourly)],
            jo[, c("soc4", ONET), with = FALSE], by = "soc4", all.x = TRUE)
OT[, camsis := (mcamsis + fcamsis) / 2]
OT <- OT[, c("soc4", "title", OCC$scale), with = FALSE]
stopifnot(nrow(OT) == 353L, !anyDuplicated(OT$soc4))
fwrite(OT, dpath("occupation_table.csv"))
ps <- merge(P[!is.na(soc4), .(eid, soc4)], OT[, c("soc4", OCC$scale), with = FALSE], by = "soc4")[
  , lapply(.SD, mean, na.rm = TRUE), by = eid, .SDcols = OCC$scale]
for (v in OCC$scale) set(ps, which(is.nan(ps[[v]])), v, NA_real_)
setnames(ps, OCC$scale, OCC$var)
out <- merge(out, ps, by = "eid", all.x = TRUE)

# ---- quality variables (protocol 4.4.5) ----------------------------------------------------------
dk <- P[, .(dk_share = sum(as.matrix(.SD)) / (.N * length(AGENTS))), by = eid, .SDcols = paste0("dk_", AGENTS)]
pa <- P[, .(ever_concurrent_jobs = as.integer(any(is_parallel == 1L))), by = eid]
out <- merge(out, dk, by = "eid", all.x = TRUE)
out <- merge(out, pa, by = "eid", all.x = TRUE)
setcolorder(out, c("eid", "sex", "yob", "blood_year", "age_blood", "S2", "work_years_pre", SINGLE$var, OCC$var))
stopifnot(nrow(out) == nrow(s1), !anyDuplicated(out$eid))
saveRDS(out, dpath("single_exposures.rds"))
fwrite(out, dpath("single_exposures.csv.gz"))

flow <- rbind(flow, data.table(
  step = c("S1 with >= 1 working year before the blood-draw year", "  of whom in S2",
           "S1 with >= 1 working year in a scored occupation (351 SOC2000 codes)", "  of whom in S2"),
  n = c(out[work_years_pre > 0, .N], out[work_years_pre > 0 & S2 == 1, .N],
        out[!is.na(occ_static_strength), .N], out[!is.na(occ_static_strength) & S2 == 1, .N])))
fwrite(flow, file.path(TAB, "sample_flow.csv"))
print(flow)
cat("\nMissing values among S1 with >= 1 working year before the blood draw:\n")
print(sapply(out[work_years_pre > 0, c(SINGLE$var, OCC$var), with = FALSE], function(x) sum(is.na(x))))
