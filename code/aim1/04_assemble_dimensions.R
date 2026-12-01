# Aim 1, step 4. The dimensions, their correlations, the exposure distributions and the data dictionary
# (protocol v0.4 revised 2026-11-29, sections 4.5.3, 4.6.4, 4.8.2)
#
# Dimensions = the retained factors of steps 2 (individual level) and 3 (occupation level): ten Berge scores,
# occupation-level scores averaged over each person's working years before the blood-draw year. All are
# standardised in S1 (mean 0, SD 1), women and men together.
#
# Output  data/derived/aim1v04b_dimensions.rds / .csv.gz          S1, one row per person
#         data/derived/aim1v04b_dictionary.csv                    variable dictionary of both datasets
#         results/aim1/tables/dimension_list.csv                  the dimensions (code, name, domain, level, composition)
#         results/aim1/tables/exposure_distribution.csv           16 single exposures, 13 scales, dimensions; S1 and S2
#         results/aim1/tables/dimension_correlations.csv          dimension pairs, Spearman (S1)
#         results/aim1/supplementary_data/spearman_exposures_dimensions.csv
#             Spearman matrix in S1: 16 single exposures, 13 occupation scales (person means), the dimensions
# Run from the project root:  Rscript code/aim1/04_assemble_dimensions.R

source("code/aim1/_common.R")
X  <- readRDS(dpath("single_exposures.rds"))
IF <- readRDS(dpath("individual_factors.rds"))
OF <- readRDS(dpath("occupation_factors_person.rds"))
si <- fread(file.path(TAB, "individual_fa_factor_summary.csv"))[, level := "individual"]
so <- fread(file.path(TAB, "occupation_fa_summary.csv"))[, level := "occupation"]

# ---- dimension list (protocol 4.5.3), in a fixed display order --------------------------------------
DL <- rbind(si[, .(dim, label, level, domain, cross_domain, domains, marker, marker_label, marker_loading, primary, primary_labels,
                   determinacy = determinacy_tenberge, variance_explained)],
            so[, .(dim, label, level, domain, cross_domain, domains, marker, marker_label, marker_loading, primary, primary_labels,
                   determinacy = determinacy_tenberge, variance_explained)])
DL <- DL[order(match(dim, DIM_NAMES$dim))]
DL[, order := .I]
fwrite(DL, file.path(TAB, "dimension_list.csv"))
DV <- DL$dim
print(DL[, .(dim, label, level, domain, cross_domain, primary_labels)])

Dm <- X[, .(eid, sex, S2, work_years_pre)]
Dm <- merge(Dm, IF, by = "eid", all.x = TRUE)
Dm <- merge(Dm, OF, by = "eid", all.x = TRUE)
setnames(Dm, c("n_imputed_indicators", "n_scored_years"), c("n_imputed_individual", "n_scored_years_occupation"))
for (v in DV) Dm[, (v) := zstd(get(v))]
setcolorder(Dm, c("eid", "sex", "S2", "work_years_pre", DV, "n_imputed_individual", "n_scored_years_occupation"))
saveRDS(Dm, dpath("dimensions.rds"))
fwrite(Dm, dpath("dimensions.csv.gz"))
cat("\nNon-missing dimension values in S1:\n"); print(sapply(Dm[, ..DV], function(x) sum(!is.na(x))))
cat("Complete on all dimensions: S1", Dm[, sum(complete.cases(.SD)), .SDcols = DV], " S2", Dm[S2 == 1, sum(complete.cases(.SD)), .SDcols = DV], "\n")

# ---- correlations: 16 single exposures + 13 occupation scales (person means) + dimensions ------------
M <- merge(X, Dm[, c("eid", DV), with = FALSE], by = "eid")
VV <- c(SINGLE$var, OCC$var, DV)
R <- cor(as.matrix(M[, ..VV]), method = "spearman", use = "pairwise.complete.obs")
fwrite(as.data.table(round(R, 4), keep.rownames = "variable"), file.path(SUP, "spearman_exposures_dimensions.csv"))
cr <- pairs_long(R[DV, DV], "spearman")
setnames(cr, c("v1", "v2"), c("dim1", "dim2"))
cr[, `:=`(n = M[, sum(complete.cases(.SD)), .SDcols = DV], abs_ge_040 = abs(spearman) >= 0.40)]
fwrite(cr, file.path(TAB, "dimension_correlations.csv"))
cat("\nDimension correlations (S1):\n"); print(cr, digits = 2)

# ---- distributions in S1 and S2 -----------------------------------------------------------------------
EVER <- setNames(c(paste0(c(names(AGENTS), "shift", "night"), "_ever"), "unemp_ever"),
                 c(SINGLE$var[1:12], "unemp_years"))
q <- function(x, p) as.numeric(quantile(x, p, na.rm = TRUE, names = FALSE))
ROWS <- rbind(SINGLE[, .(var, label, domain, kind = "single exposure")],
              OCC[, .(var, label, domain, kind = "occupation scale")],
              DL[, .(var = dim, label, domain, kind = "dimension")])
dist <- rbindlist(lapply(list(S1 = M, S2 = M[S2 == 1L]), function(z) rbindlist(lapply(seq_len(nrow(ROWS)), function(i) {
  v <- ROWS$var[i]; x <- z[[v]]; ev <- if (v %in% names(EVER)) z[[EVER[[v]]]] else NULL
  data.table(var = v, label = ROWS$label[i], domain = ROWS$domain[i], kind = ROWS$kind[i], n_total = nrow(z),
             n_nonmissing = sum(!is.na(x)), mean = mean(x, na.rm = TRUE), sd = sd(x, na.rm = TRUE),
             p25 = q(x, 0.25), median = q(x, 0.5), p75 = q(x, 0.75), share_zero_pct = 100 * mean(x == 0, na.rm = TRUE),
             ever_pct = if (is.null(ev)) NA_real_ else 100 * mean(ev, na.rm = TRUE),
             n_ever = if (is.null(ev)) NA_integer_ else sum(ev, na.rm = TRUE))
}))), idcol = "sample")
fwrite(dist, file.path(TAB, "exposure_distribution.csv"))
print(dcast(dist[kind == "single exposure"], label ~ sample, value.var = c("ever_pct", "n_ever")), digits = 3)

# ---- dictionary -----------------------------------------------------------------------------------
win <- "calendar years before the baseline blood-draw year"
code_of <- setNames(SINGLE$code, SINGLE$var)
agent_def <- function(lab) c(
  mi = sprintf("%s: mean exposure level over working years with a rating (0 rarely/never, 1 sometimes, 2 often; 'do not know' = missing)", lab),
  cum = sprintf("%s: sum of yearly levels over working years (level x years)", lab),
  ever = sprintf("%s: any working year with level >= 1 (missing if every working year was 'do not know')", lab),
  rec10 = sprintf("%s: sum of yearly levels over the 10 calendar years before the blood-draw year", lab))
dict <- list()
for (a in names(AGENTS)) {
  v <- paste0(a, "_mi"); dd <- agent_def(label_of(v))
  dict[[a]] <- data.table(variable = paste0(a, "_", names(dd)), code = code_of[[v]], metric = names(dd), definition = unname(dd))
}
bin_def <- list(shift = "Shift work (main job of the year involved shift work)",
                night = "Night shifts (main job involved night or mixed day-night shifts)")
for (b in names(bin_def)) {
  dict[[b]] <- data.table(variable = paste0(b, c("_mi", "_cum", "_ever", "_rec10")), code = code_of[[paste0(b, "_mi")]],
                          metric = c("mi", "cum", "ever", "rec10"),
                          definition = paste0(bin_def[[b]], c(": share of working years", ": number of working years", ": any working year",
                                                               ": working years within the 10 calendar years before the blood-draw year")))
}
dict$rest <- data.table(
  variable = c("hours_mi", "occ_changes", "age_first_job", "unemp_years", "unemp_ever",
               "dk_share", "hours_banded_share", "coverage", "ever_concurrent_jobs", "sick_gap_years",
               "eid", "sex", "yob", "blood_year", "age_blood", "S2", "work_years_pre"),
  code = c("B4", "C2", "C4", "C5", "C5", rep("quality", 5), rep("design", 7)),
  metric = c("mean", "count", "years", "years", "ever", rep("", 12)),
  definition = c("Mean weekly hours of the main job over working years (exact report, else band midpoint; 'over 40' = 48 h)",
                 "Adjacent working years whose main-job SOC2000 codes differ", "Age at the start of the first job that started before the blood-draw year",
                 "Years in unemployment gaps", "Any year in an unemployment gap",
                 "Share of agent ratings answered 'do not know'", "Share of working years whose hours came from a band, not an exact report",
                 "Person-years in the panel / years from age 16 to career end (whole history, not only before the blood draw)",
                 "Any working year with two overlapping jobs", "Years in sickness/disability gaps (health-related; not an exposure)",
                 "Participant ID", "Sex (field 31)", "Year of birth", "Calendar year of the baseline blood draw (field 53)",
                 "Age at the blood draw, years", "In S2 (Olink instance 0)", "Working years before the blood-draw year"))
dict$occ <- data.table(variable = OCC$var, code = "occupation scale", metric = "mean",
                       definition = sprintf("%s of the main job's SOC2000 code, mean over working years with a value%s", OCC$label,
                                            fifelse(OCC$scale == "camsis", " (mean of the male and female CAMSIS scores)", "")))
dict <- rbindlist(dict, fill = TRUE)[, dataset := paste0(PFX, "single_exposures")]
dict <- rbind(dict, data.table(
  variable = c(DV, "n_imputed_individual", "n_scored_years_occupation"), code = c(rep("dimension", length(DV)), "quality", "quality"),
  metric = c(rep("SD in S1", length(DV)), "count", "count"),
  definition = c(sprintf("%s: %s-level factor (ten Berge score%s); primary indicators %s", DL$label, DL$level,
                         fifelse(DL$level == "occupation", " of the occupation, mean over working years", ""), DL$primary_labels),
                 "Individual-level indicators set to the mean when scoring", "Working years with an occupation score (SOC2000 code in the 351 scored unit groups)"),
  dataset = paste0(PFX, "dimensions")))
dict[, window := fifelse(variable %in% c("eid", "sex", "yob", "blood_year", "age_blood", "S2", "coverage"), "", win)]
fwrite(dict, dpath("dictionary.csv"))
cat("\nDictionary rows:", nrow(dict), "\n")
