# Aim 2 (protocol v0.4, section 5.4.2), step 4b. Multiple imputation of covariates, sexes pooled.
#
# m = 5 imputed sets in the main analysis set, women and men together with sex in the imputation model. A second,
# separate imputation in the sensitivity set "ext" (all five dimensions, any number of missing assays; 5.8) is
# used only by that sensitivity analysis, so the main analysis uses an imputation fitted in the main set alone.
# Pooling with Rubin's rules happens in the engine.
# Imputed: ethnic group, highest qualification (M0/M1); smoking status, pack-years, alcohol frequency, BMI, IPAQ
# group, Townsend index, household income (lifestyle / socioeconomic sensitivity analysis).
# Imputation model: the imputed variables, sex, age, in work in the blood-draw year, D1-D5, and 10 protein
# principal components (04a); no single protein.
# Methods: ethnic group and smoking status multinomial (polyreg); the ordered categories and continuous variables
# predictive mean matching on their codes (proportional-odds models were too slow in the pre-analysis).
#
# Output  data/derived/aim2v04b_covar_mi.csv.gz   set, imp, eid, imputed variables
#         results/aim2/tables/covariate_missingness.csv
# Run from the project root:  Rscript code/aim2/04b_impute_covariates.R

suppressPackageStartupMessages({library(data.table); library(mice)})
D <- "data/derived"; TAB <- "results/aim2/tables"
fr <- readRDS(file.path(D, "aim2v04b_frame.rds"))
pcs <- fread(file.path(D, "aim2v04b_protein_pcs.csv"), colClasses = c(eid = "character"))
IMP <- c("ethnic4", "edu_rank", "smoking", "pack_years", "alcohol_freq", "bmi", "ipaq", "townsend", "hh_income")
AUX <- c("female", "age_blood", "working_at_blood", paste0("x_D", 1:5), paste0("ppc", 1:10))
miss <- rbindlist(lapply(c("main", "ext"), function(s) {
  d <- fr[get(s) == 1L]
  data.table(set = s, covariate = IMP, n = nrow(d), n_missing = colSums(is.na(d[, ..IMP])), pct = round(100 * colMeans(is.na(d[, ..IMP])), 2),
             pct_women = round(100 * colMeans(is.na(d[sex == "Female", ..IMP])), 2), pct_men = round(100 * colMeans(is.na(d[sex == "Male", ..IMP])), 2))
}))
fwrite(miss, file.path(TAB, "covariate_missingness.csv")); print(miss)

out <- list()
for (s in c("main", "ext")) {
  f <- merge(fr[get(s) == 1L], pcs[set == s, !"set"], by = "eid", sort = FALSE)
  stopifnot(nrow(f) == fr[get(s) == 1L, .N])
  d <- as.data.frame(f[, c(IMP, AUX), with = FALSE])
  d$ethnic4 <- factor(d$ethnic4); d$smoking <- factor(d$smoking)
  meth <- make.method(d); meth[] <- ""
  meth[c("ethnic4", "smoking")] <- "polyreg"
  meth[c("edu_rank", "alcohol_freq", "ipaq", "hh_income", "pack_years", "bmi", "townsend")] <- "pmm"
  t0 <- Sys.time()
  imp <- mice(d, m = 5, method = meth, maxit = 10, seed = 20261130, printFlag = FALSE)
  cat(s, "imputation:", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")
  out[[s]] <- rbindlist(lapply(1:5, function(k) {
    z <- as.data.table(complete(imp, k))[, ..IMP]
    z[, names(z) := lapply(.SD, function(v) if (is.factor(v)) as.character(v) else v)]
    z[smoking == "0", pack_years := 0]
    cbind(set = s, imp = k, eid = f$eid, z)
  }))
}
mi <- rbindlist(out); stopifnot(!anyNA(mi))
fwrite(mi, file.path(D, "aim2v04b_covar_mi.csv.gz"))
cat("imputed rows:", nrow(mi), "\n")
