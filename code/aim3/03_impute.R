# Part 3 (protocol v0.4, section 6.2; revision of 2026-11-30), step 3. Multiple imputation of the lifestyle /
# socioeconomic block in the atlas set, sexes pooled.
#
# m = 5 imputed sets, women and men together with sex as a variable of the imputation model (6.2). The atlas
# sensitivity analysis uses set 1 only; the score-outcome sensitivity analysis in the application set pools all 5
# with Rubin's rules. The training set (= Part 2 main set) uses the Part 2 imputations
# (data/derived/aim2v04b_covar_mi.csv.gz, set "main").
# Imputed: smoking status, pack-years, alcohol frequency, BMI, IPAQ group, Townsend index, household income;
# ethnic group and highest qualification are auxiliaries only (main models keep a missing category).
# Model: the imputed variables, sex and age at blood draw. polyreg for ethnic group and smoking status,
# predictive mean matching otherwise (as in Part 2).
#
# Output  data/derived/aim3v04b_lifestyle_mi.csv.gz   imp, eid, smoking, pack_years, alcohol_freq, bmi, ipaq, townsend, hh_income
#         results/aim3/tables/covariate_missingness.csv
# Run from the project root:  Rscript code/aim3/03_impute.R

suppressPackageStartupMessages({library(data.table); library(mice)})
D <- "data/derived"; TAB <- "results/aim3/tables"
dir.create(TAB, recursive = TRUE, showWarnings = FALSE)
f <- fread(file.path(D, "aim3v04b_frame.csv.gz"), colClasses = c(eid = "character"))
LIFE <- c("smoking", "pack_years", "alcohol_freq", "bmi", "ipaq", "townsend", "hh_income")
IMP <- c("ethnic4", "edu_rank", LIFE)
f[ethnic4 == "", ethnic4 := NA]
miss <- rbind(data.table(set = "atlas", covariate = IMP, pct_missing = round(100 * colMeans(is.na(f[, ..IMP])), 2)),
              data.table(set = "application", covariate = IMP, pct_missing = round(100 * colMeans(is.na(f[application == 1, ..IMP])), 2)),
              data.table(set = "training", covariate = IMP, pct_missing = round(100 * colMeans(is.na(f[training == 1, ..IMP])), 2)))
fwrite(miss, file.path(TAB, "covariate_missingness.csv")); print(dcast(miss, covariate ~ set, value.var = "pct_missing"))

d <- as.data.frame(f[, c(IMP, "female", "age_blood"), with = FALSE])
d$ethnic4 <- factor(d$ethnic4); d$smoking <- factor(d$smoking)
meth <- make.method(d); meth[] <- ""
meth[c("ethnic4", "smoking")] <- "polyreg"
meth[c("edu_rank", "alcohol_freq", "ipaq", "hh_income", "pack_years", "bmi", "townsend")] <- "pmm"
t0 <- Sys.time()
imp <- mice(d, m = 5, method = meth, maxit = 10, seed = 20261130, printFlag = FALSE)
cat("imputation:", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")
mi <- rbindlist(lapply(1:5, function(k) {
  z <- as.data.table(complete(imp, k))[, ..LIFE]
  z[, smoking := as.integer(as.character(smoking))]
  z[smoking == 0L, pack_years := 0]
  cbind(imp = k, eid = f$eid, z)
}))
stopifnot(!anyNA(mi))
fwrite(mi, file.path(D, "aim3v04b_lifestyle_mi.csv.gz"))
cat("imputed rows:", nrow(mi), "\n")
