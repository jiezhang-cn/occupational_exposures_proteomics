# Aim 1, step 5. Validity checks (protocol v0.4 revised 2026-11-29, section 4.7), women and men together
#
# (a) Construct validity of the occupation-level scales: scale values assigned to the baseline occupation
#     (field 20277, SOC2000) and compared (Spearman) with the baseline job items of the same visit, in all
#     UK Biobank participants with a baseline SOC2000 code and an answer to the item (section 4.2.2):
#     physical-load scales vs 816, 806; status scales vs 738, 6138; psychosocial scales vs 4537.
# (b) Dimensions vs baseline items, in S1 members in paid employment at baseline (6142). Each dimension is
#     paired with the items that match the content of its primary indicators (|loading| >= 0.30):
#     agents -> 4825, 816; shift and night shifts -> 826, 3426; weekly hours -> 767; status scales -> 738,
#     6138, 845; physical-load scales -> 816, 806; job control, time pressure -> 4537.
# Individual-level replication (halves, birth cohorts) and occupation-level stability are in steps 2-3.
#
# Baseline items: 816 heavy manual work, 806 walking/standing (1 never/rarely ... 4 always); 826 shift work;
# 3426 night shifts (asked only of shift workers; non-shift workers set to "never"); 767 weekly hours;
# 4825 noisy workplace (0 no, 1 < 1 year, 2 1-5 years, 3 > 5 years); 738 household income (1-5);
# 6138 highest qualification (rank 0-6); 845 age completed full-time education; 4537 job satisfaction
# (coded 1 extremely happy ... 6 extremely unhappy, i.e. higher = less satisfied).
#
# Output  results/aim1/tables/validity_scales.csv, validity_dimensions.csv
# Run from the project root:  Rscript code/aim1/05_validity.R

source("code/aim1/_common.R")
bl <- readRDS(file.path(D, "baseline_v1.rds"))
bl[, job_night0 := fifelse(!is.na(job_shift) & job_shift == 1, 1, job_night)]
ITEMS <- c(job_heavy = "Heavy manual work (816)", job_walkstand = "Walking or standing (806)",
           job_shift = "Shift work (826)", job_night0 = "Night shifts (3426)", job_hours_base = "Weekly hours (767)",
           noisy_work_base = "Noisy workplace (4825)", hh_income = "Household income (738)",
           edu_rank = "Highest qualification (6138)", age_left_edu = "Age left education (845)",
           job_dissatisfaction = "Job dissatisfaction (4537)")
cor_row <- function(x, y) {
  ok <- !is.na(x) & !is.na(y); n <- sum(ok); r <- cor(x[ok], y[ok], method = "spearman"); ci <- fisher_ci(r, n)
  data.table(n = n, spearman = r, ci_lo = ci[["lo"]], ci_hi = ci[["hi"]])
}

# ---- (a) occupation-level scales at the baseline occupation --------------------------------------
OT <- fread(dpath("occupation_table.csv"))
B <- merge(bl[!is.na(soc_base), c("eid", "soc_base", names(ITEMS)), with = FALSE], OT, by.x = "soc_base", by.y = "soc4", all.x = TRUE)
SCG <- list(
  physical = list(scales = OCC[domain == "Physical load", scale], items = c("job_heavy", "job_walkstand")),
  status = list(scales = OCC[domain == "Occupational status", scale], items = c("hh_income", "edu_rank")),
  psychosocial = list(scales = OCC[domain == "Psychosocial", scale], items = "job_dissatisfaction"))
va <- rbindlist(lapply(names(SCG), function(g) rbindlist(lapply(SCG[[g]]$scales, function(s) rbindlist(lapply(SCG[[g]]$items, function(it)
  cbind(data.table(group = g, scale = s, label = label_of(s), item = it, item_label = ITEMS[[it]]), cor_row(B[[s]], B[[it]]))))))))
fwrite(va, file.path(TAB, "validity_scales.csv"))
options(width = 200); print(va[, .(group, scale, item, n, spearman = round(spearman, 3))], nrows = 50)

# ---- (b) dimensions vs baseline items, S1 members employed at baseline -----------------------------
IND_ITEMS <- c(setNames(rep(list(c("noisy_work_base", "job_heavy")), 10), SINGLE$var[1:10]),
               shift_mi = list(c("job_shift", "job_night0")), night_mi = list(c("job_shift", "job_night0")),
               hours_mi = list("job_hours_base"),
               setNames(rep(list(c("hh_income", "edu_rank", "age_left_edu")), 5), OCC[domain == "Occupational status", scale]),
               setNames(rep(list(c("job_heavy", "job_walkstand")), 6), OCC[domain == "Physical load", scale]),
               job_control = list("job_dissatisfaction"), time_pressure = list("job_dissatisfaction"))
ITEM_ORDER <- names(ITEMS)
DL <- fread(file.path(TAB, "dimension_list.csv"))
PAIRS <- rbindlist(lapply(seq_len(nrow(DL)), function(i) {
  it <- unique(unlist(IND_ITEMS[strsplit(DL$primary[i], ";")[[1]]]))
  data.table(dim = DL$dim[i], item = it[order(match(it, ITEM_ORDER))])
}))
Dm <- readRDS(dpath("dimensions.rds"))
E <- merge(Dm, bl[emp_paid == 1L, c("eid", names(ITEMS)), with = FALSE], by = "eid")
vd <- rbindlist(lapply(seq_len(nrow(PAIRS)), function(i) {
  p <- PAIRS[i]
  cbind(data.table(dim = p$dim, label = DL[dim == p$dim, label], item = p$item, item_label = ITEMS[[p$item]]), cor_row(E[[p$dim]], E[[p$item]]))
}))
fwrite(vd, file.path(TAB, "validity_dimensions.csv"))
cat(sprintf("\nS1 in paid employment at baseline: %d (women %d, men %d)\n", nrow(E), E[sex == "Female", .N], E[sex == "Male", .N]))
print(vd[, .(label, item_label, n, spearman = round(spearman, 3))])
