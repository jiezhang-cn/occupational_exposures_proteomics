# Part 3 (protocol v0.4, section 6.7.1; revision of 2026-11-30), step 8b. Proportional-hazards check of the score-outcome models.
#
# Application set, main score, sexes pooled: for each outcome, coxph(Surv(entry, exit, event) ~ score + strata(stratum))
# with stratum = assessment centre x sex (ethnic group and qualification omitted; they hardly change the score
# coefficient), cox.zph with the Kaplan-Meier time transform. When the score term has P < 0.05, HRs for the first 5 years
# of follow-up and after 5 years (time since blood draw, survSplit) are reported.
# Output  results/aim3/score/zph.csv
# Run from the project root:  Rscript code/aim3/08b_zph.R

suppressPackageStartupMessages({library(data.table); library(survival)})
d <- fread("results/aim3/score/zph_input.csv.gz")
out <- list()
for (o in unique(d$outcome)) {
  x <- d[outcome == o]
  f <- coxph(Surv(entry, exit, event) ~ score + strata(stratum), data = x, ties = "breslow")
  z <- cox.zph(f, transform = "km")
  row <- data.table(outcome = o, zph_chisq = z$table["score", "chisq"], zph_p = z$table["score", "p"],
                    hr_0_5 = NA_real_, lo_0_5 = NA_real_, hi_0_5 = NA_real_, hr_5plus = NA_real_, lo_5plus = NA_real_, hi_5plus = NA_real_)
  if (z$table["score", "p"] < 0.05) {
    x[, fu := exit - entry]
    sp <- survSplit(Surv(fu, event) ~ ., data = as.data.frame(x[, .(fu, event, score, stratum, entry)]), cut = 5, episode = "period")
    sp$tstart_age <- sp$entry + sp$tstart; sp$tstop_age <- sp$entry + sp$fu
    f2 <- coxph(Surv(tstart_age, tstop_age, event) ~ score:strata(period) + strata(stratum), data = sp, ties = "breslow")
    ci <- exp(confint(f2)); b <- exp(coef(f2))
    row[, `:=`(hr_0_5 = b[1], lo_0_5 = ci[1, 1], hi_0_5 = ci[1, 2], hr_5plus = b[2], lo_5plus = ci[2, 1], hi_5plus = ci[2, 2])]
  }
  out[[o]] <- row
}
Z <- rbindlist(out); fwrite(Z, "results/aim3/score/zph.csv")
print(Z[, .(outcome, zph_p = signif(zph_p, 2), hr_0_5 = round(hr_0_5, 2), hr_5plus = round(hr_5plus, 2))])
