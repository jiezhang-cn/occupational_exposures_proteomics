# Aim 1, step 3. Occupation-level exploratory factor analysis (protocol v0.4 revised 2026-11-29, 4.6.2)
#
# Input   13 occupation scales for the SOC2000 unit groups with every scale (351 of 353; the two
#         armed-forces codes have no O*NET value). CAMSIS = mean of the male and female scores.
# Weights S1 working person-years before the blood-draw year in each unit group, women and men together.
# Method  weighted rank-normal transformation of each scale, weighted correlation matrix, principal-axis
#         factoring iterated to convergence, promax (m = 3).
# Number of factors: start at the weighted parallel analysis (n = effective sample size, 95th percentile,
#         200 simulations). If any factor fails criteria 2-4 of 4.6.1 (>= 2 scales with |loading| >= 0.30;
#         no Heywood case; interpretable) or PAF does not converge, drop one factor and re-estimate, until all
#         hold. Criteria 2, 3 and convergence are applied here; criterion 4 is the PI's judgement (pending).
# Scores  ten Berge weights at occupation level, standardised with person-year weights; each person's value
#         is the mean over working years before the blood-draw year of the occupation score.
# Stability: the unweighted solution (each unit group once), Tucker congruence with the main solution.
#
# Output  data/derived/aim1v04b_occupation_factors_person.rds    raw person means per S1 member
#         results/aim1/supplementary_data/occupation_scales_factors_soc2000.csv   353 codes x 13 scales + scores
#         results/aim1/supplementary_data/occupation_fa_loadings_weights.csv, occupation_fa_factor_correlations.csv
#         results/aim1/supplementary_data/occupation_fa_candidates.csv            loadings of every k tried
#         results/aim1/tables/occupation_fa_nfactors.csv, occupation_fa_summary.csv
# Run from the project root:  Rscript code/aim1/03_occupation_fa.R

source("code/aim1/_common.R")
set.seed(SEED)
SC <- OCC$scale
OT <- fread(dpath("occupation_table.csv"))
X <- readRDS(dpath("single_exposures.rds"))[, .(eid, blood_year)]
A <- readRDS(file.path(D, "wh_annual.rds"))[le_career_end == 1L & in_job == 1L & eid %in% X$eid, .(eid, year, soc4)]
A[X, blood_year := i.blood_year, on = "eid"]
A <- A[year < blood_year & !is.na(soc4)]
py_all <- A[, .(py = .N), by = soc4]

prep <- function(py) {
  O <- merge(OT, py, by = "soc4")
  O <- O[complete.cases(O[, ..SC]) & py > 0]
  Zo <- sapply(SC, function(v) wnscore(O[[v]], O$py))
  cw <- cov.wt(Zo, wt = O$py / sum(O$py), cor = TRUE)
  Zo <- sweep(sweep(Zo, 2, cw$center), 2, sqrt(diag(cw$cov)), `/`)
  R <- cw$cor; dimnames(R) <- list(SC, SC)
  list(O = O, Zo = Zo, R = R, neff = sum(O$py)^2 / sum(O$py^2))
}
M <- prep(py_all)
pa <- parallel_k(M$R, round(M$neff)); k_map <- velicer_map(M$R)
cat(sprintf("%d unit groups, %s working person-years, effective n %.1f; weighted parallel analysis k = %d, MAP k = %d\n",
            nrow(M$O), format(sum(M$O$py), big.mark = ","), M$neff, pa$k, k_map))
cat("eigenvalues", sprintf("%.2f", pa$obs[1:6]), "\nPA thresholds", sprintf("%.2f", pa$thr[1:6]), "\n")

# ---- number of factors: from the parallel-analysis result downwards -------------------------------
steps <- list(); cand <- list(); k <- pa$k
repeat {
  f <- efa(M$R, k); nf <- name_factors(f)
  n030 <- colSums(abs(f$L) >= LAMBDA_MIN)
  ok <- f$converged && min(n030) >= 2 && max(f$h2) < HEYWOOD
  cand[[as.character(k)]] <- data.table(k = k, scale = SC, label = label_of(OCC$var), nf$L, h2 = nf$h2)
  steps[[length(steps) + 1]] <- data.table(
    k = k, converged = f$converged, iterations = f$iterations, min_items_030 = min(n030), max_h2 = max(f$h2),
    c2 = min(n030) >= 2, c3 = max(f$h2) < HEYWOOD,
    composition = paste(sprintf("%s [%s]", nf$info$marker_label, gsub("_", " ", nf$info$primary_labels)), collapse = " | "),
    decision = if (ok) "carried forward (criteria 2, 3 met; 4 pending)" else "fails; one factor fewer")
  if (ok || k == 1L) break
  k <- k - 1L
}
NF <- rbindlist(steps)[, `:=`(k_parallel = pa$k, k_map = k_map, effective_n = M$neff, n_unit_groups = nrow(M$O))]
fwrite(NF, file.path(TAB, "occupation_fa_nfactors.csv"))
fwrite(rbindlist(cand, fill = TRUE), file.path(SUP, "occupation_fa_candidates.csv"))
options(width = 250); print(NF[, .(k, converged, iterations, min_items_030, max_h2, decision)], digits = 3)
for (i in seq_len(nrow(NF))) cat(sprintf("k = %d: %s\n", NF$k[i], NF$composition[i]))
K <- NF[.N, k]

# ---- final solution -------------------------------------------------------------------------------
f <- name_factors(efa(M$R, K), final = TRUE); stopifnot(f$converged)
W  <- score_weights(M$R, f$L, f$Phi, "tenberge")
Wr <- score_weights(M$R, f$L, f$Phi, "regression")
Fo  <- apply(M$Zo %*% W, 2, wstd, w = M$O$py)
For <- apply(M$Zo %*% Wr, 2, wstd, w = M$O$py)
r_b_vs_r <- diag(cov.wt(cbind(Fo, For), wt = M$O$py / sum(M$O$py), cor = TRUE)$cor[seq_len(K), K + seq_len(K), drop = FALSE])

U <- prep(OT[, .(soc4, py = 1)])
fu <- efa(U$R, K); au <- align_to(fu, f$L)
summ <- data.table(dim = colnames(f$L), n_unit_groups = nrow(M$O), effective_n = M$neff, k_parallel = pa$k, k_map = k_map,
                   iterations = f$iterations, determinacy_tenberge = determinacy(W, M$R, f$L, f$Phi),
                   determinacy_regression = determinacy(Wr, M$R, f$L, f$Phi), r_tenberge_vs_regression_scores = r_b_vs_r,
                   congruence_unweighted = au$congruence, unweighted_converged = fu$converged,
                   n_items_030 = colSums(abs(f$L) >= LAMBDA_MIN), variance_explained = colSums(f$L^2) / length(SC))
summ <- merge(f$info, summ, by = "dim", sort = FALSE)
fwrite(summ, file.path(TAB, "occupation_fa_summary.csv"))
phi <- merge(merge(pairs_long(f$Phi, "latent"), pairs_long(score_cor(W, M$R), "score_tenberge")),
             pairs_long(score_cor(Wr, M$R), "score_regression"))
setnames(phi, c("v1", "v2"), c("dim1", "dim2"))
fwrite(phi, file.path(SUP, "occupation_fa_factor_correlations.csv"))
fwrite(rbind(data.table(quantity = "loading", scale = SC, label = OCC$label, f$L, h2 = f$h2),
             data.table(quantity = "tenberge_weight", scale = SC, label = OCC$label, W, h2 = NA_real_),
             data.table(quantity = "loading_unweighted", scale = SC, label = OCC$label, au$L, h2 = au$h2)),
       file.path(SUP, "occupation_fa_loadings_weights.csv"))
cat("\nLoadings:\n"); print(round(cbind(f$L, h2 = f$h2), 2))
cat("ten Berge weights:\n"); print(round(W, 2))
cat("Factor correlations:\n"); print(round(f$Phi, 2))
print(summ[, .(dim, domain, determinacy_tenberge, congruence_unweighted, variance_explained)], digits = 3)

# occupation table (supplementary data): all 353 codes, scales, person-years, factor scores
OS <- merge(OT, py_all, by = "soc4", all.x = TRUE)
OS[is.na(py), py := 0L]
OS <- merge(OS, data.table(soc4 = M$O$soc4, Fo), by = "soc4", all.x = TRUE)
setnames(OS, "py", "person_years_S1_pre")
fwrite(OS, file.path(SUP, "occupation_scales_factors_soc2000.csv"))

# person level: mean over working years before the blood-draw year
pp <- merge(A[, .(eid, soc4)], data.table(soc4 = M$O$soc4, Fo), by = "soc4")[
  , c(lapply(.SD, mean), list(n_scored_years = .N)), by = eid, .SDcols = colnames(f$L)]
saveRDS(pp, dpath("occupation_factors_person.rds"))
cat(sprintf("\nPersons with occupation scores: %d of %d S1 members\n", nrow(pp), nrow(X)))

# SOC2000 -> O*NET-SOC weights (protocol 4.3.4), published as supplementary data
xw <- fread(file.path(D, "xwalk_soc2000_onetsoc.csv"), colClasses = c(onet = "character"))
stopifnot(xw[, abs(sum(weight) - 1) < 1e-9, by = soc4]$V1)
fwrite(xw, file.path(SUP, "soc2000_to_onet_weights.csv"))
