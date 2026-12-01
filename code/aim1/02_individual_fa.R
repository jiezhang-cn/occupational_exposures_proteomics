# Aim 1, step 2. Individual-level exploratory factor analysis (protocol v0.4 revised 2026-11-29, 4.6.1)
#
# Input   14 questionnaire indicators (A1-A10, B1, B2, B4, C2; main metric) in S1 members with >= 1
#         working year before the blood-draw year, women and men together. No health outcome or protein
#         enters this script.
# Method  rank-normal scores in S1; Spearman correlations (pairwise); principal-axis factoring iterated to
#         convergence, promax (m = 3). One solution for the whole of S1.
# Number of factors: candidates from the MAP result to the parallel-analysis result (95th percentile,
#         200 simulations). The largest k in that range for which
#         (1) every factor replicates between two random halves (Tucker congruence >= 0.95);
#         (2) every factor has >= 2 indicators with |loading| >= 0.30;
#         (3) no communality reaches the cap (Heywood case);
#         (4) every factor is interpretable: judged by the principal investigator from the loading table
#             (individual_fa_candidates.csv) before any protein or health data are used.
#         Solutions whose PAF has not converged are not adopted.
#         This script applies (1)-(3) and convergence; K below records the k that is carried forward and
#         must be confirmed by the PI's judgement on (4).
# Scores  ten Berge (correlation-preserving) weights; missing indicators set to the mean (0); standardised
#         in S1.
# Also    replication across birth cohorts (< 1950 vs >= 1950) against the full-sample solution.
#
# Output  data/derived/aim1v04b_individual_factors.rds            scores + n imputed
#         results/aim1/tables/individual_fa_nfactors.csv          number-of-factors decision
#         results/aim1/tables/individual_fa_factor_summary.csv    determinacy, replication, composition
#         results/aim1/supplementary_data/individual_fa_candidates.csv          loadings of every candidate k
#         results/aim1/supplementary_data/individual_fa_loadings_weights.csv    final loadings, h2, weights
#         results/aim1/supplementary_data/individual_fa_factor_correlations.csv
# Run from the project root:  Rscript code/aim1/02_individual_fa.R

source("code/aim1/_common.R")
set.seed(SEED)
X <- readRDS(dpath("single_exposures.rds"))[work_years_pre > 0]
V <- SINGLE[efa == TRUE, var]
spR <- function(x) cor(as.matrix(x[, ..V]), method = "spearman", use = "pairwise.complete.obs")

half <- rep("B", nrow(X)); half[sample.int(nrow(X), floor(nrow(X) / 2))] <- "A"
R <- spR(X); RA <- spR(X[half == "A"]); RB <- spR(X[half == "B"])
pa <- parallel_k(R, nrow(X)); k_map <- velicer_map(R)
cat(sprintf("n = %d: parallel analysis k = %d, MAP k = %d\neigenvalues %s\nPA thresholds %s\n", nrow(X), pa$k, k_map,
            paste(sprintf("%.2f", pa$obs[1:8]), collapse = " "), paste(sprintf("%.2f", pa$thr[1:8]), collapse = " ")))
k_lo <- min(k_map, pa$k); k_hi <- max(k_map, pa$k)

# ---- number of factors ----------------------------------------------------------------------------
cand <- list()
eval_k <- function(k) {
  f <- efa(R, k); fa <- efa(RA, k); fb <- efa(RB, k)
  hc <- matched_congruence(fa$L, fb$L)
  nf <- name_factors(f)
  cand[[as.character(k)]] <<- data.table(k = k, indicator = V, label = label_of(V), nf$L, h2 = nf$h2)
  data.table(k = k, in_range = k >= k_lo & k <= k_hi,
             converged = f$converged & fa$converged & fb$converged, iterations = f$iterations,
             half_congruence_min = min(hc),
             min_items_030 = min(colSums(abs(f$L) >= LAMBDA_MIN)), max_h2 = max(f$h2),
             c1 = min(hc) >= 0.95, c2 = min(colSums(abs(f$L) >= LAMBDA_MIN)) >= 2, c3 = max(f$h2) < HEYWOOD,
             composition = paste(sprintf("%s [%s]", nf$info$marker_label, nf$info$primary_labels), collapse = " | "))
}
NF <- rbindlist(lapply(seq(max(1L, k_lo), k_hi + 1L), eval_k))
NF[, pass_1_3 := converged & c1 & c2 & c3]
NF[, failed_criteria := vapply(seq_len(.N), function(i) {
  x <- c(if (!converged[i]) "not converged", c("1", "2", "3")[!c(c1[i], c2[i], c3[i])])
  paste(x, collapse = ",") }, "")]
K_RULE <- NF[in_range & pass_1_3, if (.N) max(k) else NA_integer_]
# K carried forward. Criterion 4 (interpretability) is the PI's judgement and is pending: until it is
# recorded here, K is the largest candidate meeting (1)-(3).
K <- K_RULE
CRIT4 <- "pending: PI judgement of interpretability"
NF[, criterion4 := fifelse(k == K, CRIT4, "")]
NF[, decision := fifelse(!in_range, "outside candidate range",
                 fifelse(k == K, "carried forward (largest k meeting 1-3; 4 pending)",
                 fifelse(pass_1_3, "meets 1-3", "fails")))]
NF[, `:=`(k_map = k_map, k_parallel = pa$k, n = nrow(X))]
fwrite(NF, file.path(TAB, "individual_fa_nfactors.csv"))
fwrite(rbindlist(cand, fill = TRUE), file.path(SUP, "individual_fa_candidates.csv"))
options(width = 250)
print(NF[, .(k, in_range, converged, iterations, half_congruence_min, min_items_030, max_h2, failed_criteria, decision)], digits = 3)
cat("\n"); for (i in seq_len(nrow(NF))) cat(sprintf("k = %d: %s\n", NF$k[i], NF$composition[i]))
stopifnot(!is.na(K))
cat(sprintf("\nLargest k meeting criteria 1-3: %d; carried forward: %d (criterion 4 %s)\n", K_RULE, K, CRIT4))

# ---- final solution, scores -----------------------------------------------------------------------
f <- name_factors(efa(R, K), final = TRUE); stopifnot(f$converged)
W  <- score_weights(R, f$L, f$Phi, "tenberge")
Wr <- score_weights(R, f$L, f$Phi, "regression")
Z <- as.matrix(as.data.table(lapply(X[, ..V], nscore))); nimp <- rowSums(is.na(Z)); Z[is.na(Z)] <- 0
sc <- apply(Z %*% W, 2, zstd)
saveRDS(data.table(eid = X$eid, sc, n_imputed_indicators = nimp), dpath("individual_factors.rds"))

hA <- align_to(efa(RA, K), f$L); hB <- align_to(efa(RB, K), f$L)
coh <- lapply(c(early = "early", late = "late"), function(g) {
  xx <- if (g == "early") X[yob < 1950] else X[yob >= 1950]
  a <- align_to(efa(spR(xx), K), f$L); stopifnot(a$converged)
  list(n = nrow(xx), c = a$congruence)
})
summ <- data.table(dim = colnames(f$L), n = nrow(X), iterations = f$iterations,
                   determinacy_tenberge = determinacy(W, R, f$L, f$Phi),
                   determinacy_regression = determinacy(Wr, R, f$L, f$Phi),
                   congruence_halves = abs(diag(tucker(hA$L, hB$L))),
                   congruence_born_before_1950 = coh$early$c, n_born_before_1950 = coh$early$n,
                   congruence_born_1950_on = coh$late$c, n_born_1950_on = coh$late$n,
                   n_items_030 = colSums(abs(f$L) >= LAMBDA_MIN),
                   variance_explained = colSums(f$L^2) / length(V))
summ <- merge(f$info, summ, by = "dim", sort = FALSE)
fwrite(summ, file.path(TAB, "individual_fa_factor_summary.csv"))
fwrite(rbind(data.table(quantity = "loading", indicator = V, label = label_of(V), f$L, h2 = f$h2[V]),
             data.table(quantity = "tenberge_weight", indicator = V, label = label_of(V), W, h2 = NA_real_)),
       file.path(SUP, "individual_fa_loadings_weights.csv"))
phi <- merge(merge(pairs_long(f$Phi, "latent"), pairs_long(score_cor(W, R), "score_tenberge")),
             pairs_long(score_cor(Wr, R), "score_regression"))
setnames(phi, c("v1", "v2"), c("dim1", "dim2"))
fwrite(phi, file.path(SUP, "individual_fa_factor_correlations.csv"))

cat("\nLoadings (|l| >= 0.30 shown):\n"); L <- round(f$L, 2); L[abs(L) < 0.30] <- NA; print(cbind(L, h2 = round(f$h2, 2)), na.print = "")
cat("\nten Berge weights:\n"); print(round(W, 2))
cat("\n"); print(summ[, .(dim, domain, determinacy_tenberge, congruence_halves, congruence_born_before_1950, congruence_born_1950_on)], digits = 3)
cat("\nFactor correlations (latent vs ten Berge vs regression scores):\n"); print(phi, digits = 2)
cat("\nIndicators imputed per person:\n"); print(table(nimp))
