# Shared settings and factor-analysis helpers for Aim 1 (protocol v0.4, section 4, revision of 2026-11-29).
# Sourced, not run. Every analysis in this part pools women and men (protocol 4.1).
suppressPackageStartupMessages({library(data.table); library(MASS)})
D   <- "data/derived"
PFX <- "aim1v04b_"                     # derived-data prefix of this revision (the 2026-11-28 run used aim1v04_)
OUT <- "results/aim1"
TAB <- file.path(OUT, "tables")
SUP <- file.path(OUT, "supplementary_data")
for (p in c(TAB, SUP, file.path(OUT, "figures"))) dir.create(p, recursive = TRUE, showWarnings = FALSE)
dpath <- function(name) file.path(D, paste0(PFX, name))
SEED <- 20261129L

DOMAINS <- c("Physicochemical agents", "Working time", "Employment trajectory",
             "Occupational status", "Physical load", "Psychosocial")

# ---- the 16 single exposures (protocol 4.5.1; codes of the 2026-11-28 version kept, B3 C1 C3 C6 deleted) --
AGENTS <- c(noise = "noisy", cold = "cold", heat = "hot", dust = "dusty", fumes = "fumes",
            paints = "paints", asbestos = "asbestos", diesel = "diesel", pesticides = "pesticides",
            shs = "cigarette")                                    # A1-A10; value = panel stem
SINGLE <- data.table(
  code   = c(paste0("A", 1:10), "B1", "B2", "B4", "C2", "C4", "C5"),
  var    = c(paste0(names(AGENTS), "_mi"), "shift_mi", "night_mi", "hours_mi", "occ_changes", "age_first_job", "unemp_years"),
  label  = c("Noise", "Cold", "Heat", "Dust", "Chemical fumes", "Paints, thinners, glues", "Asbestos",
             "Diesel exhaust", "Pesticides", "Second-hand smoke", "Shift work", "Night shifts", "Weekly hours",
             "Occupation changes", "Age at first job", "Unemployment"),
  domain = DOMAINS[c(rep(1, 10), 2, 2, 2, 3, 3, 3)],
  efa    = c(rep(TRUE, 14), FALSE, FALSE),
  zero_heavy = c(rep(TRUE, 12), FALSE, FALSE, FALSE, TRUE))      # shown as share exposed rather than a density

# ---- the 13 occupation-level scales (protocol 4.3.3) -----------------------------------------------
OCC <- data.table(
  scale  = c("camsis", "isei", "siops", "log_pay_hourly", "complexity",
             "static_strength", "dynamic_strength", "handling", "standing", "walking", "sitting",
             "job_control", "time_pressure"),
  label  = c("CAMSIS", "ISEI", "SIOPS", "Hourly pay (log)", "Cognitive complexity",
             "Static strength", "Dynamic strength", "Handling objects", "Standing", "Walking", "Sitting",
             "Job control", "Time pressure"),
  domain = DOMAINS[c(4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 6, 6)])
OCC[, var := paste0("occ_", scale)]                               # person-level working-year mean

# All 29 exposure variables with label and domain, in protocol order.
EXPOSURES <- rbind(SINGLE[, .(var, label, domain, level = "individual")],
                   OCC[, .(var, label, domain, level = "occupation")])
exp_row   <- function(v) { i <- match(v, EXPOSURES$var); j <- match(paste0("occ_", v), EXPOSURES$var); ifelse(is.na(i), j, i) }
label_of  <- function(v) EXPOSURES$label[exp_row(v)]           # accepts "occ_camsis" or "camsis"
domain_of <- function(v) EXPOSURES$domain[exp_row(v)]

# ---- factor analysis -----------------------------------------------------------------------------
# Iterated principal-axis factoring; communalities start at the SMC and are capped at 0.995, so a
# communality at the cap marks a Heywood case. Iterates until the largest change in a communality is
# < 1e-7; a solution that has not converged after 50,000 iterations is flagged and not adopted.
HEYWOOD <- 0.995
PAF_MAXIT <- 50000L
paf <- function(R, k, iter = PAF_MAXIT, tol = 1e-7) {
  h <- pmin(pmax(1 - 1 / diag(ginv(R)), 0.05), HEYWOOD)
  conv <- FALSE
  for (i in seq_len(iter)) {
    Rr <- R; diag(Rr) <- h
    e <- eigen(Rr, symmetric = TRUE)
    L <- e$vectors[, seq_len(k), drop = FALSE] %*% diag(sqrt(pmax(e$values[seq_len(k)], 0)), k)
    hn <- pmin(rowSums(L^2), HEYWOOD)
    if (max(abs(hn - h)) < tol) { conv <- TRUE; break }
    h <- hn
  }
  rownames(L) <- rownames(R); attr(L, "iterations") <- i; attr(L, "converged") <- conv; L
}
# Promax (m = 3); returns pattern loadings and factor correlations, factors ordered by variance.
oblique <- function(L) {
  if (ncol(L) == 1L) {
    L <- L * sign(sum(L)); colnames(L) <- "F1"
    return(list(L = L, Phi = matrix(1, 1, 1, dimnames = list("F1", "F1"))))
  }
  p <- promax(L, m = 3); Lp <- unclass(p$loadings); U <- p$rotmat
  Phi <- solve(t(U) %*% U)
  s <- sign(colSums(Lp^3)); s[s == 0] <- 1
  Lp <- sweep(Lp, 2, s, `*`); Phi <- Phi * outer(s, s)
  o <- order(-colSums(Lp^2)); Lp <- Lp[, o, drop = FALSE]; Phi <- Phi[o, o, drop = FALSE]
  colnames(Lp) <- rownames(Phi) <- colnames(Phi) <- paste0("F", seq_len(ncol(Lp)))
  list(L = Lp, Phi = Phi)
}
efa <- function(R, k) {
  L <- paf(R, k)
  c(oblique(L), list(h2 = rowSums(L^2), iterations = attr(L, "iterations"), converged = attr(L, "converged")))
}
# Horn's parallel analysis on principal-component eigenvalues (95th percentile of random normal data).
parallel_k <- function(R, n, reps = 200, q = 0.95) {
  p <- ncol(R); n <- as.integer(n)
  ev <- replicate(reps, eigen(cor(matrix(rnorm(n * p), n, p)), symmetric = TRUE, only.values = TRUE)$values)
  thr <- apply(ev, 1, quantile, q)
  obs <- eigen(R, symmetric = TRUE, only.values = TRUE)$values
  list(k = sum(cumprod(obs > thr)), obs = obs, thr = thr)
}
# Velicer's minimum average partial test (original squared partial correlations).
velicer_map <- function(R, kmax = min(10, ncol(R) - 2)) {
  p <- ncol(R); e <- eigen(R, symmetric = TRUE); L <- e$vectors %*% diag(sqrt(pmax(e$values, 0)))
  f <- c((sum(R^2) - p) / (p * (p - 1)), vapply(seq_len(kmax), function(m) {
    C <- R - L[, seq_len(m), drop = FALSE] %*% t(L[, seq_len(m), drop = FALSE])
    d <- diag(1 / sqrt(pmax(diag(C), 1e-12))); Cs <- d %*% C %*% d
    (sum(Cs^2) - p) / (p * (p - 1)) }, 0))
  which.min(f) - 1L
}
tucker <- function(A, B) crossprod(A, B) / sqrt(outer(colSums(A^2), colSums(B^2)))
match_to <- function(C) {                       # greedy one-to-one matching of rows to columns on |C|
  k <- nrow(C); m <- integer(k); A <- abs(C)
  for (i in seq_len(k)) { ij <- which(A == max(A), arr.ind = TRUE)[1, ]; m[ij[1]] <- ij[2]; A[ij[1], ] <- -1; A[, ij[2]] <- -1 }
  m
}
# Congruence of each factor of A with its matched factor of B (absolute value).
matched_congruence <- function(A, B) { C <- tucker(A, B); m <- match_to(C); abs(C[cbind(seq_len(ncol(A)), m)]) }
# Align solution f to reference loadings Lref (column order and sign).
align_to <- function(f, Lref) {
  C <- tucker(Lref, f$L); m <- match_to(C); s <- sign(C[cbind(seq_len(ncol(Lref)), m)])
  L <- sweep(f$L[, m, drop = FALSE], 2, s, `*`); Phi <- f$Phi[m, m, drop = FALSE] * outer(s, s)
  colnames(L) <- rownames(Phi) <- colnames(Phi) <- colnames(Lref)
  list(L = L, Phi = Phi, h2 = f$h2, congruence = abs(C[cbind(seq_len(ncol(Lref)), m)]), converged = f$converged)
}
# Protocol 4.5.3: each factor is identified by its marker (indicator with the largest |loading|); primary
# indicators have |loading| >= 0.30; the factor belongs to the domain of its primary indicators. When the
# primary indicators span domains, the factor is flagged cross-domain and assigned to the domain holding the
# largest share of its primary squared loadings. Orientation is the usual EFA convention set in oblique()
# (the sum of cubed loadings is positive, i.e. most of the variance points the positive way), so a marker
# can load negatively.
#
# Names. Markers are data-driven; the names below are the construct names proposed for the markers found
# in the 2026-11-29 run and are part of the PI's judgement under criterion 4 (pending). If a run yields a
# marker not listed here, the final-solution scripts stop so that the factor is named by a person.
LAMBDA_MIN <- 0.30
DIM_NAMES <- data.table(
  marker = c("heat_mi", "fumes_mi", "shift_mi", "siops", "sitting"),                       # display order
  dim    = c("dim_environment", "dim_chemical", "dim_shift", "dim_status", "dim_physical"),
  label  = c("Physical environment", "Chemical agents", "Shift work", "Occupational status", "Physical load"))
name_factors <- function(f, final = FALSE) {
  L <- f$L; Phi <- f$Phi
  mk <- rownames(L)[apply(abs(L), 2, which.max)]
  if (final) {
    if (!all(mk %in% DIM_NAMES$marker)) stop("unnamed marker(s): ", paste(setdiff(mk, DIM_NAMES$marker), collapse = ", "),
                                             "; add a name to DIM_NAMES in _common.R")
    nm <- DIM_NAMES$dim[match(mk, DIM_NAMES$marker)]
  } else nm <- make.unique(paste0("F_", sub("^occ_", "", sub("_mi$", "", mk))), sep = "_")
  colnames(L) <- rownames(Phi) <- colnames(Phi) <- nm
  info <- rbindlist(lapply(seq_along(nm), function(j) {
    prim <- rownames(L)[abs(L[, j]) >= LAMBDA_MIN]
    prim <- prim[order(-abs(L[prim, j]))]
    ss <- tapply(L[prim, j]^2, domain_of(prim), sum)
    data.table(dim = nm[j], label = if (final) DIM_NAMES$label[match(mk[j], DIM_NAMES$marker)] else label_of(mk[j]),
               marker = mk[j], marker_label = label_of(mk[j]), marker_loading = L[mk[j], j],
               primary = paste(prim, collapse = ";"),
               primary_labels = paste(sprintf("%s %s", label_of(prim), sprintf("%.2f", L[prim, j])), collapse = "; "),
               domain = names(ss)[which.max(ss)], cross_domain = length(ss) > 1L,
               domains = paste(sprintf("%s %.0f%%", names(ss), 100 * ss / sum(ss))[order(-ss)], collapse = "; "))
  }))
  list(L = L, Phi = Phi, h2 = f$h2, info = info, iterations = f$iterations, converged = f$converged)
}
msq <- function(M) { e <- eigen(M, symmetric = TRUE); e$vectors %*% diag(sqrt(pmax(e$values, 0)), nrow(M)) %*% t(e$vectors) }
# Factor-score weights for standardised indicators: regression (Thurstone) or correlation-preserving
# (ten Berge et al. 1999). Weights are rescaled so that each score has unit variance under R.
score_weights <- function(R, L, Phi, method = c("tenberge", "regression")) {
  method <- match.arg(method); Ri <- ginv(R)
  if (method == "regression") W <- Ri %*% L %*% Phi
  else { Ph <- msq(Phi); Ls <- L %*% Ph; W <- Ri %*% Ls %*% solve(msq(t(Ls) %*% Ri %*% Ls)) %*% Ph }
  W <- sweep(W, 2, sqrt(diag(t(W) %*% R %*% W)), "/")
  dimnames(W) <- dimnames(L); W
}
score_cor <- function(W, R) { V <- t(W) %*% R %*% W; d <- 1 / sqrt(diag(V)); V * outer(d, d) }
determinacy <- function(W, R, L, Phi) diag(t(W) %*% L %*% Phi) / sqrt(diag(t(W) %*% R %*% W))
# Long table of the upper triangle of a square matrix.
pairs_long <- function(M, value = "value") {
  ij <- which(upper.tri(M), arr.ind = TRUE)
  setnames(data.table(v1 = rownames(M)[ij[, 1]], v2 = colnames(M)[ij[, 2]], x = M[ij]), "x", value)[]
}

# ---- misc ----------------------------------------------------------------------------------------
nscore <- function(x) { r <- rank(x, na.last = "keep"); qnorm((r - 0.5) / sum(!is.na(x))) }
wnscore <- function(x, w) { o <- order(x); p <- numeric(length(x)); p[o] <- (cumsum(w[o]) - w[o] / 2) / sum(w); qnorm(p) }
zstd <- function(x) (x - mean(x, na.rm = TRUE)) / sd(x, na.rm = TRUE)
wstd <- function(v, w) { m <- weighted.mean(v, w); (v - m) / sqrt(weighted.mean((v - m)^2, w)) }
fisher_ci <- function(r, n) {                    # Spearman: Fieller-Hartley-Pearson SE on the z scale
  z <- atanh(r); se <- sqrt(1.06 / (n - 3)); c(lo = tanh(z - 1.96 * se), hi = tanh(z + 1.96 * se))
}
