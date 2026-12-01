# Part 3 (protocol v0.4, sections 6.6.2-6.6.6; revision of 2026-11-30), step 7b. Training target T and elastic-net scores.
#
# Training set, women and men together. For each outer fold k = 1..10 (and k = 0, the whole training set = final
# model), on the outer training rows of the fold matrices from 07a:
#   Step 2   for each D_j (j = 1..5): elastic net (alpha = 0.5), 5-fold cross-fitting with fixed inner folds;
#            lambda at the minimum CV error; the cross-fitted predictions are glmnet's pre-validated fits
#            (keep = TRUE), so no row's prediction uses its own data.
#   Step 3   C = (Dhat'D + D'Dhat) / 2n; v = leading eigenvector (unit length), sign set so that cor(Dv, D1) > 0.
#   Step 4   T = Dv, standardised with the training-row mean and SD; test rows use the same v, mean and SD.
#   Screen   proteins with a nominal (P < 0.05) Pearson correlation with T in the training rows (6.6.3); the same
#            screened set is used by all four algorithms (07c reads it).
#   Score    elastic net on the screened proteins, alpha in {0.1, 0.25, 0.5, 0.75, 1}, lambda at the minimum
#            5-fold CV error (same inner folds), alpha with the lowest CV error; predictions for the test rows.
# Versions main (all 2,916 proteins); xp30 (proteins with an Eldjarn cross-platform rho >= 0.30, 6.6.6);
#          xpall (all Olink proteins with a single-target SomaScan match; sensitivity for the external validation).
# Final model (k = 0) also: selection frequency over 100 random 50% subsamples (screen + elastic net with the
# final alpha, lambda by 5-fold CV), main version (6.6.5 stability).
#
# Output  results/aim3/score/en_folds.csv          fold, version, alpha, lambda, n_screened, n_nonzero, cv_mse, eig1, eig2
#         results/aim3/score/en_v.csv              fold, D1..D5 weights
#         results/aim3/score/en_oof.csv            eid, fold, T, score_main, score_xp30, score_xpall
#         results/aim3/score/en_weights.csv        version, gene, weight (final model; intercept row "(Intercept)")
#         results/aim3/score/en_fold_weights.csv   fold, version, gene, weight (outer folds 1..10; for 07d/07e)
#         results/aim3/score/en_selection_freq.csv gene, freq
#         data/derived/aim3v04b_score/f<k>_T.csv  T (all rows); f<k>_sel_<version>.txt screened protein indices (1-based)
# Run from the project root:  Rscript code/aim3/07b_score_en.R [n_workers]

suppressPackageStartupMessages({library(data.table); library(glmnet); library(parallel)})
D <- "data/derived/aim3v04b_score"; OUT <- "results/aim3/score"
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
P <- as.integer(readLines(file.path(D, "dims.txt")))
genes <- fread("data/derived/aim3v04b_prot_genes.csv")$gene[1:P]
xp <- fread("data/derived/aim3_crossplatform_map.csv")
VERS <- list(main = seq_len(P), xp30 = which(genes %in% xp[xp30 == 1, gene]), xpall = which(genes %in% xp$gene))
ALPHAS <- c(0.1, 0.25, 0.5, 0.75, 1)
SEED <- 20261130
ND <- 5

run_fold <- function(k) {
  cache <- file.path(D, sprintf("f%d_en.rds", k))                     # finished folds are reused on a re-run
  if (file.exists(cache)) return(readRDS(cache))
  res <- run_fold_(k); saveRDS(res, cache); res
}

run_fold_ <- function(k) {
  suppressPackageStartupMessages({library(data.table); library(glmnet)})
  fo <- fread(file.path(D, "folds.csv"))
  n <- nrow(fo)
  X <- matrix(readBin(file.path(D, sprintf("f%d_X.f32", k)), "numeric", n = n * P, size = 4), nrow = n)
  Dm <- as.matrix(fread(file.path(D, sprintf("f%d_D.csv", k))))
  tr <- fo$fold != k; te <- !tr
  set.seed(SEED + k); inner <- sample(rep(1:5, length.out = sum(tr)))
  Xtr <- X[tr, , drop = FALSE]; Dtr <- Dm[tr, , drop = FALSE]
  Dhat <- sapply(1:ND, function(j) {
    cv <- cv.glmnet(Xtr, Dtr[, j], alpha = 0.5, foldid = inner, keep = TRUE, nlambda = 60, lambda.min.ratio = 0.01)
    cv$fit.preval[, cv$index["min", 1]]
  })
  Cm <- (crossprod(Dhat, Dtr) + crossprod(Dtr, Dhat)) / (2 * nrow(Dtr))
  e <- eigen(Cm, symmetric = TRUE); v <- e$vectors[, 1]
  if (cor(Dtr %*% v, Dtr[, 1]) < 0) v <- -v
  Ttr_raw <- as.vector(Dtr %*% v); mT <- mean(Ttr_raw); sT <- sd(Ttr_raw)
  Tall <- (as.vector(Dm %*% v) - mT) / sT
  Ttr <- Tall[tr]
  r <- as.vector(cor(Xtr, Ttr)); tstat <- r * sqrt((length(Ttr) - 2) / (1 - r^2))
  pscr <- 2 * pt(-abs(tstat), length(Ttr) - 2)
  out_f <- list(); out_w <- list(); pred <- data.table(eid = fo$eid[te])
  sel_list <- list()
  for (ver in names(VERS)) {
    sel <- intersect(VERS[[ver]], which(pscr < 0.05)); sel_list[[ver]] <- sel
    fits <- lapply(ALPHAS, function(a) cv.glmnet(Xtr[, sel], Ttr, alpha = a, foldid = inner, nlambda = 100, lambda.min.ratio = 0.001))
    cvm <- sapply(fits, function(f) min(f$cvm)); b <- which.min(cvm); f <- fits[[b]]
    cf <- as.matrix(coef(f, s = "lambda.min"))
    if (any(te)) pred[[paste0("score_", ver)]] <- as.vector(predict(f, newx = X[te, sel, drop = FALSE], s = "lambda.min"))
    out_f[[ver]] <- data.table(fold = k, version = ver, alpha = ALPHAS[b], lambda = f$lambda.min, n_screened = length(sel),
                               n_nonzero = sum(cf[-1, 1] != 0), cv_mse = min(f$cvm), eig1 = e$values[1] / sum(abs(e$values)),
                               eig2 = e$values[2] / sum(abs(e$values)))
    out_w[[ver]] <- data.table(fold = k, version = ver, gene = c("(Intercept)", genes[sel]), weight = cf[, 1])
  }
  if (any(te)) pred[, `:=`(fold = k, T = Tall[te])]
  fwrite(data.table(T = Tall), file.path(D, sprintf("f%d_T.csv", k)))
  for (ver in names(sel_list)) writeLines(as.character(sel_list[[ver]]), file.path(D, sprintf("f%d_sel_%s.txt", k, ver)))
  freq <- NULL
  if (k == 0) {
    a0 <- out_f$main$alpha; cnt <- numeric(P)
    set.seed(SEED)
    for (s in 1:100) {
      i <- sample(which(tr), floor(sum(tr) / 2)); Ti <- Tall[i]
      ri <- as.vector(cor(X[i, ], Ti)); ti <- ri * sqrt((length(i) - 2) / (1 - ri^2)); si <- which(2 * pt(-abs(ti), length(i) - 2) < 0.05)
      fi <- cv.glmnet(X[i, si], Ti, alpha = a0, nfolds = 5, nlambda = 100, lambda.min.ratio = 0.001)
      nz <- si[as.matrix(coef(fi, s = "lambda.min"))[-1, 1] != 0]; cnt[nz] <- cnt[nz] + 1
    }
    freq <- data.table(gene = genes, freq = cnt / 100)
  }
  list(f = rbindlist(out_f), v = data.table(fold = k, t(setNames(v, paste0("D", 1:ND)))), pred = pred, w = rbindlist(out_w), freq = freq)
}

NW <- if (length(commandArgs(TRUE))) as.integer(commandArgs(TRUE)[1]) else 6L
cl <- makeCluster(NW)
t0 <- Sys.time()
jobs <- 0:10
clusterExport(cl, c("D", "P", "genes", "VERS", "ALPHAS", "SEED", "ND", "run_fold", "run_fold_"))
res <- parLapplyLB(cl, jobs, run_fold)
stopCluster(cl)
cat("elastic net:", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")
fwrite(rbindlist(lapply(res, `[[`, "f")), file.path(OUT, "en_folds.csv"))
fwrite(rbindlist(lapply(res, `[[`, "v")), file.path(OUT, "en_v.csv"))
fwrite(rbindlist(lapply(res, function(r) if (nrow(r$pred)) r$pred), fill = TRUE), file.path(OUT, "en_oof.csv"))
W <- rbindlist(lapply(res, `[[`, "w"))
fwrite(W[fold == 0, .(version, gene, weight)], file.path(OUT, "en_weights.csv"))
fwrite(W[fold != 0], file.path(OUT, "en_fold_weights.csv"))
fwrite(rbindlist(lapply(res, `[[`, "freq")), file.path(OUT, "en_selection_freq.csv"))
oof <- fread(file.path(OUT, "en_oof.csv"))
print(oof[, .(n = .N, r_main = cor(T, score_main), r_xp30 = cor(T, score_xp30), r_xpall = cor(T, score_xpall))])
print(fread(file.path(OUT, "en_folds.csv"))[fold == 0])
print(fread(file.path(OUT, "en_v.csv")))
