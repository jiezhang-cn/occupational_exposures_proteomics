# Aim 2 (protocol v0.4, section 5.7.5), step 9b. General component and WGCNA protein modules.
#
# Derivation sample: the imputation reference set (09a); no exposure data or analysis-sample member is used.
# General component = first principal component of the protein correlation matrix (oriented so that the
# loadings sum to a positive number); removed from every protein before the network is built.
# Network (fixed before the analysis, as in the pre-analysis): signed hybrid adjacency (r^power for r > 0, else
# 0) on the correlations after removing the general component; power = smallest with scale-free fit
# R^2 >= 0.85; signed topological overlap; average-linkage clustering; dynamic tree cut (deepSplit 2,
# minimum module size 20); modules whose eigengenes correlate above 0.75 merged (cut height 0.25).
# Modules are numbered by size (M1 = largest; 0 = unassigned). Eigengene weights = first principal component
# of each module's proteins after removing the general component. kME rank = rank of |kME| within the module.
#
# Output  data/derived/aim2v04b_modules.csv   gene, panel4, module, weight, kME, kME_rank, general_weight, general_loading
#         results/aim2/tables/modules.csv      size, share of variance, hub proteins
# Run from the project root:  Rscript code/aim2/09b_modules.R

suppressPackageStartupMessages({library(data.table); library(WGCNA)})
options(stringsAsFactors = FALSE); set.seed(20261130)
D <- "data/derived"; TAB <- "results/aim2/tables"
dm <- scan(file.path(D, "aim2v04b_module_expr_dim.txt"), quiet = TRUE); n <- dm[1]; P <- dm[2]
X <- matrix(readBin(file.path(D, "aim2v04b_module_expr.f32"), "numeric", n = n * P, size = 4), nrow = n)
meta <- fread(file.path(D, "aim2v04b_module_expr_meta.csv")); colnames(X) <- meta$gene
cat("derivation sample:", n, "(women", dm[3], ", men", dm[4], ") proteins:", P, "\n")
R <- stats::cor(X); e <- eigen(R, symmetric = TRUE)
v1 <- e$vectors[, 1]; if (sum(v1) < 0) v1 <- -v1
Xs <- scale(X); X1 <- Xs - (Xs %*% v1) %*% t(v1); rm(X, Xs); invisible(gc())
R1 <- stats::cor(X1)
S <- pmax(R1, 0); diag(S) <- 1
sft <- pickSoftThreshold.fromSimilarity(S, powerVector = c(1:10, seq(12, 20, 2)), RsquaredCut = 0.85, verbose = 0)
power <- sft$powerEstimate; if (is.na(power)) power <- 12
cat("general component: share of variance", round(e$values[1] / P, 3), "; proteins with positive loading", round(mean(v1 > 0), 3),
    "\nsoft-threshold power:", power, " (scale-free R^2", round(sft$fitIndices$SFT.R.sq[sft$fitIndices$Power == power], 3), ")\n")
diss <- 1 - TOMsimilarity(S^power, TOMType = "signed", verbose = 0); rm(S); invisible(gc())
tree <- fastcluster::hclust(as.dist(diss), method = "average")
dyn <- cutreeDynamic(dendro = tree, distM = diss, deepSplit = 2, pamRespectsDendro = FALSE, minClusterSize = 20, verbose = 0)
cat("modules before merging:", length(setdiff(unique(dyn), 0)), " unassigned:", sum(dyn == 0), "\n")
mg <- mergeCloseModules(X1, dyn, cutHeight = 0.25, verbose = 0)
lab <- mg$colors
sz <- sort(table(lab[lab != 0]), decreasing = TRUE)
mod <- ifelse(lab == 0, 0L, match(as.character(lab), names(sz)))
cat("modules after merging:", length(sz), " sizes:", as.vector(sz), "\n")

out <- data.table(gene = meta$gene, panel4 = meta$panel4, module = mod, weight = 0, kME = NA_real_, kME_rank = NA_integer_,
                  general_weight = v1, general_loading = v1 * sqrt(e$values[1]))
info <- list(data.table(module = "MG", size = P, variance_explained = round(e$values[1] / P, 4),
                        hub_proteins = paste(meta$gene[order(-v1)][1:10], collapse = ", ")))
for (k in sort(unique(mod[mod > 0]))) {
  i <- which(mod == k); ek <- eigen(R1[i, i], symmetric = TRUE); v <- ek$vectors[, 1]
  if (sum(v) < 0) v <- -v
  out[i, `:=`(weight = v, kME = sqrt(ek$values[1]) * v, kME_rank = rank(-abs(v), ties.method = "first"))]
  info[[k + 1]] <- data.table(module = paste0("M", k), size = length(i), variance_explained = round(ek$values[1] / length(i), 4),
                              hub_proteins = paste(meta$gene[i][order(-abs(v))][1:min(10, length(i))], collapse = ", "))
}
fwrite(out, file.path(D, "aim2v04b_modules.csv"))
info <- rbindlist(info)
info[, `:=`(derivation_n = n, power = power)]
fwrite(info, file.path(TAB, "modules.csv"))
options(width = 200); print(info[, .(module, size, variance_explained, hub = substr(hub_proteins, 1, 70))])
cat("proteins assigned to a module:", sum(mod > 0), "of", P, "\n")
