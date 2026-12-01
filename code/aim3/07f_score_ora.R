# Part 3 (protocol v0.4, section 6.6.5; revision of 2026-11-30), step 7f. Over-representation analysis of the score proteins.
#
# Gene lists  score proteins of the main score (07e, results/aim3/score/score_proteins.csv: non-zero elastic-net weights,
#             or the top-N permutation-importance proteins of a non-linear main score), split by direction (weight sign,
#             or the sign of the protein's Spearman correlation with the out-of-fold score); a list is tested when it has
#             >= 10 proteins.
# Settings    as in Part 2 (5.7.6), by sourcing code/aim2/_enrich_common.R: universe = the 2,916 analysed assays, gene
#             symbols updated with the org.Hs.eg.db alias table, GO BP (enrichGO), KEGG 2021, Reactome, HPA tissue and
#             cell-type sets (enricher), 10-500 genes, BH within list x library, filtered at q < 0.05 afterwards.
# Output      results/aim3/score/score_ora.csv.gz
# Run from the project root:  Rscript code/aim3/07f_score_ora.R

source("code/aim2/_enrich_common.R")
S <- fread("results/aim3/score/score_proteins.csv")[is_score_protein == TRUE]
lists <- list()
for (dr in c("positive", "negative")) {
  a <- S[direction == dr, gene]
  if (length(a) >= 10) lists[[dr]] <- to_sym(a)
}
cat("lists:", paste(names(lists), lengths(lists), collapse = "; "), "\n")
if (length(lists)) {
  E <- tidy(run_all(lists))
  E[, direction := as.character(Cluster)]
  fwrite(E[, .(direction, library, ID, Description, Count, GeneRatio, BgRatio, fold_enrichment, pvalue, p.adjust, geneID)],
         "results/aim3/score/score_ora.csv.gz")
  print(E[p.adjust < 0.05, .(n = .N, top = paste(head(Description[order(p.adjust)], 3), collapse = " | ")), by = .(direction, library)])
}
