# Aim 2 (protocol v0.4, section 5.7.6), step 10. Functional annotation by over-representation analysis
# (clusterProfiler; Wu et al. 2021, Xu et al. 2024). Settings in _enrich_common.R.
#
# Gene lists   the five dimensions: M1 FDR proteins split by direction (up / down); a list with < 10 proteins is not
#              tested. Modules (09b): each module's proteins (for naming the modules).
# Redundancy   GO results at q < 0.05 simplified with simplify() (Wang similarity, cutoff 0.7) for the figure only.
#
# Output  results/aim2/supplementary_data/enrichment_all.csv.gz, enrichment_go_simplified.csv, module_annotation.csv,
#         protein_symbol_map.csv;  results/aim2/tables/enrichment_summary.csv
# Run from the project root:  Rscript code/aim2/10_enrichment.R

source("code/aim2/_enrich_common.R")
OUT <- "results/aim2/pwas"; TAB <- "results/aim2/tables"; SUP <- "results/aim2/supplementary_data"
fwrite(map, file.path(SUP, "protein_symbol_map.csv"))
cat("assays:", nrow(pq), " genes:", nrow(map), " updated:", map[status == "updated from alias", .N], " via UniProt:", map[status == "mapped via UniProt", .N],
    " unmapped:", map[status == "unmapped", .N], if (map[status == "unmapped", .N]) paste0("(", paste(map[status == "unmapped", part], collapse = ", "), ")") else "", "\n")
cat("library sizes (terms with 10-500 universe genes):\n")
for (L in names(LIBS)) { s <- LIBS[[L]][gene %in% U, .N, by = term]; cat(" ", L, s[N >= 10 & N <= 500, .N], "\n") }

cat_ <- fread(file.path(D, "aim2v04b_exposures.csv"))
prim <- cat_[level == "primary", id]; lab <- setNames(cat_$label, cat_$id)
R <- fread(file.path(OUT, "pwas_long.csv.gz"))[model == "M1" & coding == "continuous" & exposure %in% prim & q < 0.05]
R[, direction := fifelse(beta > 0, "up", "down")]
grp <- R[, .(assays = list(gene)), by = .(exposure, direction)]
lists <- list()
for (i in seq_len(nrow(grp))) if (length(grp$assays[[i]]) >= 10) lists[[paste(grp$exposure[i], grp$direction[i], sep = "|")]] <- to_sym(grp$assays[[i]])
cat("gene lists tested:", length(lists), "of", nrow(grp), "\n")

res <- run_all(lists)
E <- tidy(res)
E[, c("exposure", "direction") := tstrsplit(as.character(Cluster), "|", fixed = TRUE)]
E[, label := lab[exposure]]
setcolorder(E, c("exposure", "label", "direction", "library", "ID", "Description", "Count", "GeneRatio", "BgRatio",
                 "fold_enrichment", "pvalue", "p.adjust", "qvalue", "geneID"))
E[, Cluster := NULL]
fwrite(E, file.path(SUP, "enrichment_all.csv.gz"))

go <- res$GO_BP$obj
go@compareClusterResult <- go@compareClusterResult[go@compareClusterResult$p.adjust < 0.05, ]
if (nrow(go@compareClusterResult)) {
  gs <- simplify(go, cutoff = 0.7, by = "p.adjust", select_fun = min, measure = "Wang")
  G <- as.data.table(as.data.frame(gs))
  G[, c("exposure", "direction") := tstrsplit(as.character(Cluster), "|", fixed = TRUE)]
  G[, `:=`(fold_enrichment = ratio(GeneRatio) / ratio(BgRatio), Cluster = NULL)]
  fwrite(G, file.path(SUP, "enrichment_go_simplified.csv"))
  cat("GO terms at q < 0.05:", nrow(go@compareClusterResult), " after simplify():", nrow(G), "\n")
} else fwrite(data.table(), file.path(SUP, "enrichment_go_simplified.csv"))

summ <- E[, .(n_terms_q05 = sum(p.adjust < 0.05), top_term = if (any(p.adjust < 0.05)) Description[which.min(p.adjust)] else NA_character_,
              top_q = min(p.adjust)), by = .(exposure, label, direction, library)]
summ <- merge(grp[, .(exposure, direction, n_proteins = lengths(assays))], summ, by = c("exposure", "direction"), all.x = TRUE)
fwrite(summ, file.path(TAB, "enrichment_summary.csv"))
options(width = 220)
print(dcast(summ[!is.na(library)], exposure + direction + n_proteins ~ library, value.var = "n_terms_q05"))
print(E[p.adjust < 0.05][order(p.adjust)][, head(.SD, 3), by = .(exposure, direction)][, .(exposure, direction, library, Description = substr(Description, 1, 60), Count, p.adjust)])

mods <- fread(file.path(D, "aim2v04b_modules.csv"))
mlists <- lapply(split(mods[module > 0, gene], mods[module > 0, module]), to_sym)
names(mlists) <- paste0("M", names(mlists))
MA <- tidy(run_all(mlists))[p.adjust < 0.05]
setnames(MA, "Cluster", "module")
fwrite(MA[order(module, library, p.adjust)], file.path(SUP, "module_annotation.csv"))
print(MA[order(p.adjust), .(top_terms = paste(head(sprintf("%s [%s]", substr(Description, 1, 50), library), 3), collapse = " | ")), by = module])
cat("clusterProfiler", as.character(packageVersion("clusterProfiler")), " org.Hs.eg.db", as.character(packageVersion("org.Hs.eg.db")),
    " GO.db", as.character(packageVersion("GO.db")), "\n")
