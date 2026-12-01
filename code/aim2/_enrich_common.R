# Shared over-representation settings for Aim 2 (protocol v0.4, section 5.7.6). Sourced, not run.
# Used by 10_enrichment.R (dimension lists, modules) and 11b_network.R (network communities).
#
# Universe     all analysed panel proteins (2,916 assays), via `universe`.
# Identifiers  gene symbols. Assay names are updated to current HGNC symbols with the org.Hs.eg.db alias table;
#              a multi-gene assay (e.g. AMY1A_AMY1B_AMY1C) contributes every gene; single-gene assays the alias
#              table leaves ambiguous or unmapped are mapped through their UniProt accession; unmapped assays are
#              listed. Gene-set members pass through the same alias update.
# Libraries    GO biological process (enrichGO, org.Hs.eg.db); KEGG 2021 (Enrichr) and Reactome (reactome.org) via
#              enricher, from the fixed files in external/annotation/; HPA tissue and single-cell-type sets
#              (genes classed tissue/cell type enriched, group enriched or enhanced), via enricher.
# Settings     minGSSize 10, maxGSSize 500 (after intersecting with the universe); BH within each gene list x
#              library (compareCluster runs the test per list); pvalueCutoff = qvalueCutoff = 1, filtered at q < 0.05
#              afterwards.

suppressPackageStartupMessages({library(data.table); library(clusterProfiler); library(org.Hs.eg.db); library(AnnotationDbi)})
options(stringsAsFactors = FALSE)
ANN <- "external/annotation"; D <- "data/derived"

valid <- keys(org.Hs.eg.db, keytype = "SYMBOL")
alias <- suppressMessages(AnnotationDbi::select(org.Hs.eg.db, keys = keys(org.Hs.eg.db, keytype = "ALIAS"), columns = "SYMBOL", keytype = "ALIAS"))
alias <- as.data.table(alias)[!is.na(SYMBOL)]
alias_u <- alias[, .(SYMBOL = if (uniqueN(SYMBOL) == 1L) SYMBOL[1] else NA_character_), by = ALIAS]
upd <- function(g) {
  g <- toupper(g)
  g[g == "NTPROBNP"] <- "NPPB"                     # the NT-proBNP assay measures the NPPB gene product
  ifelse(g %in% valid, g, alias_u$SYMBOL[match(g, alias_u$ALIAS)])
}
pq <- fread(file.path(D, "aim2v04b_protein_qc.csv"))[keep == 1]
map <- pq[, .(assay = gene, part = unlist(strsplit(gene, "_", fixed = TRUE))), by = seq_len(nrow(pq))][, seq_len := NULL]
map[, symbol := upd(part)]
map[, status := fifelse(is.na(symbol), "unmapped", fifelse(symbol == toupper(part), "current", "updated from alias"))]
up <- suppressMessages(AnnotationDbi::select(org.Hs.eg.db, keys = unique(na.omit(pq$UniProt)), columns = "SYMBOL", keytype = "UNIPROT"))
up <- as.data.table(up)[!is.na(SYMBOL), .(SYMBOL = if (uniqueN(SYMBOL) == 1L) SYMBOL[1] else NA_character_), by = UNIPROT]
map[pq, uniprot := i.UniProt, on = c(assay = "gene")]
map[status == "unmapped" & !grepl("_", assay), `:=`(symbol = up$SYMBOL[match(uniprot, up$UNIPROT)])]
map[status == "unmapped" & !is.na(symbol), status := "mapped via UniProt"]
U <- unique(na.omit(map$symbol))
to_sym <- function(assays) unique(na.omit(map[assay %in% assays, symbol]))

read_gmt <- function(f) {
  l <- strsplit(readLines(f, warn = FALSE), "\t")
  rbindlist(lapply(l, function(z) { g <- z[-(1:2)]; g <- sub(",.*$", "", g[nzchar(g)]); data.table(term = z[1], gene = g) }))
}
fix_t2g <- function(t2g) { t2g[, gene := upd(gene)]; unique(t2g[!is.na(gene)]) }
kegg <- fix_t2g(read_gmt(file.path(ANN, "enrichr_KEGG_2021_Human.gmt")))
rz <- unzip(file.path(ANN, "ReactomePathways.gmt.zip"), exdir = tempdir())
reactome <- fix_t2g(read_gmt(rz[1]))
hf <- unzip(file.path(ANN, "proteinatlas.tsv.zip"), exdir = tempdir())
hpa <- fread(hf[1], sep = "\t")
hpa_sets <- function(spec_col, val_col, lab) {
  d <- hpa[get(spec_col) %in% c("Tissue enriched", "Group enriched", "Tissue enhanced", "Cell type enriched", "Cell type enhanced") &
             nzchar(get(val_col)), .(gene = Gene, v = get(val_col))]
  d <- d[, .(term = trimws(sub(":.*$", "", unlist(strsplit(v, ";", fixed = TRUE))))), by = gene]
  fix_t2g(d[, .(term = paste0(lab, ": ", term), gene)])
}
nm_ <- names(hpa)
pick <- function(p) grep(p, nm_, value = TRUE)[1]
hpa_t <- hpa_sets(pick("^RNA tissue specificity$"), pick("^RNA tissue specific nTPM$"), "Tissue")
hpa_c <- hpa_sets(pick("^RNA single cell type specificity$"), pick("^RNA single cell type specific nCPM$|^RNA single cell type specific nTPM$"), "Cell type")
LIBS <- list(KEGG = kegg, Reactome = reactome, HPA_tissue = hpa_t, HPA_cell_type = hpa_c)

run_all <- function(L) {
  out <- list()
  cc <- compareCluster(geneClusters = L, fun = "enrichGO", OrgDb = org.Hs.eg.db, keyType = "SYMBOL", ont = "BP", universe = U,
                       minGSSize = 10, maxGSSize = 500, pvalueCutoff = 1, qvalueCutoff = 1, pAdjustMethod = "BH")
  out$GO_BP <- list(obj = cc, df = as.data.table(as.data.frame(cc))[, library := "GO_BP"])
  for (lib in names(LIBS)) {
    t2g <- as.data.frame(LIBS[[lib]][, .(term, gene)])
    x <- compareCluster(geneClusters = L, fun = "enricher", TERM2GENE = t2g, universe = U, minGSSize = 10, maxGSSize = 500,
                        pvalueCutoff = 1, qvalueCutoff = 1, pAdjustMethod = "BH")
    out[[lib]] <- list(obj = x, df = if (is.null(x)) data.table() else as.data.table(as.data.frame(x))[, library := lib])
  }
  out
}
ratio <- function(s) vapply(strsplit(s, "/", fixed = TRUE), function(z) as.numeric(z[1]) / as.numeric(z[2]), 0)
tidy <- function(res) {
  d <- rbindlist(lapply(res, `[[`, "df"), fill = TRUE)
  d[, fold_enrichment := ratio(GeneRatio) / ratio(BgRatio)]
  d
}
