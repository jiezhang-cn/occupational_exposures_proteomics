# Part 3 (protocol v0.4, section 6.6.6), step 7x. Olink -> SomaScan correspondence for the cross-platform score.
#
# Source  Eldjarn et al. 2023 (Nature), Supplementary Table 6: Spearman correlation between matching Olink
#         Explore 3072 and SomaScan v4 assays in 1,514 Icelanders (external/eldjarn2023/). The column
#         olink_smpnorm_corr (SomaScan with standard SMP normalisation) is used; the protocol cites "Table 29",
#         which in the published file is the protein classification table -- the per-pair correlations are in
#         Table 6.
# Rules   Olink assays with a single UniProt id only; a SomaScan aptamer counts as single-target when its
#         UniProt field holds one id. Matching by UniProt. When an Olink assay matches several aptamers, the
#         one with the highest correlation is kept. xp30 = matched with rho >= 0.30; xpall = all matched.
# Output  data/derived/aim3_crossplatform_map.csv   gene, uniprot, seqid, rho, xp30
# Run from the project root:  Rscript code/aim3/07x_crossplatform_map.R

suppressPackageStartupMessages({library(data.table); library(readxl)})
D <- "data/derived"
st6 <- as.data.table(read_excel("external/eldjarn2023/41586_2023_6563_MOESM3_ESM.xlsx", sheet = "ST6_assay_correlations", skip = 3))
st6 <- st6[!is.na(olink_smpnorm_corr) & !grepl("[|,; ]", uniprot)]
st6[, seqid := sub("^SeqId\\.", "", seqid)]
pq <- fread(file.path(D, "aim2v04b_protein_qc.csv"))[keep == 1]
pq <- pq[!grepl("_", UniProt)]
m <- merge(pq[, .(gene, uniprot = UniProt)], st6[, .(uniprot, seqid, rho = olink_smpnorm_corr)], by = "uniprot")
m <- m[order(gene, -rho)][, .SD[1], by = gene]
m[, xp30 := as.integer(rho >= 0.30)]
fwrite(m, file.path(D, "aim3_crossplatform_map.csv"))
cat("Olink assays (single target):", nrow(pq), " matched to a SomaScan aptamer:", nrow(m), " rho >= 0.30:", sum(m$xp30),
    " median rho:", round(median(m$rho), 3), "\n")
