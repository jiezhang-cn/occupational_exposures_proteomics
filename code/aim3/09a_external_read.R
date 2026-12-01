# Part 3 (protocol v0.4, section 6.8.1), step 9a. Read the downloaded external files into plain tables.
#
# HERITAGE (MoTrPAC Data Hub, related studies; Robbins et al. 2021): Data Supplement Table 1 = baseline clinical
# phenotypes and SomaScan RFU values (B_ = baseline sample) per participant; Table1-Key = aptamer annotation;
# analyte library = SASNAME -> SeqId.
# Output  data/derived/aim3_heritage.csv.gz, data/derived/aim3_heritage_key.csv
# Run from the project root:  Rscript code/aim3/09a_external_read.R

suppressPackageStartupMessages({library(data.table); library(readxl)})
p <- "external/heritage/HERITAGE_proteomics_somalogic.xlsx"
h <- as.data.table(read_excel(p, sheet = "Table1", skip = 3))
setnames(h, 1:9, c("id", "age", "sex", "race", "bmi", "vo2max_mlmin", "delta_vo2max", "ffm_kg", "bodyfat_pct"))
k <- as.data.table(read_excel(p, sheet = "Table1-Key"))
setnames(k, c("col", "target", "gene", "uniprot", "entrez"))
lib <- as.data.table(read_excel("external/heritage/HERITAGE_somalogic_analytes.xlsx", sheet = "SASNAME library"))
k[, sasname := sub("^B_", "", col)]
k <- merge(k, lib[, .(sasname = SASNAME, seqid = SeqId, type = Type)], by = "sasname", all.x = TRUE)
fwrite(h, "data/derived/aim3_heritage.csv.gz"); fwrite(k, "data/derived/aim3_heritage_key.csv")
cat("HERITAGE:", nrow(h), "participants,", sum(grepl("^B_", names(h))), "aptamers; key rows", nrow(k), "\n")
print(h[, .N, by = .(sex, race)]); print(summary(h[, .(age, bmi, vo2max_mlmin, ffm_kg, bodyfat_pct)]))
