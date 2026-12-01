# Part 4 (protocol v0.4, section 7.2.2), step 2. Remove technical variation from the Nightingale NMR data.
#
# ukbnmr::remove_technical_variation (Ritchie et al. 2023; package version and algorithm version 3 recorded in the
# log) on ALL participants with NMR data, both visits, as the package is designed: the adjustments for time from
# preparation to measurement, plate row and column and spectrometer drift are estimated over all shipment plates.
# Values on outlier shipment plates are set to missing by the function (remove.outlier.plates = TRUE). Other
# Nightingale QC flags are counted, not used to delete values (the function's default output).
# Kept: visit 0, baseline Olink participants passing the Part 2 sample QC, the 168 absolute concentrations (107
# non-derived + 61 composite biomarkers with a UKB field; glucose-lactate 20280 and spectrometer-corrected alanine
# 20281 excluded) minus the 10 also measured in clinical biochemistry -> 158.
# Output  data/derived/aim4_nmr_adjusted.csv.gz      eid + 158 biomarkers (adjusted absolute concentrations)
#         results/aim4/tables/nmr_qc_summary.csv      per biomarker: n, n set missing (outlier plate), n flagged
# Run from the project root:  Rscript code/aim4/02_nmr_qc.R
suppressPackageStartupMessages({ library(data.table); library(ukbnmr) })
setDTthreads(4)
D <- "data/derived"; TAB <- "results/aim4/tables"
dir.create(TAB, recursive = TRUE, showWarnings = FALSE)
t0 <- Sys.time()
cat("ukbnmr", as.character(packageVersion("ukbnmr")), "\n")

x <- fread(file.path(D, "aim4_nmr_raw.csv"), colClasses = c(eid = "character"), na.strings = "")
cat("raw NMR rows", nrow(x), "columns", ncol(x), format(Sys.time() - t0), "\n")
# string-valued processing fields stay character; everything else numeric
chr <- grep("^(23649|23660|23658|23659)-", names(x), value = TRUE)
num <- setdiff(names(x)[-1], chr)
x[, (num) := lapply(.SD, as.numeric), .SDcols = num]
x[, eid := as.integer(eid)]

res <- remove_technical_variation(x, remove.outlier.plates = TRUE, version = 3L)
cat("ukbnmr done", format(Sys.time() - t0), "\n")
bio <- as.data.table(res$biomarkers); flg <- as.data.table(res$biomarker_qc_flags)

ni <- as.data.table(nmr_info)
abs_ <- ni[Type %in% c("Non-derived", "Composite") & !is.na(UKB.Field.ID) & !(UKB.Field.ID %in% c(20280L, 20281L))]
stopifnot(nrow(abs_) == 168L)
dup <- c("Total_C", "LDL_C", "Clinical_LDL_C", "HDL_C", "Total_TG", "ApoB", "ApoA1", "Glucose", "Creatinine", "Albumin")
stopifnot(all(dup %in% abs_$Biomarker))
keep <- abs_[!(Biomarker %in% dup), Biomarker]
stopifnot(length(keep) == 158L)

rows <- fread(file.path(D, "aim2v04b_proteins_imputed_rows.csv"))$eid
b0 <- bio[visit_index == 0 & eid %in% rows, c("eid", keep), with = FALSE]
f0 <- flg[visit_index == 0 & eid %in% rows]
raw0 <- x[eid %in% rows]
summ <- rbindlist(lapply(keep, function(b) {
  fid <- abs_[Biomarker == b, UKB.Field.ID]
  rawv <- raw0[[paste0(fid, "-0.0")]]
  fl <- if (b %in% names(f0)) f0[[b]] else rep(NA_character_, nrow(f0))
  data.table(biomarker = b, field = fid, n_raw = sum(!is.na(rawv)), n_adjusted = sum(!is.na(b0[[b]])),
             n_set_missing = sum(!is.na(rawv)) - sum(!is.na(b0[[b]])),
             n_outlier_plate_flag = sum(grepl("outlier plate", fl)), n_flag_any = sum(!is.na(fl) & fl != ""))
}))
fwrite(summ, file.path(TAB, "nmr_qc_summary.csv"))
fl_tab <- f0[, lapply(.SD, as.character), .SDcols = intersect(keep, names(f0))]
fl_tab <- melt(fl_tab, measure.vars = names(fl_tab), na.rm = TRUE)[value != "", .N, by = value][order(-N)]
fwrite(fl_tab, file.path(TAB, "nmr_qc_flag_counts.csv"))
fwrite(b0, file.path(D, "aim4_nmr_adjusted.csv.gz"))
fwrite(abs_[Biomarker %in% keep, .(Biomarker, Description, Units, Group, Sub.Group, Type, UKB.Field.ID, QC.Flag.Field.ID)],
       file.path(TAB, "nmr_biomarker_info.csv"))
cat("baseline Olink rows with NMR", nrow(b0), "| biomarkers", length(keep), "| values set missing:",
    sum(summ$n_set_missing), format(Sys.time() - t0), "\n")
print(fl_tab)
