# Part 4 (protocol v0.4, section 7.8), step 0. Desikan-Killiany 2-D outlines for the cortical maps of Fig. 6a.
#
# Source: CRAN package ggseg (2.2.1) / ggseg.formats (dk atlas; Mowinckel & Vidal-Pineiro 2020), installed as a
# binary on 2026-11-30. The polygons are exported once to external/ggseg_dk/ and only drawn in Python; no brain
# data are involved.
# Output  external/ggseg_dk/dk_polygons.csv   label, hemi, region, lobe, view, x, y, group, subgroup
#         external/ggseg_dk/MANIFEST.md
# Run from the project root:  Rscript code/aim4/00_ggseg_geometry.R
suppressPackageStartupMessages({ library(ggseg); library(ggseg.formats); library(data.table) })
OUT <- "external/ggseg_dk"
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
a <- ggseg::dk()
core <- as.data.table(a$core)
p <- atlas_polygons(a)
geo <- rbindlist(lapply(seq_len(nrow(p)), function(i) cbind(label = p$label[i], as.data.table(p$geometry[[i]]))))
geo <- merge(geo, core[, .(label, hemi, region, lobe)], by = "label", all.x = TRUE)
fwrite(geo, file.path(OUT, "dk_polygons.csv"))
writeLines(c(
  "# Desikan-Killiany 2-D outlines (ggseg)", "",
  sprintf("- Exported %s by `code/aim4/00_ggseg_geometry.R`.", Sys.Date()),
  sprintf("- R packages: ggseg %s, ggseg.formats %s (CRAN binaries).", packageVersion("ggseg"), packageVersion("ggseg.formats")),
  "- Atlas: `ggseg::dk()` (Desikan et al. 2006 regions drawn as 2-D polygons; Mowinckel AM, Vidal-Pineiro D. Visualization of brain statistics with R packages ggseg and ggseg3d. Adv Methods Pract Psychol Sci 2020;3:466-483).",
  sprintf("- File `dk_polygons.csv`: %d rows, %d labels, views: %s.", nrow(geo), uniqueN(geo$label), paste(sort(unique(geo$view)), collapse = ", ")),
  "- Columns: label (lh_/rh_ + FreeSurfer region key), hemi, region (readable name), lobe, view, x, y, group (polygon), subgroup (ring)."),
  file.path(OUT, "MANIFEST.md"))
cat("rows", nrow(geo), "labels", uniqueN(geo$label), "\n")
