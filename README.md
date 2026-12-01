# Plasma proteomic signatures of lifetime occupational exposures

Analysis code for a UK Biobank study of lifetime occupational exposures and the plasma proteome. The study builds
occupational exposure dimensions from lifetime employment histories, scans 2,916 Olink proteins for their associations,
links the exposure-related proteins to incident disease and death, builds one protein score for the exposure dimensions,
and relates that score to multisystem phenotypes.

![Study overview](docs/Fig1_overview.png)

## Contents

The repository holds the analysis scripts only. Figure and table scripts, the data-preparation step and all data are
not included.

| Folder | Part | What the scripts do |
|---|---|---|
| `code/aim1/` | 1. Occupational exposure dimensions | Exposure set, 16 questionnaire exposures and 13 occupation-level scales per person; factor analysis at the individual and occupation level; dimension scores; validity checks |
| `code/aim2/` | 2. Proteome-wide association study | Olink sample and protein QC; kNN protein imputation; multiple imputation of covariates; association scan (OLS, HC1 SEs, Rubin's rules); specific and shared proteins; dose-response; sex differences; WGCNA modules; over-representation analysis; STRING network; sensitivity analyses |
| `code/aim3/` | 3. Disease overlap, mediation and protein score | Outcome definitions; protein-outcome Cox atlas; overlap of exposure- and outcome-related proteins; single-protein mediation; protein score (elastic net, LightGBM, random forest, SVR in nested cross-validation); score and incident disease and death; external validation in HERITAGE and Pan-monogenic |
| `code/aim4/` | 4. Protein score and multisystem phenotypes | Phenotype extraction and QC (brain, heart and abdominal MRI, DXA, NMR metabolomics, biochemistry, blood counts, cardiorespiratory measures); score-phenotype regressions |

Shared modules: `code/aim1/_common.R` (factor-analysis helpers), `code/aim2/engine.py` (regression engine),
`code/aim2/_enrich_common.R` (enrichment settings), `code/aim3/cox.py` (stratified Cox model with delayed entry),
`code/aim3/common.py`.

## Software

R 4.6.1: data.table 1.18.6.1, MASS 7.3.65, mice 3.19.0, glmnet 5.1, survival 3.8.6, readxl 1.6.0, WGCNA 1.74,
fastcluster 1.3.0, clusterProfiler 4.20.3, AnnotationDbi 1.74.0, org.Hs.eg.db 3.23.1, igraph 2.3.4, ukbnmr 3.4,
ggseg 2.2.1, ggseg.formats 0.0.4.

Python 3.15.1: numpy 2.5.4, pandas 3.1.0, scipy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0, lightgbm 4.7.0.
