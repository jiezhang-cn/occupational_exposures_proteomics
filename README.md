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

## Data

UK Biobank data are available to approved researchers through the UK Biobank Access Management System
(https://www.ukbiobank.ac.uk). No individual-level data are included here.

### UK Biobank main dataset

Three scripts read the UK Biobank main dataset directly. Its location is given by environment variables:

| Variable | File |
|---|---|
| `UKB_MAIN_CSV` | Main dataset, CSV export with columns named `<field>-<instance>.<array>` |
| `UKB_DATA_DICTIONARY` | RAP data dictionary (`*.dataset.data_dictionary.csv`) |
| `UKB_CODINGS` | RAP codings table (`*.codings.csv`) |

In this CSV export, embedded quotes are escaped with a backslash, so every reader uses `escapechar="\\"`.

### Inputs from the data-preparation step

The scripts expect these files in `data/derived/`. They are built from UK Biobank Category 130 (employment history),
baseline fields and the Olink data; the work-history panel follows the R package
[ukbcareer](https://github.com/jiezhang-cn/ukbcareer).

| File | Content |
|---|---|
| `wh_annual.rds`, `wh_cohort.rds`, `wh_jobs.rds` | Person-year work-history panel (ages 16-75, main job per year), one row per Category 130 participant, cleaned job spells |
| `occ_scales_soc2000.csv`, `jem_onet_soc2000.csv` | Occupation-level scales by SOC2000 unit group (CAMSIS, ISEI, SIOPS, wages; O\*NET scales through a SOC2000-O\*NET crosswalk) |
| `ukb_baseline_core.csv`, `ukb_cat130_wide.csv`, `ukb_aim2_extra.csv`, `baseline_v1.rds` | Baseline, Category 130 and covariate fields |
| `olink_participants.csv`, `olink_i0_eids.csv`, `olink_proteins.csv`, `baseline_olink_i0.csv.gz` | Olink participants, assays and baseline covariates of the Olink participants |

### Public resources

Expected under `external/`:

| Folder | Source |
|---|---|
| `olink_assay/` | UK Biobank Resource 1013 (`olink_assay.dat`) |
| `annotation/` | GO (org.Hs.eg.db), KEGG 2021 (Enrichr), Reactome, Human Protein Atlas, STRING v12.0 |
| `ma2026_suppl/` | Ma et al. 2026, Supplementary Data 1 (42 common diseases and their ICD-10 codes) |
| `eldjarn2023/` | Eldjarn et al. 2023, *Nature*, Supplementary Table 6 (Olink-SomaScan correlations) |
| `heritage/` | HERITAGE Family Study SomaScan data (Robbins et al. 2021; MoTrPAC Data Hub) |
| `panmonogenic/` | Pan-monogenic condition-level SomaScan table (Sparks et al. 2024), downloaded by `code/aim3/00b_fetch_panmonogenic.py` |
| `ggseg_dk/` | Desikan-Killiany region names, written by `code/aim4/00_ggseg_geometry.R` |

## Running

Run every script from the repository root. Each script's header lists its inputs, outputs and command line.
Intermediate files go to `data/derived/`, results to `results/aim1/` ... `results/aim4/`.

1. **Part 1:** `01` -> `05` in `code/aim1/` (R).
2. **Part 2:** `01a`, `01`, `02`, `03`, `04a`, `04b`, `05`, `06`, `07`, `08`, `09a`, `09b`, `09c`, `10`, `11a`, `11b`, `12` in `code/aim2/`.
3. **Part 3:** `00a`, `00b`, `01`, `02`, `03`, `04`, `05`, `05a`, `05b`, `06`, `07x`, `07a`, `07b`, `07c`, `07d`, `07e`, `07f`, `08`, `08b`, `09a`, `09` in `code/aim3/`.
4. **Part 4:** `00`, `01`, `02`, `03`, `03b`, `04` in `code/aim4/`.

## Software

R 4.6.1: data.table 1.18.6.1, MASS 7.3.65, mice 3.19.0, glmnet 5.1, survival 3.8.6, readxl 1.6.0, WGCNA 1.74,
fastcluster 1.3.0, clusterProfiler 4.20.3, AnnotationDbi 1.74.0, org.Hs.eg.db 3.23.1, igraph 2.3.4, ukbnmr 3.4,
ggseg 2.2.1, ggseg.formats 0.0.4.

Python 3.15.1: numpy 2.5.4, pandas 3.1.0, scipy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0, lightgbm 4.7.0.
