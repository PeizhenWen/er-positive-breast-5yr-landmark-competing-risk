# Recurrence and Competing Mortality After 5 Disease-Free Years in Early ER-Positive, HER2-Negative Breast Cancer

Standalone reproducible Python 3.10 and R 4.5.3 competing-risk modeling pipeline, independent R verification suite, decision-curve and life-table context outputs, publication vector figure generator, and SHA-256 checksum manifest evaluating late recurrence versus competing mortality after 5 disease-free years in early ER-positive breast cancer (strict >5.0-year landmark cohorts: SCAN-B, METABRIC, TCGA-BRCA luminal A/B, and GSE20685 Kao luminal-enriched subtypes IV–VI; *N* = 4,068).

> **Versioning note:** All scripts resolve paths dynamically relative to the repository root (`Path(__file__).resolve().parents[1]` / script directory parent) with zero external workspace dependencies.

## Contents

### `code/`
- `code/01_prepare_cohorts.py` — Raw public-data verification, patient-level deduplication, strict >5.0-year landmark assembly, and Nordic assay-concordance audit.
- `code/05_csh_validation_analysis.py` — Core unpenalized cause-specific Cox likelihood, joint competing-risk CIF integration (`CIF1 + CIF2 <= 1.0`), Aalen–Johansen, IPCW metrics, and DCA utilities.
- `code/06_parsimonious_competing_risk_rebuild.py` — Primary `CTS5-CR` (1+2 df) and `Parsim-4df` (4+2 df) 5-fold OOF validation (`n = 2,413` complete cases and `n = 2,653` full CTS5-evaluable), 3-year mature window, conditional IPCW & weight-truncation sensitivities, bidirectional locked cross-era validation and baseline-and-slope recalibration, piecewise NSABP B-42 scenario boundaries, quantitative bias analysis, and OOF IPCW DCA.
- `code/07_r_independent_verification.R` — Independent R 4.5.3 (`survival` + `cmprsk`) verification of 18/18 CIF/KM and cause-specific Cox checkpoints (`max |Python - R| <= 2.26e-9`), Gray's tests, and Fine–Gray subdistribution HRs with exact `vcov` Wald 95% CIs.
- `code/08_generate_figures.py` — Vector PDF and 300-DPI PNG generator for Figures 1–3 and Supplementary Figures S1–S4.

### `results/`
- `results/master_results.json` — Complete aggregate analytical output ledger.
- `results/r_independent_verification.json` — Independent R 4.5.3 verification output and 18/18 parity report.
- `results/stats_ledger.json` — Single-pass `ROUND_HALF_UP` manuscript headline ledger.
- `results/cohort_prep_summary.json`, `results/nordic_concordance.json`, `results/who_2023_lifetable_summary.json` — Cohort flow, Nordic concordance, and WHO life-table aggregate summaries.
- `results/age_cif_curves.csv`, `results/age_spline_hr.csv`, `results/dca_scanb_5y.csv`, `results/dca_metabric_10y_all.csv`, `results/dca_metabric_10y_gt65.csv`, `results/who_2023_lifetable_transport.csv` — Plotting tables.

### `environment/`
- `environment/python_environment.txt` — Python 3.10 package versions.
- `environment/r_session_info.txt` — R 4.5.3 session info (`survival 3.8.6`, `cmprsk 2.2.12`).
- `environment/manifest_sha256.json` — SHA-256 checksums for all tracked code and frozen aggregate results.

## Standalone Reproduction

1. Install Python (3.10) and R (4.5.3) dependencies from `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Download the open-access upstream cohorts (SCAN-B Mendeley Data `doi:10.17632/yzxtxn4nmd.4`, METABRIC & TCGA-BRCA from cBioPortal, GSE20685 from NCBI GEO, and WHO female life tables `LIFE_0000000030`) into `data/raw/` and run `python code/01_prepare_cohorts.py` to generate `results/cohorts/*.csv`.
3. Run `python code/06_parsimonious_competing_risk_rebuild.py` to regenerate `results/master_results.json`, `results/stats_ledger.json`, and all plotting CSVs.
4. Run `Rscript code/07_r_independent_verification.R` to verify exact 18/18 Python–R parity and generate `results/r_independent_verification.json`.
5. Run `python code/08_generate_figures.py` to regenerate all publication PDFs (`figures/Figure_1..3.pdf` and `figures/Figure_S1..S4.pdf`).
