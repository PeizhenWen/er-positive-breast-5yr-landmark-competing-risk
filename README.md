# Late Recurrence and Competing Mortality After 5 Disease-Free Years in Estrogen Receptor–Positive Breast Cancer

Data-acquisition scripts, statistical models, figure code, and aggregate summary files accompanying the study above. All analyses use publicly accessible datasets.

## Contents

### `code/`
- `code/01_prepare_cohorts.py`
- `code/02_competing_risk_modeling.R`
- `code/03_dca_nri_lifetable.py`
- `code/04_export_tables_csv.py`
- `code/05_generate_figures.py`
- `code/08_upgrade_csh_validation.py`
- `code/tnr_nogrid_mpl.py`

### `results/`
- `results/cohort_prep_summary.json`
- `results/master_results.json`
- `results/nordic_concordance.json`
- `results/r_competing_risk_results.json`

### `environment/`
- `environment/raw_data_sha256.json`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and/or R dependencies listed in `environment/`.
2. Retrieve the public source datasets using the acquisition scripts in `code/`.
3. Execute the analytical and statistical scripts in `code/` to regenerate `results/master_results.json` and derived summary tables.
4. Run the figure-generation script(s) in `code/` to reproduce the publication figures in `figures/`.
