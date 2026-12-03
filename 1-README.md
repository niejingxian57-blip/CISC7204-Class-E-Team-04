# LightGBM-Based House Price Prediction in Ames, Iowa

University of Macau · CISC7204 Data Science and Data Visualization · Class E, Team 04

## Project overview and research questions

The project predicts residential sale prices in Ames, Iowa (2006–2010). How accurately can a refined LightGBM model predict log sale prices, and how does it compare with fixed-fold regression references? Where do errors concentrate and what features influence model predictions?

The objectives are to use reproducible data preparation, improve upon the ordinal LightGBM and linear regression baselines, document prediction limitations and export a validated prediction CSV.

## Dataset sources and permissions

The Kaggle competition supplies `train.csv` (1,460 rows × 81 columns) and `test.csv` (1,459 × 80). There are 79 predictors, an `Id` column and a training-only `SalePrice` target. Dean De Cock’s Journal of Statistics Education article supplies background and variable context. The notebooks train from the Kaggle CSVs only. [Competition data](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) · [Ames source article](https://doi.org/10.1080/10691898.2011.11889627)

The course archive includes the competition inputs, source data dictionary (with two field headings aligned to the CSV names), saved results and figures used in the assessment. The separate GitHub package contains the notebooks with saved outputs cleared, the Codebook, dependencies and documentation. Keep the CSVs, original competition dictionary, generated results and private course materials in the course copy. Obtain the competition files directly from Kaggle under its rules before running the GitHub copy. [Competition rules](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/rules)

## Repository structure

| Root-relative path | Contents |
|---|---|
| `3-01_Data_Visualization_and_Feature_Analysis.ipynb` | EDA, missingness and feature previews |
| `3-02_LightGBM_Model_Comparison_and_Final_Conclusion.ipynb` | Preprocessing, tuning, CV, diagnostics, export and TreeSHAP |
| `2-Data sets/train.csv`, `2-Data sets/test.csv`, `7-data_description.txt` | Course archive inputs and source dictionary |
| `8-requirements.txt`, `4-Codebook.md` | Dependencies and project feature definitions |
| `6-output/figures/` | 12 EDA and 22 modelling figures |
| `6-output/full_cv_final_model_comparison.csv` | All 24 full-data CV configurations |
| `6-output/price_group_errors.csv`, `6-output/holdout_comparison.csv` | Development diagnostics |
| `6-output/lightgbm_experiment_summary.json` | Saved configuration, metrics and library versions |
| `6-output/lightgbm_final_submission.csv` | Final 1,459-row predictions in USD |
| `6-output/Final_Analysis_and_Conclusion.md` | English detailed analysis and summary |
| `9-GitHub_URL.md` | Public repository address |

## Installation and execution

Open a terminal in the extracted folder containing both notebooks. Use the folder as the notebook kernel working directory. Both notebooks resolve paths from `Path.cwd()`, read both CSVs from `2-Data sets/` and use `6-output/figures/`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r 8-requirements.txt
python -m notebook
```

On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` for activation. Select the environment’s Python kernel and run all cells in Notebook 01, then Notebook 02. Each notebook independently reads the raw CSVs. Run in a copy if you need to preserve archived artifacts. For LightGBM import or OpenMP errors, follow the official installation guidance for the target OS. [LightGBM installation guide](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html)

Original minimum requirements are in 8-requirements.txt. The saved modelling summary records LightGBM 4.7.0, scikit-learn 1.9.0, pandas 3.0.3 and NumPy 2.4.6. Check actual versions and platform before comparing results. All 15 EDA code cells were executed through IPython in an isolated copy. The original modelling feature transformers were checked on a fold and test inputs. Full model search and refit results are from the archived run.

## Method and evaluation

Train on log1p(SalePrice). Keep the raw sales, engineer structural features per row, and fit learned transformations inside training folds. Compare models on fixed splits. The selected configuration is `LightGBM_rich_extra_trees`, using RichHouseFeatures, NativeCategories and LightGBM with extra_trees enabled.

On the full 1,460-row five-fold selection CV, the mean log RMSE is **0.12473** and pooled OOF log RMSE is **0.12568**. Relative fold-mean reductions are **7.97%** against ordinal baseline LightGBM (0.13554) and **10.49%** against linear regression (0.13935). The mean averages fold RMSEs. The pooled metric takes the RMSE once over all fold-out predictions. The final refit reverses log1p via expm1 and clips values to at least USD 1. Verify 1,459 unique IDs in test-file order with finite positive prices.

## Key findings and visuals

- `6-output/figures/eda_02_target_distribution.png` shows lower skew after log1p (1.883 to 0.121).
- `6-output/figures/lgbm_09_price_group_errors.png` shows development OOF error. Q4 has the highest selected-model USD MAE (about $24,995) and Q1 its highest log RMSE (0.15754).
- `6-output/figures/lgbm_21_final_treeshap_summary.png` ranks QualityTotalSF first across the first 300 unlabelled test records. These are contributions to model predictions in log units.
- `6-output/figures/lgbm_16_full_data_audit.png` compares fold means and fold-level variation. Error bars are fold standard deviations.

## Limitations

The historical, single-city data, differing tuning budgets and reuse of labelled data for selection constrain generalisation. The reused 20% split is diagnostic. Independent testing, a verified Kaggle score, more precise structural missingness and improved rare-home validation remain open.

## Team contributions

Team 04’s work covers coordination, analysis and quality review, notebook development, course liaison, documentation and reporting. The Final Report records the individual contributions documented by the team.

## Public GitHub repository

https://github.com/niejingxian57-blip/CISC7204-Class-E-Team-04

The same address is recorded in [9-GitHub_URL.md](9-GitHub_URL.md).
