# Strict pre-season feature-set crop-yield backtests

## Inputs and target coverage

The pipeline reads, but never changes, these prepared files:

- `data/processed/preseason_variants/kaggle_only_1997_2014_preseason_all_features.csv`
- `data/processed/preseason_variants/kaggle_plus_des_1997_2021_preseason_all_features.csv`

The Kaggle-only file has 885 target rows, with Kaggle targets from 1997 through
2014. The Kaggle+DES file has the same 885 keys and target values through 2014,
then 356 DES_APY target rows from 2015 through 2021. Since Kaggle-only has no
targets after 2014, the pipeline does not produce Kaggle-only forecasts for
later years.

## Feature timing and leakage policy

The script recomputes and compares three predictor sets:

- Exact prior-year yield lags only.
- Verified prior-season weather and static SoilGrids only.
- Exact prior-year yield lags plus verified prior-season weather and soil.

The project has no crop-specific sowing calendar, so this run uses the
user-selected season-start cutoffs: Kharif June 1 and Rabi November 1.
`pre_weather_*` values are verified against `data/processed/weather_stage_features.csv`
at `year_start - 1` for every available value, then reconstructed from that source.
Kharif source windows are June 1-August 1 and August 1-October 1; Rabi source
windows are November 1-January 1 and January 1-March 1 (end dates exclusive).
Prior-year Rabi weather ends by March 1 of the forecast year, before the
November 1 cutoff. `valid_days` is audited as coverage metadata and excluded as
a predictor.

Prepared satellite columns also match the prior-year MODIS seasonal export.
However, the stage extraction code and exact observation date ranges are not in
the workspace. Satellite features are therefore excluded; their `pre_` prefix
and year shift alone do not prove availability before a forecast cutoff.

Static SoilGrids features are included only after checking all 13 dataset
districts against the unique district soil table and comparing every row's soil
values to the joined source. Supplied lag columns sometimes had stale values or
mismatches; they are discarded and recomputed from exact prior calendar years
within district/crop/season. Missing predictors are imputed inside each
training-fold pipeline. Missing targets are errors; they are never imputed.

Target-year area and production are excluded because they are harvest outcomes.
`target_source` is retained only for reporting, not as a predictor.
`pre_weather_*` and `pre_sat_*` are excluded: their date-generation code and
forecast cutoffs are not present in the workspace. The tracked weather-stage
pipeline uses early/vegetative windows during the target season, so feature
names alone are not evidence of pre-season availability.

## Splits and model selection

For each crop, one pooled model with season as a categorical predictor is
compared against separate Kharif and Rabi models. Every forecast-year fold
trains only on earlier years, holding all target-year districts/seasons out.
Validation years 2005-2010 select feature set, strategy, model, and ensemble
weights; final backtest years start in 2011 and are never used for selection.
Kaggle-only ends in 2014; Kaggle+DES continues to 2021 and reports target source.

Candidates are Ridge, Elastic Net, Extra Trees, HistGradientBoosting, and
CatBoost. The top two models within each feature-set/strategy pair are blended
at weights 0.25/0.75, 0.50/0.50, and 0.75/0.25, selected by validation
predictions only. The previous-year baseline uses exact lag1 and falls back to
the training-only crop/season mean if unavailable. Imputers and scalers are
fitted separately in each fold.

## Outputs

Every execution creates a unique subfolder under `machine_learning/results/`.
The script writes audit files before modeling and updates prediction, metric,
selection, and validation-score files atomically as dataset/crop/season runs
complete. A partial run therefore retains completed groups.

Important files in a run folder:

- `audit_and_results_report.md` — concise audit, methodology, selected results,
  and limitations.
- `dataset_summary.csv`, `coverage_by_source_crop_season.csv`,
  `target_coverage_by_year.csv` — target coverage and source.
- `feature_missingness.csv`, `feature_timing_audit.csv`, `lag_audit.csv` —
  feature and lag audit.
- `validation_candidate_scores.csv`,
  `validation_candidate_scores_per_year.csv`, `selected_feature_sets.csv` —
  validation-only comparisons and selected configurations.
- `feature_availability_by_year.csv` — availability per predictor by source,
  year, crop, and season.
- `prediction_level_errors.csv` — actuals, predictions, source, and signed and
  absolute errors for selected methods and baselines.
- `metrics_per_year.csv`, `metrics_pooled.csv` — MAE, RMSE, R², bias, and sample
  counts by year, crop-season, and pooled crop, for each feature set and
  selected approach.
- `feature_set_comparison.csv` — validation and final-test MAE gains against
  the lag-only model and previous-year baseline.
- `common_year_backtest_comparison.csv` — selected-method results on matched
  forecast keys across the two input datasets.
- `selected_model_artifacts/` — selected models or baseline descriptors fitted
  through the dataset's latest available target year.

R² is undefined for a single-row group and is recorded as missing in that case.
Bias is mean prediction minus actual yield, in the target's yield units.

## Run commands

From PowerShell:

```powershell
python C:\AgriScope\machine_learning\run_preseason_yield_backtest.py --quick
python C:\AgriScope\machine_learning\run_preseason_yield_backtest.py
```

`--quick` runs one validation year with Ridge and Extra Trees, does not score
test years, and does not save model artifacts. Run it before the full backtest.

## Limitations

The satellite stage dates remain unverified and are excluded. The weather
features are prior-year aggregates; no crop-specific planting calendar is
stored in the project, so the selected season-start cutoff is an explicit
assumption. Kaggle-to-DES source transition may change target measurement.
Historical backtests do not prove future accuracy; preserve a future year not
used in development for prospective evaluation.
