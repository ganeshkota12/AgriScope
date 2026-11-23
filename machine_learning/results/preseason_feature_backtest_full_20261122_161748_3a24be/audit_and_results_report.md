# Strict pre-season crop-yield feature-set backtest

Run type: **FULL BACKTEST**

## Input audit

| dataset | rows | columns | first_year | last_year | unique_years | duplicate_keys | missing_targets | target_sources |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kaggle_only | 885.000 | 49.000 | 1997.000 | 2014.000 | 18.000 | 0.000 | 0.000 | Kaggle_crop_production |
| kaggle_plus_des | 1241.000 | 49.000 | 1997.000 | 2021.000 | 25.000 | 0.000 | 0.000 | DES_APY|Kaggle_crop_production |

The Kaggle-only input ends in 2014. Kaggle+DES has the same targets through 2014 and DES_APY targets thereafter. Inputs are read-only.

## Feature timing audit

- Forecast cutoffs used: before Kharif June 1 and before Rabi November 1. The project has no crop-specific sowing calendar; these are the season-start cutoffs selected for this run.
- `pre_weather_*` values were compared field-by-field with `weather_stage_features.csv` at exactly `year_start - 1`; every available prepared value matched. Weather was then reattached from that source, not taken from the target year.
- Kharif source windows are June 1-August 1 and August 1-October 1 (end dates exclusive). Rabi windows are November 1-January 1 and January 1-March 1 (end dates exclusive), with Rabi labeled by its start year. The prior Rabi windows therefore end by March 1 of the forecast year, before the selected November 1 cutoff.
- The prepared satellite fields also matched the prior-year seasonal source values, but the stage aggregation code and exact observation date ranges are absent. All satellite features are excluded rather than inferred safe from their names or year shift.
- Static SoilGrids fields are included only after confirming all 13 unique districts match the soil source and every prepared value matches its district source value. `valid_days` is audited but excluded as coverage metadata.
- Target-year area, production, yield, and transformations of them are never predictors. Yield lags are recomputed from exact earlier years, grouped by district/crop/season. Imputation and scaling are fitted inside each training fold.

See `feature_timing_audit.csv` and `lag_audit.csv` for per-column evidence.

### Timing-audit dispositions

| dataset | decision | features |
| --- | --- | --- |
| kaggle_only | excluded_coverage_metadata | 2.000 |
| kaggle_only | excluded_reporting_metadata | 1.000 |
| kaggle_only | excluded_target_year_outcome | 2.000 |
| kaggle_only | excluded_unreviewed | 2.000 |
| kaggle_only | excluded_unverified_satellite_dates | 9.000 |
| kaggle_only | grouping_or_split_only | 4.000 |
| kaggle_only | included_recomputed_prior_yield | 3.000 |
| kaggle_only | included_verified_prior_season_weather | 10.000 |
| kaggle_only | included_verified_static_soil | 15.000 |
| kaggle_only | target_only | 1.000 |
| kaggle_plus_des | excluded_coverage_metadata | 2.000 |
| kaggle_plus_des | excluded_reporting_metadata | 1.000 |
| kaggle_plus_des | excluded_target_year_outcome | 2.000 |
| kaggle_plus_des | excluded_unreviewed | 2.000 |
| kaggle_plus_des | excluded_unverified_satellite_dates | 9.000 |
| kaggle_plus_des | grouping_or_split_only | 4.000 |
| kaggle_plus_des | included_recomputed_prior_yield | 3.000 |
| kaggle_plus_des | included_verified_prior_season_weather | 10.000 |
| kaggle_plus_des | included_verified_static_soil | 15.000 |
| kaggle_plus_des | target_only | 1.000 |

### Lag audit

| dataset | feature | provided_nonmissing | source_nonmissing | compared | matches | mismatches | provided_without_source | definition |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kaggle_only | yield_lag1 | 833.000 | 803.000 | 803.000 | 803.000 | 0.000 | 30.000 | Same district/crop/season target from year_start - 1 |
| kaggle_only | yield_lag2 | 781.000 | 752.000 | 752.000 | 726.000 | 26.000 | 29.000 | Same district/crop/season target from year_start - 2 |
| kaggle_only | yield_roll3 | 833.000 | 832.000 | 832.000 | 771.000 | 61.000 | 1.000 | Mean of available exact lags at t-1, t-2, and t-3 |
| kaggle_plus_des | yield_lag1 | 1189.000 | 1154.000 | 1154.000 | 1154.000 | 0.000 | 35.000 | Same district/crop/season target from year_start - 1 |
| kaggle_plus_des | yield_lag2 | 1137.000 | 1102.000 | 1102.000 | 1075.000 | 27.000 | 35.000 | Same district/crop/season target from year_start - 2 |
| kaggle_plus_des | yield_roll3 | 1189.000 | 1185.000 | 1185.000 | 1118.000 | 67.000 | 4.000 | Mean of available exact lags at t-1, t-2, and t-3 |

## Evaluation design

- Expanding rolling-origin folds keep all districts and seasons from a forecast year out of that fold's training data.
- Validation years: 2005-2010. Final backtest years: 2011 onward (Kaggle-only through 2014; Kaggle+DES through 2021). No final-backtest score is used to select features, model, architecture, or ensemble weight.
- For each crop, validation compares one pooled model with `season` as a categorical input against separate Kharif/Rabi models.
- Feature sets: exact prior-yield lags only; verified prior-season weather and static soil only; and lags plus those verified features. Satellite is omitted because its dates cannot be verified.
- Ridge, Elastic Net, Extra Trees, HistGradientBoosting, and CatBoost are tested. The top two validation models within each feature-set/approach pair are blended with weights 0.25/0.75, 0.50/0.50, and 0.75/0.25. Weights and winners are selected using validation predictions only.
- The `PreviousYearYield` baseline uses exact lag1 and falls back to the training-only crop/season mean if lag1 is unavailable.

## Validation-selected configurations

| dataset | crop | feature_set | approach | candidate | model_members | model_weights | validation_mean_annual_mae | validation_mae_gain_vs_previous_year_baseline | overall_selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kaggle_only | Dry chillies | prior_yield_lags_only | pooled_crop | Ridge_a10 | Ridge_a10 | 1.00 | 0.671 | 0.119 | 1.000 |
| kaggle_only | Dry chillies | verified_weather_soil_only | pooled_crop | ExtraTrees | ExtraTrees | 1.00 | 0.870 | -0.080 | 0.000 |
| kaggle_only | Dry chillies | prior_yield_lags_plus_weather_soil | pooled_crop | Blend_elasticnet_a01_w0.75_ridge_a50_w0.25 | ElasticNet_a01|Ridge_a50 | 0.75|0.25 | 0.678 | 0.113 | 0.000 |
| kaggle_only | Rice | prior_yield_lags_only | separate_seasons | Ridge_a10 | Ridge_a10 | 1.00 | 0.354 | 0.024 | 1.000 |
| kaggle_only | Rice | verified_weather_soil_only | pooled_crop | ExtraTrees | ExtraTrees | 1.00 | 0.415 | -0.037 | 0.000 |
| kaggle_only | Rice | prior_yield_lags_plus_weather_soil | pooled_crop | Blend_elasticnet_a01_w0.75_catboost_w0.25 | ElasticNet_a01|CatBoost | 0.75|0.25 | 0.367 | 0.011 | 0.000 |
| kaggle_plus_des | Dry chillies | prior_yield_lags_only | pooled_crop | Ridge_a10 | Ridge_a10 | 1.00 | 0.671 | 0.119 | 1.000 |
| kaggle_plus_des | Dry chillies | verified_weather_soil_only | pooled_crop | ExtraTrees | ExtraTrees | 1.00 | 0.870 | -0.080 | 0.000 |
| kaggle_plus_des | Dry chillies | prior_yield_lags_plus_weather_soil | pooled_crop | Blend_elasticnet_a01_w0.75_ridge_a50_w0.25 | ElasticNet_a01|Ridge_a50 | 0.75|0.25 | 0.678 | 0.113 | 0.000 |
| kaggle_plus_des | Rice | prior_yield_lags_only | separate_seasons | Ridge_a10 | Ridge_a10 | 1.00 | 0.354 | 0.024 | 1.000 |
| kaggle_plus_des | Rice | verified_weather_soil_only | pooled_crop | ExtraTrees | ExtraTrees | 1.00 | 0.415 | -0.037 | 0.000 |
| kaggle_plus_des | Rice | prior_yield_lags_plus_weather_soil | pooled_crop | Blend_elasticnet_a01_w0.75_catboost_w0.25 | ElasticNet_a01|CatBoost | 0.75|0.25 | 0.367 | 0.011 | 0.000 |

## Validation pooled-crop comparison

| dataset | crop | feature_set | approach | candidate | method_role | n | mae | rmse | r2 | bias |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kaggle_only | Dry chillies | previous_year_yield_baseline | season_specific_baseline | PreviousYearYield | baseline | 145.000 | 0.776 | 1.039 | 0.182 | -0.032 |
| kaggle_only | Dry chillies | prior_yield_lags_only | pooled_crop | Ridge_a10 | feature_set_best | 145.000 | 0.655 | 0.866 | 0.432 | -0.024 |
| kaggle_only | Dry chillies | prior_yield_lags_only | pooled_crop | Ridge_a10 | overall_selected | 145.000 | 0.655 | 0.866 | 0.432 | -0.024 |
| kaggle_only | Dry chillies | prior_yield_lags_plus_weather_soil | pooled_crop | Blend_elasticnet_a01_w0.75_ridge_a50_w0.25 | feature_set_best | 145.000 | 0.663 | 0.864 | 0.434 | -0.057 |
| kaggle_only | Dry chillies | verified_weather_soil_only | pooled_crop | ExtraTrees | feature_set_best | 145.000 | 0.867 | 1.064 | 0.142 | -0.592 |
| kaggle_only | Rice | previous_year_yield_baseline | season_specific_baseline | PreviousYearYield | baseline | 156.000 | 0.378 | 0.527 | 0.576 | 0.021 |
| kaggle_only | Rice | prior_yield_lags_only | separate_seasons | Ridge_a10 | feature_set_best | 156.000 | 0.354 | 0.471 | 0.662 | -0.024 |
| kaggle_only | Rice | prior_yield_lags_only | separate_seasons | Ridge_a10 | overall_selected | 156.000 | 0.354 | 0.471 | 0.662 | -0.024 |
| kaggle_only | Rice | prior_yield_lags_plus_weather_soil | pooled_crop | Blend_elasticnet_a01_w0.75_catboost_w0.25 | feature_set_best | 156.000 | 0.367 | 0.475 | 0.656 | -0.053 |
| kaggle_only | Rice | verified_weather_soil_only | pooled_crop | ExtraTrees | feature_set_best | 156.000 | 0.415 | 0.492 | 0.631 | -0.188 |
| kaggle_plus_des | Dry chillies | previous_year_yield_baseline | season_specific_baseline | PreviousYearYield | baseline | 145.000 | 0.776 | 1.039 | 0.182 | -0.032 |
| kaggle_plus_des | Dry chillies | prior_yield_lags_only | pooled_crop | Ridge_a10 | feature_set_best | 145.000 | 0.655 | 0.866 | 0.432 | -0.024 |
| kaggle_plus_des | Dry chillies | prior_yield_lags_only | pooled_crop | Ridge_a10 | overall_selected | 145.000 | 0.655 | 0.866 | 0.432 | -0.024 |
| kaggle_plus_des | Dry chillies | prior_yield_lags_plus_weather_soil | pooled_crop | Blend_elasticnet_a01_w0.75_ridge_a50_w0.25 | feature_set_best | 145.000 | 0.663 | 0.864 | 0.434 | -0.057 |
| kaggle_plus_des | Dry chillies | verified_weather_soil_only | pooled_crop | ExtraTrees | feature_set_best | 145.000 | 0.867 | 1.064 | 0.142 | -0.592 |
| kaggle_plus_des | Rice | previous_year_yield_baseline | season_specific_baseline | PreviousYearYield | baseline | 156.000 | 0.378 | 0.527 | 0.576 | 0.021 |
| kaggle_plus_des | Rice | prior_yield_lags_only | separate_seasons | Ridge_a10 | feature_set_best | 156.000 | 0.354 | 0.471 | 0.662 | -0.024 |
| kaggle_plus_des | Rice | prior_yield_lags_only | separate_seasons | Ridge_a10 | overall_selected | 156.000 | 0.354 | 0.471 | 0.662 | -0.024 |
| kaggle_plus_des | Rice | prior_yield_lags_plus_weather_soil | pooled_crop | Blend_elasticnet_a01_w0.75_catboost_w0.25 | feature_set_best | 156.000 | 0.367 | 0.475 | 0.656 | -0.053 |
| kaggle_plus_des | Rice | verified_weather_soil_only | pooled_crop | ExtraTrees | feature_set_best | 156.000 | 0.415 | 0.492 | 0.631 | -0.188 |

## Final backtest pooled-crop comparison

| dataset | crop | feature_set | approach | candidate | method_role | target_source | n | mae | rmse | r2 | bias |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kaggle_only | Dry chillies | previous_year_yield_baseline | season_specific_baseline | PreviousYearYield | baseline | Kaggle_crop_production | 94.000 | 0.806 | 0.991 | 0.528 | -0.312 |
| kaggle_only | Dry chillies | prior_yield_lags_only | pooled_crop | Ridge_a10 | feature_set_best | Kaggle_crop_production | 94.000 | 0.782 | 0.993 | 0.525 | -0.311 |
| kaggle_only | Dry chillies | prior_yield_lags_only | pooled_crop | Ridge_a10 | overall_selected | Kaggle_crop_production | 94.000 | 0.782 | 0.993 | 0.525 | -0.311 |
| kaggle_only | Dry chillies | prior_yield_lags_plus_weather_soil | pooled_crop | Blend_elasticnet_a01_w0.75_ridge_a50_w0.25 | feature_set_best | Kaggle_crop_production | 94.000 | 0.812 | 1.022 | 0.498 | -0.357 |
| kaggle_only | Dry chillies | verified_weather_soil_only | pooled_crop | ExtraTrees | feature_set_best | Kaggle_crop_production | 94.000 | 1.161 | 1.427 | 0.021 | -0.764 |
| kaggle_only | Rice | previous_year_yield_baseline | season_specific_baseline | PreviousYearYield | baseline | Kaggle_crop_production | 104.000 | 0.391 | 0.516 | 0.626 | -0.131 |
| kaggle_only | Rice | prior_yield_lags_only | separate_seasons | Ridge_a10 | feature_set_best | Kaggle_crop_production | 104.000 | 0.343 | 0.421 | 0.752 | -0.131 |
| kaggle_only | Rice | prior_yield_lags_only | separate_seasons | Ridge_a10 | overall_selected | Kaggle_crop_production | 104.000 | 0.343 | 0.421 | 0.752 | -0.131 |
| kaggle_only | Rice | prior_yield_lags_plus_weather_soil | pooled_crop | Blend_elasticnet_a01_w0.75_catboost_w0.25 | feature_set_best | Kaggle_crop_production | 104.000 | 0.353 | 0.424 | 0.748 | -0.153 |
| kaggle_only | Rice | verified_weather_soil_only | pooled_crop | ExtraTrees | feature_set_best | Kaggle_crop_production | 104.000 | 0.461 | 0.542 | 0.588 | -0.266 |
| kaggle_plus_des | Dry chillies | previous_year_yield_baseline | season_specific_baseline | PreviousYearYield | baseline | DES_APY|Kaggle_crop_production | 268.000 | 1.064 | 1.466 | 0.254 | 0.073 |
| kaggle_plus_des | Dry chillies | prior_yield_lags_only | pooled_crop | Ridge_a10 | feature_set_best | DES_APY|Kaggle_crop_production | 268.000 | 0.940 | 1.281 | 0.430 | 0.074 |
| kaggle_plus_des | Dry chillies | prior_yield_lags_only | pooled_crop | Ridge_a10 | overall_selected | DES_APY|Kaggle_crop_production | 268.000 | 0.940 | 1.281 | 0.430 | 0.074 |
| kaggle_plus_des | Dry chillies | prior_yield_lags_plus_weather_soil | pooled_crop | Blend_elasticnet_a01_w0.75_ridge_a50_w0.25 | feature_set_best | DES_APY|Kaggle_crop_production | 268.000 | 0.944 | 1.272 | 0.438 | -0.000 |
| kaggle_plus_des | Dry chillies | verified_weather_soil_only | pooled_crop | ExtraTrees | feature_set_best | DES_APY|Kaggle_crop_production | 268.000 | 1.247 | 1.620 | 0.088 | -0.577 |
| kaggle_plus_des | Rice | previous_year_yield_baseline | season_specific_baseline | PreviousYearYield | baseline | DES_APY|Kaggle_crop_production | 286.000 | 0.358 | 0.486 | 0.666 | -0.035 |
| kaggle_plus_des | Rice | prior_yield_lags_only | separate_seasons | Ridge_a10 | feature_set_best | DES_APY|Kaggle_crop_production | 286.000 | 0.329 | 0.422 | 0.748 | -0.063 |
| kaggle_plus_des | Rice | prior_yield_lags_only | separate_seasons | Ridge_a10 | overall_selected | DES_APY|Kaggle_crop_production | 286.000 | 0.329 | 0.422 | 0.748 | -0.063 |
| kaggle_plus_des | Rice | prior_yield_lags_plus_weather_soil | pooled_crop | Blend_elasticnet_a01_w0.75_catboost_w0.25 | feature_set_best | DES_APY|Kaggle_crop_production | 286.000 | 0.338 | 0.429 | 0.740 | -0.106 |
| kaggle_plus_des | Rice | verified_weather_soil_only | pooled_crop | ExtraTrees | feature_set_best | DES_APY|Kaggle_crop_production | 286.000 | 0.492 | 0.577 | 0.530 | -0.370 |

### Feature-set gains (positive MAE gain means lower error)

| dataset | crop | feature_set | approach | validation_mae_gain_vs_previous_year_baseline | validation_mae_gain_vs_lags_only_best | test_mae_gain_vs_previous_year_baseline | test_mae_gain_vs_lags_only_best |
| --- | --- | --- | --- | --- | --- | --- | --- |
| kaggle_only | Dry chillies | prior_yield_lags_only | pooled_crop | 0.119 | 0.000 | 0.024 | 0.000 |
| kaggle_only | Dry chillies | verified_weather_soil_only | pooled_crop | -0.080 | -0.199 | -0.355 | -0.378 |
| kaggle_only | Dry chillies | prior_yield_lags_plus_weather_soil | pooled_crop | 0.113 | -0.006 | -0.006 | -0.030 |
| kaggle_only | Rice | prior_yield_lags_only | separate_seasons | 0.024 | 0.000 | 0.049 | 0.000 |
| kaggle_only | Rice | verified_weather_soil_only | pooled_crop | -0.037 | -0.061 | -0.070 | -0.119 |
| kaggle_only | Rice | prior_yield_lags_plus_weather_soil | pooled_crop | 0.011 | -0.013 | 0.039 | -0.010 |
| kaggle_plus_des | Dry chillies | prior_yield_lags_only | pooled_crop | 0.119 | 0.000 | 0.124 | 0.000 |
| kaggle_plus_des | Dry chillies | verified_weather_soil_only | pooled_crop | -0.080 | -0.199 | -0.183 | -0.307 |
| kaggle_plus_des | Dry chillies | prior_yield_lags_plus_weather_soil | pooled_crop | 0.113 | -0.006 | 0.120 | -0.004 |
| kaggle_plus_des | Rice | prior_yield_lags_only | separate_seasons | 0.024 | 0.000 | 0.030 | 0.000 |
| kaggle_plus_des | Rice | verified_weather_soil_only | pooled_crop | -0.037 | -0.061 | -0.134 | -0.163 |
| kaggle_plus_des | Rice | prior_yield_lags_plus_weather_soil | pooled_crop | 0.011 | -0.013 | 0.020 | -0.010 |

## Kharif/Rabi final backtest: overall selection vs lag baseline

| dataset | crop | season | feature_set | approach | candidate | method_role | target_source | n | mae | rmse | r2 | bias |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kaggle_only | Dry chillies | Kharif | previous_year_yield_baseline | season_specific_baseline | PreviousYearYield | baseline | Kaggle_crop_production | 42.000 | 0.812 | 0.964 | 0.277 | -0.546 |
| kaggle_only | Dry chillies | Rabi | previous_year_yield_baseline | season_specific_baseline | PreviousYearYield | baseline | Kaggle_crop_production | 52.000 | 0.801 | 1.012 | 0.573 | -0.123 |
| kaggle_only | Dry chillies | Kharif | prior_yield_lags_only | pooled_crop | Ridge_a10 | overall_selected | Kaggle_crop_production | 42.000 | 0.870 | 1.045 | 0.151 | -0.528 |
| kaggle_only | Dry chillies | Rabi | prior_yield_lags_only | pooled_crop | Ridge_a10 | overall_selected | Kaggle_crop_production | 52.000 | 0.711 | 0.949 | 0.624 | -0.136 |
| kaggle_only | Rice | Kharif | previous_year_yield_baseline | season_specific_baseline | PreviousYearYield | baseline | Kaggle_crop_production | 52.000 | 0.511 | 0.644 | 0.276 | -0.203 |
| kaggle_only | Rice | Rabi | previous_year_yield_baseline | season_specific_baseline | PreviousYearYield | baseline | Kaggle_crop_production | 52.000 | 0.272 | 0.344 | 0.845 | -0.058 |
| kaggle_only | Rice | Kharif | prior_yield_lags_only | separate_seasons | Ridge_a10 | overall_selected | Kaggle_crop_production | 52.000 | 0.425 | 0.500 | 0.564 | -0.193 |
| kaggle_only | Rice | Rabi | prior_yield_lags_only | separate_seasons | Ridge_a10 | overall_selected | Kaggle_crop_production | 52.000 | 0.261 | 0.322 | 0.864 | -0.069 |
| kaggle_plus_des | Dry chillies | Kharif | previous_year_yield_baseline | season_specific_baseline | PreviousYearYield | baseline | DES_APY|Kaggle_crop_production | 125.000 | 1.261 | 1.637 | -0.013 | 0.090 |
| kaggle_plus_des | Dry chillies | Rabi | previous_year_yield_baseline | season_specific_baseline | PreviousYearYield | baseline | DES_APY|Kaggle_crop_production | 143.000 | 0.892 | 1.298 | 0.430 | 0.058 |
| kaggle_plus_des | Dry chillies | Kharif | prior_yield_lags_only | pooled_crop | Ridge_a10 | overall_selected | DES_APY|Kaggle_crop_production | 125.000 | 1.090 | 1.399 | 0.261 | 0.113 |
| kaggle_plus_des | Dry chillies | Rabi | prior_yield_lags_only | pooled_crop | Ridge_a10 | overall_selected | DES_APY|Kaggle_crop_production | 143.000 | 0.809 | 1.169 | 0.538 | 0.039 |
| kaggle_plus_des | Rice | Kharif | previous_year_yield_baseline | season_specific_baseline | PreviousYearYield | baseline | DES_APY|Kaggle_crop_production | 143.000 | 0.434 | 0.568 | 0.327 | -0.043 |
| kaggle_plus_des | Rice | Rabi | previous_year_yield_baseline | season_specific_baseline | PreviousYearYield | baseline | DES_APY|Kaggle_crop_production | 143.000 | 0.283 | 0.386 | 0.812 | -0.027 |
| kaggle_plus_des | Rice | Kharif | prior_yield_lags_only | separate_seasons | Ridge_a10 | overall_selected | DES_APY|Kaggle_crop_production | 143.000 | 0.398 | 0.488 | 0.504 | -0.082 |
| kaggle_plus_des | Rice | Rabi | prior_yield_lags_only | separate_seasons | Ridge_a10 | overall_selected | DES_APY|Kaggle_crop_production | 143.000 | 0.259 | 0.344 | 0.851 | -0.043 |

`metrics_per_year.csv` contains the same metrics for every forecast year, season, and crop, including all feature-set winners and the lag baseline.

The `common_year_backtest_comparison.csv` file reports matched 2011-2014 forecasts across the two input datasets.

## Limitations

- There is no project crop-specific sowing calendar, operational issue date, or satellite stage-extraction script. The run uses the selected season-start cutoffs and excludes satellite until exact dates are documented.
- Weather and satellite prepared fields are checked against source summaries; matching values alone do not establish when imagery products were published. Satellite is therefore not used.
- Kaggle-to-DES source transition may change target measurement. A historical backtest does not prove future accuracy.

Outputs: `C:\AgriScope\machine_learning\results\preseason_feature_backtest_full_20261122_161748_3a24be`
