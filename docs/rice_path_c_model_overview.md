# Rice Path C Preseason Model

## Current deployment note (2026-11-29)
The app loads the existing statewide Ridge alpha=10, separate-season model artifact from `machine_learning/model_registry.json`; prediction requests use that saved estimator and do not train a model. Rice options and requests remain limited to East Godavari, Guntur, Krishna, and Kurnool. The reported R² of 0.752 is the statewide 2011–2014 backtest (104 records across 13 districts), not a four-district-only score. Path C below is retained as a separate four-district model experiment, not the currently deployed Rice predictor.
## Purpose and scope
Rice yield prediction for East Godavari, Guntur, Krishna, and Kurnool, for Kharif and Rabi. The test period is 2011–2014.

## Data
- Landsat Collection 2 Level 2 indices were extracted from annual rice-mask pixels using the 18-band mask stacks.
- District and season yield history supplies the target and prior-yield features.
- Preseason rainfall comes from the project's weather features.
- The integrated dataset also contains soil, other weather variables, NDVI, LSWI, clear-pixel counts, and scene counts.

The selected model uses yield_lag1, yield_roll3, prior-year mask-derived gee_evi_lag1, and pre_weather_rainfall_mm_sum_early. The model works with separate Kharif and Rabi Huber regressors and district-anomaly features.

## Evaluation
Walk-forward evaluation predicts each year from 2011 through 2014 using earlier years only. There are 32 test predictions.

- Overall: R2 0.5189, MAE 0.3832 t/ha, RMSE 0.4667 t/ha
- Rabi: R2 0.6047, MAE 0.2595 t/ha, RMSE 0.3182 t/ha
- Kharif: R2 0.2824, MAE 0.5069 t/ha, RMSE 0.5783 t/ha

Adding all available GEE, weather, and soil features reduced test R2 to 0.1819 in the compared setup. Soil, NDVI, LSWI, and the other weather variables are retained in the dataset but are not inputs to this selected model.

## Application behavior
Rice selection is limited to the four mask districts. For 2011–2014, the API returns the saved Path C walk-forward test predictions. This is historical test-result replay, not a live forecast for a future year. The Dry chillies prediction path remains separate and unchanged.

## Reproducibility and checks
- Training script: machine_learning/train_rice_4district_path_c.py
- Input dataset: data/processed/mask_rice/mask_rice_data.csv
- Mask-derived indices: data/processed/preseason_variants/rice_landsat_indices_1997_2014_all.csv
- Test predictions and metrics: data/processed/preseason_variants/rice_gee_model_output/
- Backend tests: 5 passed
- Frontend production build: succeeded

The 2011–2014 period was used repeatedly for model comparisons, so these metrics are a development benchmark rather than a fresh untouched final test.
