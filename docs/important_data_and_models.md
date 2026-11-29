# Important datasets and model files

## Datasets used by the app

- `data/processed/current/current_rice_chilli_data.csv` — current combined Rice and Dry chillies dataset (885 rows, 1997–2014, 13 districts). The API loads it for both crops. Rice prediction inputs are prior-yield lags; Dry chillies uses its saved Ridge model and prior-yield history.
- `data/processed/mask_rice/mask_rice_data.csv` — four-district Rice mask-derived GEE, weather, and soil dataset. This is the input data for the older Path C Huber experiment; it is not the active Rice prediction model's input.

## Models used by the app

- `machine_learning/artifacts/rice_ridge_a10_separate_seasons_kaggle_only.joblib` — active Rice model. It contains separate Kharif and Rabi Ridge alpha=10 estimators, trained statewide. Its reported statewide backtest R² is 0.752 (104 records, 2011–2014). The app offers Rice predictions for East Godavari, Guntur, Krishna, and Kurnool only.
- `machine_learning/artifacts/dry_chillies_ridge_a10_kaggle_only.joblib` — active Dry chillies Ridge alpha=10 model.
- `machine_learning/model_registry.json` — model paths, feature order, scope, and reported evaluation metrics used by the backend.

## Older Rice Huber experiment

- `machine_learning/train_rice_4district_path_c.py` — training/evaluation script for the older Path C experiment. Running it trains that experiment; it is not needed to run the app.
- `data/processed/preseason_variants/rice_gee_model_output/rice_4district_path_c_huber_models.joblib` — saved Huber experiment artifact.
- `data/processed/preseason_variants/rice_gee_model_output/rice_4district_path_c_metrics.json` — its evaluation metrics.
- `data/processed/preseason_variants/rice_gee_model_output/rice_4district_path_c_test_predictions_2011_2014.csv` — its historical test predictions.

## Code that connects the app to the data

- `backend/prediction_service.py` — loads both active datasets and model artifacts, validates crop/district choices, and generates predictions.
- `backend/main.py` — backend API and dashboard dataset loading.
- `machine_learning/compare_rice_full_features.py` — compares Rice feature inputs; it does not set the active deployed model.
