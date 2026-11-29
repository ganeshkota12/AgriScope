import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone


PROJECT_ROOT = Path(r"C:\AgriScope")
REGISTRY_PATH = PROJECT_ROOT / "machine_learning" / "model_registry.json"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "current" / "current_rice_chilli_data.csv"
RICE_4DIST_PATH = PROJECT_ROOT / "data" / "processed" / "mask_rice" / "mask_rice_data.csv"
RICE_DISTRICTS = ["East Godavari", "Guntur", "Krishna", "Kurnool"]


class PredictionValidationError(ValueError):
    pass


class PredictionService:
    def __init__(self):
        with REGISTRY_PATH.open("r", encoding="utf-8") as handle:
            self.registry = json.load(handle)
        self.data = pd.read_csv(DATA_PATH)
        rice_gee = pd.read_csv(RICE_4DIST_PATH)
        rice_weather = self.data[
            self.data["crop"].astype(str).str.lower().eq("rice")
            & self.data["district_key"].isin(RICE_DISTRICTS)
        ].copy()
        weather_cols = [
            c for c in rice_weather.columns
            if c.startswith("pre_weather_") and not c.startswith("prior_year_")
        ]
        join_cols = ["district_key", "season", "year_start"]
        self.rice_4dist_data = rice_gee.merge(
            rice_weather[join_cols + weather_cols],
            on=join_cols,
            how="inner",
            validate="one_to_one",
        )
        self.models = {}
        self._load_models()

    def _load_models(self):
        for key, config in self.registry["models"].items():
            artifact_path = Path(config["artifact"])
            if not artifact_path.is_file():
                raise RuntimeError(f"Missing model artifact: {artifact_path}")
            payload = joblib.load(artifact_path)
            self.models[key] = {"payload": payload, "config": config}

    def options(self, crop: str | None = None):
        crop_clean = str(crop).strip().lower() if crop else None
        frame = self.data

        # If crop is Rice, filter strictly to the 4 validated districts
        if crop_clean == "rice":
            districts = RICE_DISTRICTS
            seasons = ["Kharif", "Rabi"]
        elif crop_clean == "dry chillies":
            districts = sorted(frame[frame["crop"].str.lower() == "dry chillies"]["district_key"].dropna().unique().tolist())
            seasons = ["Kharif", "Rabi"]
        else:
            districts = sorted(frame["district_key"].dropna().unique().tolist())
            seasons = sorted(frame["season"].dropna().unique().tolist())

        # Construct specific combinations for frontends that expect combinations list
        combinations = []
        if crop_clean == "rice":
            for d in RICE_DISTRICTS:
                for s in ["Kharif", "Rabi"]:
                    for y in [2011, 2012, 2013, 2014]:
                        combinations.append({
                            "Crop": "Rice",
                            "District_Name": d,
                            "Season": s,
                            "Crop_Year": str(y)
                        })
        elif crop_clean == "dry chillies":
            for d in districts:
                for s in ["Kharif", "Rabi"]:
                    for y in [2011, 2012, 2013, 2014]:
                        combinations.append({
                            "Crop": "Dry chillies",
                            "District_Name": d,
                            "Season": s,
                            "Crop_Year": str(y)
                        })
        else:
            # All combinations
            for d in RICE_DISTRICTS:
                for s in ["Kharif", "Rabi"]:
                    for y in [2011, 2012, 2013, 2014]:
                        combinations.append({
                            "Crop": "Rice",
                            "District_Name": d,
                            "Season": s,
                            "Crop_Year": str(y)
                        })
            for d in sorted(frame[frame["crop"].str.lower() == "dry chillies"]["district_key"].dropna().unique().tolist()):
                for s in ["Kharif", "Rabi"]:
                    for y in [2011, 2012, 2013, 2014]:
                        combinations.append({
                            "Crop": "Dry chillies",
                            "District_Name": d,
                            "Season": s,
                            "Crop_Year": str(y)
                        })

        return {
            "crops": ["Dry chillies", "Rice"],
            "districts": districts,
            "seasons": seasons,
            "years": [2011, 2012, 2013, 2014],
            "combinations": combinations,
            "rice_districts": RICE_DISTRICTS,
            "source": self.registry["source"],
            "coverage": "Rice (4 mask-validated districts) & Dry chillies (statewide)",
        }

    def metrics(self):
        result = {"source": self.registry["source"], "backtest_period": self.registry["backtest_period"], "models": {}}
        for key, model in self.models.items():
            result["models"][key] = {
                "model_name": model["config"]["model_name"],
                "approach": model["config"]["approach"],
                "feature_order": model["config"]["feature_order"],
                "selected": model["config"]["metrics"],
                "prediction_scope_backtest": model["config"].get("prediction_scope_backtest"),
                "metrics_scope": (
                    "Statewide Rice test: 13 districts, 104 rows (2011-2014)"
                    if key == "rice"
                    else "Dry Chillies test records (2011-2014)"
                ),
                "previous_year_baseline": model["config"].get("baseline"),
            }
        result["kharif_rabi"] = self.registry["kharif_rabi"]
        return result

    def _exact_history_lags(self, district, crop, season, year, allow_missing=False):
        frame = self.data[
            (self.data["district_key"].str.lower() == district.lower())
            & (self.data["crop"].str.lower() == crop.lower())
            & (self.data["season"].str.lower() == season.lower())
        ]
        lag_values = []
        for offset in (1, 2, 3):
            rows = frame[frame["year_start"].eq(year - offset)]
            if len(rows) != 1:
                lag_values.append(float("nan"))
            else:
                lag_values.append(float(rows.iloc[0]["yield_t_ha"]))
        lag1, lag2, lag3 = lag_values
        roll3 = pd.Series(lag_values).dropna().mean() if any(pd.notna(v) for v in lag_values) else float("nan")
        if not allow_missing and (pd.isna(lag1) or pd.isna(lag2) or pd.isna(roll3)):
            missing = [
                name
                for name, value in (
                    ("yield_lag1", lag1),
                    ("yield_lag2", lag2),
                    ("yield_roll3", roll3),
                )
                if pd.isna(value)
            ]
            raise PredictionValidationError(
                "Missing required prior-yield history. "
                f"No exact prior-year records are available for: {', '.join(missing)}."
            )
        return {
            "yield_lag1": lag1,
            "yield_lag2": lag2,
            "yield_roll3": roll3,
        }

    def predict(self, district, crop, season, year, supplied_lags=None):
        crop_key = str(crop).strip().lower()
        if crop_key not in self.models:
            raise PredictionValidationError("Crop must be Rice or Dry chillies.")

        district = str(district).strip()
        season = str(season).strip().title()
        if not district:
            raise PredictionValidationError("District is required.")
        if season not in ("Kharif", "Rabi"):
            raise PredictionValidationError("Season must be Kharif or Rabi.")
        try:
            year = int(year)
        except (TypeError, ValueError):
            raise PredictionValidationError("Year must be an integer.")
        if year < 2011 or year > 2014:
            raise PredictionValidationError("Only 2011-2014 are available as out-of-sample test years.")

        # If crop is Rice, validate that the district is one of the 4 validated districts
        if crop_key == "rice":
            valid_rice_districts = {d.lower() for d in RICE_DISTRICTS}
            if district.lower() not in valid_rice_districts:
                raise PredictionValidationError(
                    f"Rice prediction is specifically validated for 4 districts with satellite rice masks: {', '.join(RICE_DISTRICTS)}. "
                    f"Received: {district}"
                )
            return self._predict_rice(district, season, year, supplied_lags)
        else:
            return self._predict_dry_chillies(district, season, year, supplied_lags)

    def _predict_rice(self, district, season, year, supplied_lags=None):
        """Use the saved statewide Ridge artifact; serve Rice only in four districts."""
        feature_order = self.registry["models"]["rice"]["feature_order"]
        test_exists = self.data[
            self.data["crop"].astype(str).str.casefold().eq("rice")
            & self.data["district_key"].astype(str).str.casefold().eq(district.casefold())
            & self.data["season"].astype(str).str.casefold().eq(season.casefold())
            & pd.to_numeric(self.data["year_start"], errors="coerce").eq(year)
        ]
        if test_exists.empty:
            raise PredictionValidationError("No observed Rice record exists for this selection.")

        lag_inputs = self._exact_history_lags(district, "rice", season, year)
        if supplied_lags:
            for name in feature_order:
                value = supplied_lags.get(name)
                if value is not None:
                    lag_inputs[name] = float(value)

        model = self.models["rice"]["payload"]["estimators"][season]["Ridge_a10"]
        input_frame = pd.DataFrame([lag_inputs], columns=feature_order)
        prediction = max(0.0, float(model.predict(input_frame)[0]))

        return {
            "district": district,
            "crop": "Rice",
            "season": season,
            "year": year,
            "training_through_year": None,
            "prediction_type": "saved_statewide_ridge_artifact",
            "predicted_yield_t_ha": round(prediction, 3),
            "predicted_yield_kg_ha": round(prediction * 1000.0, 1),
            "model_name": "Ridge alpha=10, separate Kharif/Rabi models (trained on statewide Rice records)",
            "feature_order": feature_order,
            "all_features": feature_order,
            "training_district_count": 13,
            "prediction_scope": "Rice options remain limited to East Godavari, Guntur, Krishna, and Kurnool.",
            "source": "Kaggle Rice yields across Andhra Pradesh districts; exact prior-yield lags.",
            "backtest_period": "2011-2014",
            "backtest_metrics": self.registry["models"]["rice"]["metrics"],
            "backtest_metrics_scope": "Statewide Rice test: 13 districts, 104 rows; this is not a four-district-only score.",
            "note": "Uses the saved Ridge alpha=10 artifact trained on statewide Rice data. The Rice prediction options remain limited to the four Rice-mask districts.",
        }

    def _predict_dry_chillies(self, district, season, year, supplied_lags=None):
        options = self.options(crop="dry chillies")
        if district.lower() not in {value.lower() for value in options["districts"]}:
            raise PredictionValidationError(f"Unknown district: {district}")

        if supplied_lags:
            lag_row = {}
            for feature in ("yield_lag1", "yield_lag2", "yield_roll3"):
                value = supplied_lags.get(feature)
                if value is None:
                    raise PredictionValidationError(f"Missing required prior-yield input: {feature}.")
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    raise PredictionValidationError(f"{feature} must be numeric.")
                if pd.isna(value) or value < 0:
                    raise PredictionValidationError(f"{feature} must be a non-negative number.")
                lag_row[feature] = value
        else:
            lag_row = self._exact_history_lags(district, "dry chillies", season, year, allow_missing=True)

        model = self.models["dry chillies"]["payload"]
        config = self.models["dry chillies"]["config"]
        feature_order = config["feature_order"]

        training = self.data[
            self.data["crop"].astype(str).str.strip().str.lower().eq("dry chillies")
            & self.data["year_start"].lt(year)
            & self.data["yield_t_ha"].notna()
        ].copy()

        training_records = []
        for _, training_row in training.iterrows():
            training_lags = self._exact_history_lags(
                str(training_row["district_key"]).strip(),
                "dry chillies",
                str(training_row["season"]).strip().title(),
                int(training_row["year_start"]),
                allow_missing=True,
            )
            training_lags["target"] = float(training_row["yield_t_ha"])
            training_lags["season"] = str(training_row["season"]).strip().title()
            training_records.append(training_lags)

        if not training_records:
            raise PredictionValidationError("No earlier training rows are available for this selection.")

        training_frame = pd.DataFrame(training_records)
        model_columns = feature_order + ["season"]
        X_train = training_frame[model_columns]
        y_train = training_frame["target"]

        estimator_template = model["estimators"]["Ridge_a10"]
        estimator = clone(estimator_template)
        X_predict = pd.DataFrame(
            [[lag_row[name] for name in feature_order]],
            columns=feature_order,
        )
        X_predict["season"] = season

        try:
            estimator.fit(X_train, y_train)
            prediction = float(estimator.predict(X_predict)[0])
        except Exception as exc:
            raise RuntimeError(f"Walk-forward model fit or prediction failed: {exc}") from exc

        if pd.isna(prediction):
            raise RuntimeError("The model returned an invalid prediction.")

        return {
            "district": district,
            "crop": "Dry chillies",
            "season": season,
            "year": year,
            "training_through_year": year - 1,
            "prediction_type": "walk_forward_preseason_test",
            "predicted_yield_t_ha": round(max(0.0, prediction), 3),
            "predicted_yield_kg_ha": round(max(0.0, prediction) * 1000.0, 1),
            "model_name": self.models["dry chillies"]["config"]["model_name"],
            "feature_order": feature_order,
            "source": "Kaggle-only crop production, 1997-2014",
            "backtest_period": "2011-2014",
            "note": "The Ridge model was refit using only Kaggle records earlier than the selected test year.",
            "lag_inputs": {name: (None if pd.isna(value) else value) for name, value in lag_row.items()},
        }
