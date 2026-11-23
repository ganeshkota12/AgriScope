import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone


PROJECT_ROOT = Path(r"C:\AgriScope")
REGISTRY_PATH = PROJECT_ROOT / "machine_learning" / "model_registry.json"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "preseason_variants" / "kaggle_only_1997_2014_preseason_all_features.csv"


class PredictionValidationError(ValueError):
    pass


class PredictionService:
    def __init__(self):
        with REGISTRY_PATH.open("r", encoding="utf-8") as handle:
            self.registry = json.load(handle)
        self.data = pd.read_csv(DATA_PATH)
        self.models = {}
        self._load_models()

    def _load_models(self):
        for key, config in self.registry["models"].items():
            artifact_path = Path(config["artifact"])
            if not artifact_path.is_file():
                raise RuntimeError(f"Missing model artifact: {artifact_path}")
            payload = joblib.load(artifact_path)
            if payload["dataset"] != "kaggle_only":
                raise RuntimeError(f"Unsafe source in artifact: {artifact_path}")
            if payload["feature_columns"] != config["feature_order"]:
                raise RuntimeError(f"Feature order mismatch in artifact: {artifact_path}")
            if payload["feature_set"] != "prior_yield_lags_only":
                raise RuntimeError(f"Unsafe feature set in artifact: {artifact_path}")
            if "yield_t_ha" not in payload["target"]:
                raise RuntimeError(f"Unexpected target in artifact: {artifact_path}")
            self.models[key] = {"payload": payload, "config": config}

    def options(self):
        frame = self.data
        return {
            "crops": sorted(frame["crop"].dropna().unique().tolist()),
            "districts": sorted(frame["district_key"].dropna().unique().tolist()),
            "seasons": sorted(frame["season"].dropna().unique().tolist()),
            "years": [2011, 2012, 2013, 2014],
            "source": self.registry["source"],
            "coverage": "1997-2014 Kaggle-only",
        }

    def metrics(self):
        result = {"source": self.registry["source"], "backtest_period": self.registry["backtest_period"], "models": {}}
        for key, model in self.models.items():
            result["models"][key] = {
                "model_name": model["config"]["model_name"],
                "approach": model["config"]["approach"],
                "feature_order": model["config"]["feature_order"],
                "selected": model["config"]["metrics"],
                "previous_year_baseline": model["config"]["baseline"],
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

        options = self.options()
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
            lag_row = self._exact_history_lags(district, crop_key, season, year, allow_missing=True)

        model = self.models[crop_key]["payload"]
        config = self.models[crop_key]["config"]
        feature_order = config["feature_order"]
        pooled = model["approach"] == "pooled_crop"

        training = self.data[
            self.data["crop"].astype(str).str.strip().str.lower().eq(crop_key)
            & self.data["year_start"].lt(year)
            & self.data["yield_t_ha"].notna()
        ].copy()
        if not pooled:
            training = training[
                training["season"].astype(str).str.strip().str.lower().eq(season.lower())
            ]

        training_records = []
        for _, training_row in training.iterrows():
            training_lags = self._exact_history_lags(
                str(training_row["district_key"]).strip(),
                crop_key,
                str(training_row["season"]).strip().title(),
                int(training_row["year_start"]),
                allow_missing=True,
            )
            training_lags["target"] = float(training_row["yield_t_ha"])
            if pooled:
                training_lags["season"] = str(training_row["season"]).strip().title()
            training_records.append(training_lags)

        if not training_records:
            raise PredictionValidationError("No earlier training rows are available for this selection.")

        training_frame = pd.DataFrame(training_records)
        model_columns = feature_order + (["season"] if pooled else [])
        X_train = training_frame[model_columns]
        y_train = training_frame["target"]

        if pooled:
            estimator_template = model["estimators"]["Ridge_a10"]
        else:
            estimator_template = model["estimators"][season]["Ridge_a10"]

        estimator = clone(estimator_template)
        X_predict = pd.DataFrame(
            [[lag_row[name] for name in feature_order]],
            columns=feature_order,
        )
        if pooled:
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
            "crop": "Dry chillies" if crop_key == "dry chillies" else "Rice",
            "season": season,
            "year": year,
            "training_through_year": year - 1,
            "prediction_type": "walk_forward_preseason_test",
            "predicted_yield_t_ha": round(max(0.0, prediction), 3),
            "predicted_yield_kg_ha": round(max(0.0, prediction) * 1000.0, 1),
            "model_name": self.models[crop_key]["config"]["model_name"],
            "feature_order": feature_order,
            "source": "Kaggle-only crop production, 1997-2014",
            "backtest_period": "2011-2014",
            "note": "The Ridge model was refit using only Kaggle records earlier than the selected test year.",
            "lag_inputs": {name: (None if pd.isna(value) else value) for name, value in lag_row.items()},
        }
