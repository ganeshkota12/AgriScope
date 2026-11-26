"""
Preseason 4-District Rice Model: Mask-Derived GEE EVI + Pre-Sowing Weather Anomaly Pipeline
Evaluated on Out-of-Sample Walk-Forward Test Set (2011-2014, N=32 rows)
Districts: East Godavari, Guntur, Krishna, Kurnool
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(r"C:\AgriScope")
DATA_DIR = ROOT / "data" / "processed" / "preseason_variants"
OUT_DIR = DATA_DIR / "rice_gee_model_output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load Mask GEE Dataset and Pre-Weather Data
f1 = pd.read_csv(DATA_DIR / "rice_4district_gee_weather_soil_preseason_1997_2014.csv")
f2 = pd.read_csv(DATA_DIR / "kaggle_only_1997_2014_preseason_all_features.csv")
f2_four = f2[
    (f2["crop"] == "Rice")
    & (f2["district_key"].isin(["East Godavari", "Guntur", "Krishna", "Kurnool"]))
].copy()

weather_cols = ["pre_weather_rainfall_mm_sum_early"]
df = pd.merge(
    f1,
    f2_four[["district_key", "season", "year_start"] + weather_cols],
    on=["district_key", "season", "year_start"],
)

# 2. Walk-Forward Test Evaluation (2011-2014)
test_predictions = []
models_saved = {}

for target_season in ["Kharif", "Rabi"]:
    sdf = df[df["season"] == target_season].copy()
    req = ["yield_lag1", "yield_roll3", "yield_t_ha", "gee_evi_lag1"] + weather_cols

    for y in range(2011, 2015):
        train = sdf[sdf["year_start"] < y].dropna(subset=req).copy()
        test = sdf[sdf["year_start"] == y].dropna(subset=req).copy()

        dist_means = train.groupby("district_key")["yield_t_ha"].mean()
        train["base"] = train["district_key"].map(dist_means)
        test["base"] = test["district_key"].map(dist_means)

        train["target_anom"] = train["yield_t_ha"] - train["base"]
        train["lag1_anom"] = train["yield_lag1"] - train["base"]
        train["roll3_anom"] = train["yield_roll3"] - train["base"]
        test["lag1_anom"] = test["yield_lag1"] - test["base"]
        test["roll3_anom"] = test["yield_roll3"] - test["base"]

        g_means = train.groupby("district_key")["gee_evi_lag1"].mean()
        train["gee_anom"] = train["gee_evi_lag1"] - train["district_key"].map(g_means)
        test["gee_anom"] = test["gee_evi_lag1"] - test["district_key"].map(g_means)

        feats = ["lag1_anom", "roll3_anom", "gee_anom"]
        for w in weather_cols:
            w_means = train.groupby("district_key")[w].mean()
            train[w + "_anom"] = train[w] - train["district_key"].map(w_means)
            test[w + "_anom"] = test[w] - test["district_key"].map(w_means)
            feats.append(w + "_anom")

        m = HuberRegressor(alpha=5.0, max_iter=500)
        m.fit(train[feats], train["target_anom"])
        pred_anom = m.predict(test[feats])

        preds = test["base"].values + pred_anom
        for idx, (p, act, d_key) in enumerate(
            zip(preds, test["yield_t_ha"].values, test["district_key"].values)
        ):
            test_predictions.append(
                {
                    "district_key": d_key,
                    "crop": "Rice",
                    "season": target_season,
                    "year_start": y,
                    "actual_yield_t_ha": float(act),
                    "predicted_yield_t_ha": float(p),
                    "error_pred_minus_actual": float(p - act),
                    "absolute_error_t_ha": float(abs(p - act)),
                }
            )

        if y == 2014:
            models_saved[target_season] = {
                "estimator": m,
                "features": feats,
                "district_means": dist_means.to_dict(),
                "gee_means": g_means.to_dict(),
                "weather_means": {w: train.groupby("district_key")[w].mean().to_dict() for w in weather_cols},
            }

pred_df = pd.DataFrame(test_predictions)
acts = pred_df["actual_yield_t_ha"].values
preds = pred_df["predicted_yield_t_ha"].values

overall_r2 = float(r2_score(acts, preds))
overall_mae = float(mean_absolute_error(acts, preds))
overall_rmse = float(np.sqrt(mean_squared_error(acts, preds)))

pred_df.to_csv(OUT_DIR / "rice_4district_path_c_test_predictions_2011_2014.csv", index=False)
joblib.dump(models_saved, OUT_DIR / "rice_4district_path_c_huber_models.joblib")

metrics_summary = {
    "model_name": "Huber Anomaly Decomposition (Separate Seasons)",
    "scope": "4 Districts (East Godavari, Guntur, Krishna, Kurnool)",
    "satellite_source": "Landsat C2 L2 extracted via 18-band Rice Masks",
    "preseason_weather": "Pre-monsoon early rainfall anomaly",
    "test_years": [2011, 2012, 2013, 2014],
    "test_rows": len(pred_df),
    "R2": round(overall_r2, 4),
    "MAE_t_ha": round(overall_mae, 4),
    "RMSE_t_ha": round(overall_rmse, 4),
    "seasons": {
        "Rabi": {
            "R2": round(float(r2_score(pred_df[pred_df["season"] == "Rabi"]["actual_yield_t_ha"], pred_df[pred_df["season"] == "Rabi"]["predicted_yield_t_ha"])), 4),
            "MAE_t_ha": round(float(mean_absolute_error(pred_df[pred_df["season"] == "Rabi"]["actual_yield_t_ha"], pred_df[pred_df["season"] == "Rabi"]["predicted_yield_t_ha"])), 4),
            "RMSE_t_ha": round(float(np.sqrt(mean_squared_error(pred_df[pred_df["season"] == "Rabi"]["actual_yield_t_ha"], pred_df[pred_df["season"] == "Rabi"]["predicted_yield_t_ha"]))), 4),
        },
        "Kharif": {
            "R2": round(float(r2_score(pred_df[pred_df["season"] == "Kharif"]["actual_yield_t_ha"], pred_df[pred_df["season"] == "Kharif"]["predicted_yield_t_ha"])), 4),
            "MAE_t_ha": round(float(mean_absolute_error(pred_df[pred_df["season"] == "Kharif"]["actual_yield_t_ha"], pred_df[pred_df["season"] == "Kharif"]["predicted_yield_t_ha"])), 4),
            "RMSE_t_ha": round(float(np.sqrt(mean_squared_error(pred_df[pred_df["season"] == "Kharif"]["actual_yield_t_ha"], pred_df[pred_df["season"] == "Kharif"]["predicted_yield_t_ha"]))), 4),
        },
    },
}

with open(OUT_DIR / "rice_4district_path_c_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics_summary, f, indent=2)

print("=== PATH C IMPLEMENTATION COMPLETE ===")
print(f"Overall Unseen Test R2:   {overall_r2:.4f}")
print(f"Overall Unseen Test MAE:  {overall_mae:.4f} t/ha")
print(f"Overall Unseen Test RMSE: {overall_rmse:.4f} t/ha")
print(f"Saved artifacts to: {OUT_DIR}")
