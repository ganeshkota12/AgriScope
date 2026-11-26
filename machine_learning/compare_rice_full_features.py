from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "preseason_variants"

# Path C's two source tables: rice-mask-derived features and preseason weather.
gee = pd.read_csv(DATA / "rice_4district_gee_weather_soil_preseason_1997_2014.csv")
all_features = pd.read_csv(DATA / "kaggle_only_1997_2014_preseason_all_features.csv")

districts = ["East Godavari", "Guntur", "Krishna", "Kurnool"]
keys = ["district_key", "season", "year_start"]

rice = all_features[
    all_features["crop"].eq("Rice")
    & all_features["district_key"].isin(districts)
].copy()

weather_cols = [
    c for c in rice.columns
    if c.startswith("pre_weather_")
]
weather_cols = [c for c in weather_cols if not c.startswith("prior_year_")]

df = gee.merge(
    rice[keys + weather_cols],
    on=keys,
    how="inner",
    validate="one_to_one",
)

path_c = [
    "yield_lag1",
    "yield_roll3",
    "gee_evi_lag1",
    "pre_weather_rainfall_mm_sum_early",
]
yield_features = ["yield_lag1", "yield_lag2", "yield_roll3"]
gee_features = [
    "gee_ndvi_lag1",
    "gee_evi_lag1",
    "gee_lswi_lag1",
    "gee_clear_pixels_lag1",
    "gee_scene_count_lag1",
]
gee_features = [c for c in gee_features if c in df.columns]
soil_features = [
    c for c in df.columns
    if c.startswith(("clay_", "phh2o_", "sand_", "silt_", "soc_"))
]

feature_sets = {
    "Path C reproduction": path_c,
    "Yield lags": yield_features,
    "Yield lags + all masked GEE": yield_features + gee_features,
    "Yield + GEE + preseason weather": yield_features + gee_features + weather_cols,
    "FULL: yield + GEE + weather + soil":
        yield_features + gee_features + weather_cols + soil_features,
}

# Preserve Path C's exact complete-row test cohort.
required = ["yield_t_ha"] + path_c
predictions = {name: [] for name in feature_sets}

for season in ("Kharif", "Rabi"):
    season_df = df[df["season"].eq(season)].copy()

    for test_year in range(2011, 2015):
        train = season_df[season_df["year_start"] < test_year].dropna(
            subset=required
        ).copy()
        test = season_df[season_df["year_start"] == test_year].dropna(
            subset=required
        ).copy()

        if train.empty or test.empty:
            continue

        district_mean = train.groupby("district_key")["yield_t_ha"].mean()
        train_base = train["district_key"].map(district_mean)
        test_base = test["district_key"].map(district_mean)
        y_train = train["yield_t_ha"] - train_base

        for name, features in feature_sets.items():
            x_train = pd.DataFrame(index=train.index)
            x_test = pd.DataFrame(index=test.index)

            for feature in features:
                if feature not in df.columns:
                    continue

                if feature in soil_features:
                    # Static soil values; imputation is fit from training rows below.
                    x_train[feature] = train[feature]
                    x_test[feature] = test[feature]
                else:
                    # Path C-style anomalies, using training years only.
                    if feature in yield_features:
                        means = district_mean
                    else:
                        means = train.groupby("district_key")[feature].mean()

                    x_train[feature] = (
                        train[feature] - train["district_key"].map(means)
                    )
                    x_test[feature] = (
                        test[feature] - test["district_key"].map(means)
                    )

            # Keep the Path C reproduction unchanged; scale expanded feature sets
            # because soil, weather, indices, and pixel counts use different units.
            if name == "Path C reproduction":
                medians = x_train.median()
                x_train = x_train.fillna(medians).fillna(0)
                x_test = x_test.fillna(medians).fillna(0)
                model = HuberRegressor(alpha=5.0, max_iter=1000)
            else:
                model = make_pipeline(
                    SimpleImputer(strategy="median"),
                    StandardScaler(),
                    HuberRegressor(alpha=5.0, max_iter=1000),
                )

            model.fit(x_train, y_train)
            predicted = test_base.to_numpy() + model.predict(x_test)

            for (_, row), value in zip(test.iterrows(), predicted):
                predictions[name].append(
                    (float(row["yield_t_ha"]), float(value))
                )

print("Walk-forward test comparison (2011–2014):")
for name, rows in predictions.items():
    if not rows:
        print(f"\n{name}: no predictions")
        continue

    actual, predicted = map(np.asarray, zip(*rows))
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    print(
        f"\n{name}\n"
        f"  rows={len(rows)}  MAE={mean_absolute_error(actual, predicted):.3f}"
        f"  RMSE={rmse:.3f}  R2={r2_score(actual, predicted):.4f}"
    )

print(f"\nMerged rows: {len(df)}")
print(f"Preseason weather columns used: {weather_cols}")
print(f"Rice-mask GEE columns used: {gee_features}")
print(f"Soil columns used: {soil_features}")