from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DES_PATH = ROOT / "data" / "processed" / "des_apy_long.csv"
MASTER_PATH = ROOT / "data" / "processed" / "agriscope_master_2001_2021.csv"
SEASONAL_PATH = ROOT / "data" / "processed" / "agriscope_modeling_features_2001_2021.csv"

ANNUAL_PATH = ROOT / "data" / "processed" / "agriscope_annual_only_2001_2021.csv"
MIXED_PATH = ROOT / "data" / "processed" / "agriscope_seasonal_and_annual_2001_2021.csv"
AUDIT_PATH = ROOT / "data" / "processed" / "annual_variant_audit.txt"

keys = ["district_key", "crop", "year_start"]

des = pd.read_csv(DES_PATH)
master = pd.read_csv(MASTER_PATH)
seasonal = pd.read_csv(SEASONAL_PATH)

des["year_start"] = pd.to_numeric(des["year_start"], errors="coerce").astype("Int64")
is_historical = des["geography_version"].astype(str).str.lower().eq("historical_13")
is_valid = des["valid_yield_record"].astype(str).str.strip().str.lower().isin(
    {"true", "1", "yes"}
)
source = des.loc[
    is_historical & is_valid & des["season"].isin(["Kharif", "Rabi"])
].copy()

for col in ["area_ha", "production_tonnes"]:
    source[col] = pd.to_numeric(source[col], errors="coerce")

if source.duplicated(keys + ["season"]).any():
    raise ValueError("DES has duplicate district/crop/year/season records.")

wide = source.pivot(
    index=keys,
    columns="season",
    values=["area_ha", "production_tonnes"],
)

kh_area = wide[("area_ha", "Kharif")]
kh_prod = wide[("production_tonnes", "Kharif")]
rabi_area = wide[("area_ha", "Rabi")]
rabi_prod = wide[("production_tonnes", "Rabi")]

complete = (
    kh_area.gt(0) & kh_prod.ge(0) &
    rabi_area.gt(0) & rabi_prod.ge(0)
)

annual_targets = wide.loc[complete].index.to_frame(index=False)
annual_targets["area_ha"] = (
    kh_area.loc[complete] + rabi_area.loc[complete]
).to_numpy()
annual_targets["production_tonnes"] = (
    kh_prod.loc[complete] + rabi_prod.loc[complete]
).to_numpy()
annual_targets["yield_t_ha"] = (
    annual_targets["production_tonnes"] / annual_targets["area_ha"]
)

# Use paired seasonal feature rows, only where both season records exist.
master = master.loc[
    master["geography_version"].astype(str).str.lower().eq("historical_13")
    & master["year_start"].between(2001, 2021)
    & master["season"].isin(["Kharif", "Rabi"])
].copy()

if master.duplicated(keys + ["season"]).any():
    raise ValueError("Master data has duplicate district/crop/year/season records.")

kharif = master.loc[master["season"].eq("Kharif")]
rabi = master.loc[master["season"].eq("Rabi")]
pairs = kharif.merge(
    rabi,
    on=keys,
    how="inner",
    suffixes=("_kh", "_rabi"),
    validate="one_to_one",
)

annual_targets_model = annual_targets.loc[
    annual_targets["year_start"].between(2001, 2021)
].copy()

key_check = pairs[keys].merge(
    annual_targets_model[keys],
    on=keys,
    how="outer",
    indicator=True,
)
if not key_check["_merge"].eq("both").all():
    raise ValueError(
        "Annual target keys and paired feature keys differ:\n"
        + key_check.loc[key_check["_merge"] != "both"].to_string(index=False)
    )

annual_targets_model = annual_targets_model.rename(
    columns={
        "area_ha": "annual_area_ha",
        "production_tonnes": "annual_production_tonnes",
        "yield_t_ha": "annual_yield_t_ha",
    }
)
annual = pairs.merge(
    annual_targets_model,
    on=keys,
    how="inner",
    validate="one_to_one",
)

# Copy identifying fields from the Kharif row.
for col in ["state", "district_source", "geography_version", "year_label", "year_end"]:
    annual[col] = annual[f"{col}_kh"]

annual["season"] = "Annual_Kharif_Rabi"
annual["area_ha"] = annual["annual_area_ha"]
annual["production_tonnes"] = annual["annual_production_tonnes"]
annual["yield_t_ha"] = annual["annual_yield_t_ha"]
annual["yield_calculated_t_ha"] = annual["annual_yield_t_ha"]
annual["valid_yield_record"] = True

satellite_cols = [c for c in master.columns if c.startswith("sat_")]
weather_cols = [c for c in master.columns if c.startswith("weather_")]
soil_cols = [
    c for c in master.columns
    if c.startswith(("clay_", "phh2o_", "sand_", "silt_", "soc_"))
]

if (len(satellite_cols), len(weather_cols), len(soil_cols)) != (6, 12, 15):
    raise ValueError(
        "Unexpected feature counts: "
        f"satellite={len(satellite_cols)}, weather={len(weather_cols)}, "
        f"soil={len(soil_cols)}"
    )

# Satellite indices: average the two seasonal summaries for each stage.
for col in satellite_cols:
    annual[col] = (annual[f"{col}_kh"] + annual[f"{col}_rabi"]) / 2

# Weather: sum rainfall and solar totals; average temperatures weighted by valid days.
for stage in ["early", "vegetative"]:
    kh_days = annual[f"weather_valid_days_{stage}_kh"]
    rabi_days = annual[f"weather_valid_days_{stage}_rabi"]
    total_days = kh_days + rabi_days

    annual[f"weather_valid_days_{stage}"] = total_days
    annual[f"weather_rainfall_mm_sum_{stage}"] = (
        annual[f"weather_rainfall_mm_sum_{stage}_kh"]
        + annual[f"weather_rainfall_mm_sum_{stage}_rabi"]
    )
    annual[f"weather_solar_mj_m2_sum_{stage}"] = (
        annual[f"weather_solar_mj_m2_sum_{stage}_kh"]
        + annual[f"weather_solar_mj_m2_sum_{stage}_rabi"]
    )

    for metric in ["t2m_mean_c", "tmin_mean_c", "tmax_mean_c"]:
        col = f"weather_{metric}_{stage}"
        annual[col] = (
            annual[f"{col}_kh"] * kh_days
            + annual[f"{col}_rabi"] * rabi_days
        ) / total_days

# Soil is static; confirm both seasonal copies agree, then keep one.
for col in soil_cols:
    if not np.allclose(
        annual[f"{col}_kh"],
        annual[f"{col}_rabi"],
        equal_nan=True,
    ):
        raise ValueError(f"Seasonal soil values differ for {col}.")
    annual[col] = annual[f"{col}_kh"]

# Build the annual lag from the prior year's annual target, not seasonal yield.
lag = annual_targets[keys + ["yield_t_ha"]].copy()
lag["year_start"] = lag["year_start"].astype(int) + 1
lag = lag.rename(columns={"yield_t_ha": "yield_lag1_raw_t_ha"})
annual = annual.merge(lag, on=keys, how="left", validate="one_to_one")

annual["yield_lag1_was_imputed"] = annual["yield_lag1_raw_t_ha"].isna().astype(int)
training_rows = annual["year_start"].between(2001, 2016)
training_medians = annual.loc[training_rows].groupby("crop")[
    "yield_lag1_raw_t_ha"
].median()

annual["yield_lag1_t_ha"] = annual["yield_lag1_raw_t_ha"].fillna(
    annual["crop"].map(training_medians)
)
if annual["yield_lag1_t_ha"].isna().any():
    raise ValueError("Annual lag still has missing values after imputation.")

# Match the established seasonal file's columns and order.
missing_columns = [c for c in seasonal.columns if c not in annual.columns]
if missing_columns:
    raise ValueError(f"Annual dataset is missing columns: {missing_columns}")

annual = annual[seasonal.columns].copy()
seasonal_and_annual = pd.concat(
    [seasonal[seasonal.columns], annual],
    ignore_index=True,
)

annual.to_csv(ANNUAL_PATH, index=False)
seasonal_and_annual.to_csv(MIXED_PATH, index=False)

summary = annual.groupby("crop").agg(
    annual_records=("yield_t_ha", "size"),
    lag_values_imputed=("yield_lag1_was_imputed", "sum"),
).to_string()

with AUDIT_PATH.open("w", encoding="utf-8") as f:
    f.write("Annual Kharif + Rabi variant audit\n")
    f.write("Annual yield = (Kharif production + Rabi production) / "
            "(Kharif area + Rabi area).\n")
    f.write("Annual satellite early/vegetative features: average of Kharif and Rabi.\n")
    f.write("Annual rainfall and solar features: sums across Kharif and Rabi.\n")
    f.write("Annual temperature features: valid-day-weighted means across seasons.\n")
    f.write("Annual lag: previous year's derived annual yield.\n")
    f.write("Missing annual lags: imputed using crop-specific training-period medians.\n\n")
    f.write(summary)
    f.write(f"\n\nAnnual rows: {len(annual)}")
    f.write(f"\nMixed rows: {len(seasonal_and_annual)}")
    f.write(f"\nMissing annual predictors: "
            f"{int(annual[satellite_cols + weather_cols + soil_cols + ['yield_lag1_t_ha']].isna().sum().sum())}\n")

print(f"Saved annual-only data: {ANNUAL_PATH}")
print(f"Saved seasonal + annual data: {MIXED_PATH}")
print(f"Saved audit: {AUDIT_PATH}")
print("\nAnnual records by crop:")
print(summary)
print("\nAnnual rows:", len(annual))
print("Mixed seasonal + annual rows:", len(seasonal_and_annual))
print("Imputed annual lags:", int(annual["yield_lag1_was_imputed"].sum()))