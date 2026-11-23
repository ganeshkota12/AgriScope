from pathlib import Path
import re

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]

DES_FILE = PROJECT / "data" / "processed" / "des_apy_long.csv"
WEATHER_FILE = PROJECT / "data" / "processed" / "weather_stage_features.csv"
SOIL_FILE = PROJECT / "data" / "processed" / "soil_district_features.csv"
SATELLITE_FILE = (
    PROJECT
    / "data"
    / "raw"
    / "satellite"
    / "modis_2001_2022"
    / "agriscope_modis_seasonal_features_2001_2022.csv"
)
OUTPUT_FILE = PROJECT / "data" / "processed" / "agriscope_master_2001_2021.csv"

START_YEAR = 2001
END_YEAR = 2021
MODEL_STAGES = ["early", "vegetative"]
WEATHER_VALUES = [
    "rainfall_mm_sum",
    "t2m_mean_c",
    "tmin_mean_c",
    "tmax_mean_c",
    "solar_mj_m2_sum",
    "valid_days",
]


def require_file(path):
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found: {path}")


def flatten_pivot_columns(frame, prefix):
    key_columns = {"district", "district_key", "year_start", "season"}
    flattened = []

    for column in frame.columns:
        if isinstance(column, tuple):
            parts = [str(part) for part in column if part not in ("", None)]
        else:
            parts = [str(column)]

        if len(parts) == 1 or parts[0] in key_columns:
            flattened.append(parts[0])
        else:
            flattened.append(
                f"{prefix}_{parts[0].lower()}_{parts[1].lower()}"
            )

    frame.columns = flattened
    return frame


for path in [DES_FILE, WEATHER_FILE, SOIL_FILE, SATELLITE_FILE]:
    require_file(path)

# Keep valid DES yields for the historical 13-district geography
# and the years with satellite coverage.
des = pd.read_csv(DES_FILE)
valid_target = des["valid_yield_record"].astype(str).str.lower().isin(
    {"true", "1"}
)

targets = des.loc[
    valid_target
    & des["geography_version"].eq("historical_13")
    & des["year_start"].between(START_YEAR, END_YEAR)
].copy()

if targets.empty:
    raise ValueError("No historical DES yield targets found for 2001–2021.")

# Convert the wide GEE export into early/vegetative satellite features.
satellite = pd.read_csv(SATELLITE_FILE)
satellite_pattern = re.compile(
    r"^(NDVI|EVI|LSWI)_(\d{4})_(Kharif|Rabi)_(early|vegetative|ripening)$"
)

satellite_records = []

for column in satellite.columns:
    match = satellite_pattern.fullmatch(column)
    if not match:
        continue

    index_name, year, season, stage = match.groups()
    year = int(year)

    if year < START_YEAR or year > END_YEAR or stage not in MODEL_STAGES:
        continue

    for district, value in zip(satellite["district"], satellite[column]):
        satellite_records.append(
            {
                "district_key": district,
                "year_start": year,
                "season": season,
                "stage": stage,
                "index": index_name,
                "value": pd.to_numeric(value, errors="coerce"),
            }
        )

satellite_long = pd.DataFrame(satellite_records)
if satellite_long.empty:
    raise ValueError(
        "No early/vegetative satellite columns matched the expected names."
    )

satellite_by_stage = satellite_long.pivot(
    index=["district_key", "year_start", "season", "stage"],
    columns="index",
    values="value",
).reset_index()

satellite_features = satellite_by_stage.pivot(
    index=["district_key", "year_start", "season"],
    columns="stage",
    values=["NDVI", "EVI", "LSWI"],
).reset_index()

satellite_features = flatten_pivot_columns(
    satellite_features, prefix="sat"
)

# Reshape early/vegetative weather summaries to one row per
# district + year + season.
weather = pd.read_csv(WEATHER_FILE)
weather = weather.loc[weather["stage"].isin(MODEL_STAGES)].copy()

weather_features = weather.pivot(
    index=["district", "year_start", "season"],
    columns="stage",
    values=WEATHER_VALUES,
).reset_index()

weather_features = flatten_pivot_columns(
    weather_features, prefix="weather"
)
weather_features = weather_features.rename(
    columns={"district": "district_key"}
)

# Rename the static soil district field to use the same merge key.
soil = pd.read_csv(SOIL_FILE).rename(
    columns={"district": "district_key"}
)

merge_keys = ["district_key", "year_start", "season"]

for name, frame in [
    ("satellite", satellite_features),
    ("weather", weather_features),
]:
    if frame.duplicated(merge_keys).any():
        raise ValueError(f"{name} features have duplicate merge keys.")

if soil["district_key"].duplicated().any():
    raise ValueError("Soil features contain duplicate district names.")

# Attach each modality to the DES target records.
master = targets.merge(
    satellite_features,
    on=merge_keys,
    how="left",
    validate="many_to_one",
)

master = master.merge(
    weather_features,
    on=merge_keys,
    how="left",
    validate="many_to_one",
)

master = master.merge(
    soil,
    on="district_key",
    how="left",
    validate="many_to_one",
)

# Preserve the DES-reported yield as the prediction target.
master = master.rename(
    columns={"yield_reported_t_ha": "yield_t_ha"}
)

satellite_columns = [
    column for column in master.columns if column.startswith("sat_")
]
weather_columns = [
    column for column in master.columns if column.startswith("weather_")
]
soil_columns = [
    column
    for column in master.columns
    if column.startswith(("phh2o_", "soc_", "clay_", "sand_", "silt_"))
]
feature_columns = satellite_columns + weather_columns + soil_columns

missing = master[feature_columns].isna().sum()
missing = missing[missing > 0]

if not missing.empty:
    raise ValueError(
        "Missing feature values after merging:\n" + missing.to_string()
    )

if master.duplicated(
    ["district_key", "year_start", "crop", "season"]
).any():
    raise ValueError("Master dataset contains duplicate target keys.")

master.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

print(f"Saved: {OUTPUT_FILE}")
print(f"Master rows: {len(master)}")
print(f"Districts: {master['district_key'].nunique()}")
print(
    f"Year range: {master['year_start'].min()}–"
    f"{master['year_start'].max()}"
)
print(f"Satellite feature columns: {len(satellite_columns)}")
print(f"Weather feature columns: {len(weather_columns)}")
print(f"Soil feature columns: {len(soil_columns)}")
print("\nValid target records by crop and season:")
print(master.groupby(["crop", "season"]).size().to_string())
print("\nDuplicate target keys: 0")
print("Missing merged feature values: 0")