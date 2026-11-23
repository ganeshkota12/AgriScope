from pathlib import Path
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = (
    PROJECT
    / "data"
    / "raw"
    / "weather"
    / "nasa_power_ap13_daily_1997_2023.csv"
)
OUTPUT = PROJECT / "data" / "processed" / "weather_stage_features.csv"

START_YEAR = 1997
END_YEAR = 2022

if not SOURCE.exists():
    raise FileNotFoundError(f"Weather file not found: {SOURCE}")

weather = pd.read_csv(SOURCE)

required_columns = [
    "district_name",
    "date",
    "PRECTOTCORR",
    "T2M",
    "T2M_MIN",
    "T2M_MAX",
    "ALLSKY_SFC_SW_DWN",
]
missing_columns = sorted(set(required_columns) - set(weather.columns))
if missing_columns:
    raise ValueError(f"Weather file is missing columns: {missing_columns}")

weather["date"] = pd.to_datetime(weather["date"], errors="coerce")

weather_variables = [
    "PRECTOTCORR",
    "T2M",
    "T2M_MIN",
    "T2M_MAX",
    "ALLSKY_SFC_SW_DWN",
]
for column in weather_variables:
    weather[column] = pd.to_numeric(weather[column], errors="coerce")

weather = weather.dropna(subset=["district_name", "date"]).copy()
districts = sorted(weather["district_name"].dropna().unique())

if len(districts) != 13:
    raise ValueError(
        f"Expected weather for 13 districts, found {len(districts)}: {districts}"
    )

# These windows match the early and vegetative stages in the GEE script.
# End dates are exclusive. Rabi is labeled by the year it starts.
season_stages = [
    ("Kharif", "early", 0, 6, 1, 0, 8, 1),
    ("Kharif", "vegetative", 0, 8, 1, 0, 10, 1),
    ("Rabi", "early", 0, 11, 1, 1, 1, 1),
    ("Rabi", "vegetative", 1, 1, 1, 1, 3, 1),
]

records = []

for year in range(START_YEAR, END_YEAR + 1):
    for season, stage, start_offset, start_month, start_day, end_offset, end_month, end_day in season_stages:
        start_date = pd.Timestamp(
            year + start_offset, start_month, start_day
        )
        end_date = pd.Timestamp(
            year + end_offset, end_month, end_day
        )

        period = weather.loc[
            (weather["date"] >= start_date)
            & (weather["date"] < end_date)
        ]

        summary = (
            period.groupby("district_name")
            .agg(
                rainfall_mm_sum=(
                    "PRECTOTCORR",
                    lambda values: values.sum(min_count=1),
                ),
                t2m_mean_c=("T2M", "mean"),
                tmin_mean_c=("T2M_MIN", "mean"),
                tmax_mean_c=("T2M_MAX", "mean"),
                solar_mj_m2_sum=(
                    "ALLSKY_SFC_SW_DWN",
                    lambda values: values.sum(min_count=1),
                ),
                valid_days=("date", "count"),
            )
            .reindex(districts)
            .rename_axis("district")
            .reset_index()
        )

        summary["year_start"] = year
        summary["season"] = season
        summary["stage"] = stage
        records.append(summary)

features = pd.concat(records, ignore_index=True)

features = features[
    [
        "district",
        "year_start",
        "season",
        "stage",
        "rainfall_mm_sum",
        "t2m_mean_c",
        "tmin_mean_c",
        "tmax_mean_c",
        "solar_mj_m2_sum",
        "valid_days",
    ]
]

features.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

print(f"Saved: {OUTPUT}")
print(f"Rows: {len(features)}")
print(f"Districts: {features['district'].nunique()}")
print(f"Expected rows: {13 * (END_YEAR - START_YEAR + 1) * 2 * 2}")
print("\nWeather days per stage:")
print(
    features.groupby(["season", "stage"])["valid_days"]
    .agg(["min", "max"])
    .to_string()
)
print(
    "\nDuplicate district/year/season/stage keys:",
    features.duplicated(
        ["district", "year_start", "season", "stage"]
    ).sum(),
)