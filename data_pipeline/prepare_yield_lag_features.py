from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "data" / "processed" / "agriscope_master_2001_2021.csv"
DES = ROOT / "data" / "processed" / "des_apy_long.csv"
OUTPUT = ROOT / "data" / "processed" / "agriscope_modeling_features_2001_2021.csv"
AUDIT = ROOT / "data" / "processed" / "lag_feature_audit.txt"

keys = ["district_key", "crop", "season", "year_start"]

master = pd.read_csv(MASTER)
des = pd.read_csv(DES)

valid = des["valid_yield_record"].astype(str).str.strip().str.lower().isin(
    {"true", "1", "yes"}
)
historical = des["geography_version"].astype(str).str.strip().str.lower().eq(
    "historical_13"
)

previous = des.loc[
    valid & historical,
    keys + ["yield_reported_t_ha"],
].copy()

previous["year_start"] = pd.to_numeric(previous["year_start"], errors="raise").astype(int) + 1
previous = previous.rename(
    columns={"yield_reported_t_ha": "yield_lag1_raw_t_ha"}
)

if previous.duplicated(keys).any():
    raise ValueError("DES previous-year yield keys are duplicated.")

data = master.merge(previous, on=keys, how="left", validate="one_to_one")

if len(data) != len(master):
    raise ValueError("Lag merge changed the master row count.")

data["yield_lag1_was_imputed"] = data["yield_lag1_raw_t_ha"].isna().astype(int)

train = data["year_start"].between(2001, 2016)
training_medians = data.loc[train].groupby(["crop", "season"])[
    "yield_lag1_raw_t_ha"
].median()

median_map = training_medians.to_dict()
row_groups = list(zip(data["crop"], data["season"]))
fill_values = pd.Series(row_groups, index=data.index).map(median_map)

data["yield_lag1_t_ha"] = data["yield_lag1_raw_t_ha"].fillna(fill_values)

if data["yield_lag1_t_ha"].isna().any():
    raise ValueError("Some lag values remain missing after training-only imputation.")

data.to_csv(OUTPUT, index=False)

summary = (
    data.groupby(["crop", "season"], dropna=False)
    .agg(
        records=("yield_t_ha", "size"),
        lag_available_before_imputation=("yield_lag1_raw_t_ha", "count"),
        lag_values_imputed=("yield_lag1_was_imputed", "sum"),
    )
    .to_string()
)

with AUDIT.open("w", encoding="utf-8") as f:
    f.write("Yield lag feature audit\n")
    f.write("Lag: same district, crop, and season in the previous year.\n")
    f.write("Imputation: crop-season median calculated from 2001-2016 rows only.\n")
    f.write("Target yields were not imputed.\n\n")
    f.write("Training-only lag medians:\n")
    f.write(training_medians.to_string())
    f.write("\n\nCoverage by crop and season:\n")
    f.write(summary)
    f.write(f"\n\nRows: {len(data)}\n")
    f.write(f"Remaining missing lag values: {data['yield_lag1_t_ha'].isna().sum()}\n")

print(f"Saved modeling features: {OUTPUT}")
print(f"Saved lag audit: {AUDIT}")
print(f"Rows: {len(data)}")
print(f"Imputed lag values: {data['yield_lag1_was_imputed'].sum()}")
print(f"Missing imputed lag values: {data['yield_lag1_t_ha'].isna().sum()}")
print("\nCoverage by crop and season:")
print(summary)