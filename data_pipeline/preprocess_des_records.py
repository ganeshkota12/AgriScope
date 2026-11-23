from pathlib import Path
import re
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "data" / "processed" / "des_apy_working_final.xlsx"
OUTPUT = PROJECT / "data" / "processed" / "des_apy_long.csv"

columns = [
    "state",
    "district_source",
    "year_label",
    "dry_chillies_kharif_area_ha",
    "dry_chillies_kharif_production_tonnes",
    "dry_chillies_kharif_yield_reported_t_ha",
    "dry_chillies_rabi_area_ha",
    "dry_chillies_rabi_production_tonnes",
    "dry_chillies_rabi_yield_reported_t_ha",
    "rice_kharif_area_ha",
    "rice_kharif_production_tonnes",
    "rice_kharif_yield_reported_t_ha",
    "rice_rabi_area_ha",
    "rice_rabi_production_tonnes",
    "rice_rabi_yield_reported_t_ha",
]

if not SOURCE.exists():
    raise FileNotFoundError(f"DES workbook not found: {SOURCE}")

# The workbook has three header rows, so read the data beneath them.
data = pd.read_excel(
    SOURCE,
    sheet_name="des_apy_working",
    header=None,
    skiprows=3,
    usecols="A:O",
    engine="openpyxl",
)

data.columns = columns
data = data.dropna(how="all").copy()

# State and district names are vertically merged in the Excel report.
data["state"] = data["state"].ffill()
data["district_source"] = data["district_source"].ffill()

# Remove report numbering such as "1. Anantapur".
data["district_source"] = (
    data["district_source"]
    .astype("string")
    .str.replace(r"^\s*\d+\.\s*", "", regex=True)
    .str.strip()
)

# Extract the first and last year from labels such as "1997 - 1998".
year_parts = data["year_label"].astype("string").str.extract(
    r"^\s*(\d{4})\s*-\s*(\d{4})\s*$"
)
data["year_start"] = pd.to_numeric(year_parts[0], errors="coerce")
data["year_end"] = pd.to_numeric(year_parts[1], errors="coerce")

data = data.dropna(
    subset=["state", "district_source", "year_start", "year_end"]
).copy()

data["year_start"] = data["year_start"].astype(int)
data["year_end"] = data["year_end"].astype(int)

# Keep the two district layouts identifiable. Do not combine 2022–23
# district totals with historical districts here.
data["geography_version"] = data["year_start"].map(
    lambda year: "historical_13" if year <= 2021 else "new_26"
)

# Standardize names only for historical-district joins.
historical_aliases = {
    "anantapur": "Anantapuram",
    "nellore": "SPS Nellore",
    "spsr nellore": "SPS Nellore",
    "kadapa": "YSR Kadapa",
    "ysr kadapa": "YSR Kadapa",
    "east godavari": "East Godavari",
"west godavari": "West Godavari",
"visakhapatanam": "Visakhapatnam",
}

def make_district_key(row):
    name = str(row["district_source"]).strip()
    if row["geography_version"] == "historical_13":
        return historical_aliases.get(name.casefold(), name)
    return name

data["district_key"] = data.apply(make_district_key, axis=1)

# Convert the four crop-season groups from wide columns to individual rows.
groups = [
    (
        "Dry chillies",
        "Kharif",
        "dry_chillies_kharif_area_ha",
        "dry_chillies_kharif_production_tonnes",
        "dry_chillies_kharif_yield_reported_t_ha",
    ),
    (
        "Dry chillies",
        "Rabi",
        "dry_chillies_rabi_area_ha",
        "dry_chillies_rabi_production_tonnes",
        "dry_chillies_rabi_yield_reported_t_ha",
    ),
    (
        "Rice",
        "Kharif",
        "rice_kharif_area_ha",
        "rice_kharif_production_tonnes",
        "rice_kharif_yield_reported_t_ha",
    ),
    (
        "Rice",
        "Rabi",
        "rice_rabi_area_ha",
        "rice_rabi_production_tonnes",
        "rice_rabi_yield_reported_t_ha",
    ),
]

records = []

for crop, season, area_col, production_col, yield_col in groups:
    part = data[
        [
            "state",
            "district_source",
            "district_key",
            "year_label",
            "year_start",
            "year_end",
            "geography_version",
            area_col,
            production_col,
            yield_col,
        ]
    ].copy()

    part = part.rename(
        columns={
            area_col: "area_ha",
            production_col: "production_tonnes",
            yield_col: "yield_reported_t_ha",
        }
    )

    for numeric_col in ["area_ha", "production_tonnes", "yield_reported_t_ha"]:
        part[numeric_col] = pd.to_numeric(part[numeric_col], errors="coerce")

    part["yield_calculated_t_ha"] = (
        part["production_tonnes"] / part["area_ha"].where(part["area_ha"] > 0)
    )
    part["crop"] = crop
    part["season"] = season
    part["valid_yield_record"] = (
        (part["area_ha"] > 0)
        & (part["production_tonnes"] > 0)
        & (part["yield_reported_t_ha"] > 0)
    )

    records.append(part)

long_data = pd.concat(records, ignore_index=True)

# Put identifying columns first for easier inspection and joining.
long_data = long_data[
    [
        "state",
        "district_source",
        "district_key",
        "geography_version",
        "year_label",
        "year_start",
        "year_end",
        "crop",
        "season",
        "area_ha",
        "production_tonnes",
        "yield_reported_t_ha",
        "yield_calculated_t_ha",
        "valid_yield_record",
    ]
]

long_data.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

print(f"Saved: {OUTPUT}")
print(f"Long-format rows: {len(long_data)}")
print("\nValid positive yield records:")
print(
    long_data.groupby(["geography_version", "crop", "season"])[
        "valid_yield_record"
    ].sum().to_string()
)
print("\nDuplicate district/year/crop/season keys:")
print(
    long_data.duplicated(
        ["district_key", "year_start", "crop", "season"]
    ).sum()
)