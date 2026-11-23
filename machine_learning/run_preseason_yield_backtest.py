"""Leakage-audited crop-yield feature-set and strategy backtests."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "kaggle_only": ROOT
    / "data"
    / "processed"
    / "preseason_variants"
    / "kaggle_only_1997_2014_preseason_all_features.csv",
    "kaggle_plus_des": ROOT
    / "data"
    / "processed"
    / "preseason_variants"
    / "kaggle_plus_des_1997_2021_preseason_all_features.csv",
}
WEATHER_SOURCE = ROOT / "data" / "processed" / "weather_stage_features.csv"
SATELLITE_SOURCE = (
    ROOT
    / "data"
    / "raw"
    / "satellite"
    / "modis_2001_2022"
    / "agriscope_modis_seasonal_features_2001_2022.csv"
)
SOIL_SOURCE = ROOT / "data" / "processed" / "soil_district_features.csv"
RESULTS_ROOT = ROOT / "machine_learning" / "results"

KEYS = ["district_key", "crop", "season", "year_start"]
TARGET = "yield_t_ha"
LAG_FEATURES = ["yield_lag1", "yield_lag2", "yield_roll3"]
SOIL_PREFIXES = ("clay_", "phh2o_", "sand_", "silt_", "soc_")
WEATHER_SOURCE_FIELDS = (
    "rainfall_mm_sum",
    "solar_mj_m2_sum",
    "t2m_mean_c",
    "tmin_mean_c",
    "tmax_mean_c",
    "valid_days",
)
WEATHER_MODEL_FIELDS = tuple(
    field for field in WEATHER_SOURCE_FIELDS if field != "valid_days"
)
WEATHER_STAGES = ("early", "vegetative")
WEATHER_FEATURES = [
    f"pre_weather_{field}_{stage}"
    for field in WEATHER_MODEL_FIELDS
    for stage in WEATHER_STAGES
]
WEATHER_AUDIT_FEATURES = [
    f"pre_weather_{field}_{stage}"
    for field in WEATHER_SOURCE_FIELDS
    for stage in WEATHER_STAGES
]
SATELLITE_PATTERN = re.compile(
    r"^(NDVI|EVI|LSWI)_(\d{4})_(Kharif|Rabi)_(early|vegetative|ripening)$"
)

VALIDATION_YEARS = tuple(range(2005, 2011))
TEST_START_YEAR = 2011
MIN_TRAIN_YEARS = 5
MODEL_CANDIDATES = (
    "Ridge_a1",
    "Ridge_a10",
    "Ridge_a50",
    "ElasticNet_a01",
    "ExtraTrees",
    "HistGradientBoosting",
    "CatBoost",
)
QUICK_MODEL_CANDIDATES = ("Ridge_a10", "ExtraTrees")
ENSEMBLE_WEIGHTS = (0.25, 0.5, 0.75)
APPROACHES = ("pooled_crop", "separate_seasons")
FEATURE_SETS = (
    "prior_yield_lags_only",
    "verified_weather_soil_only",
    "prior_yield_lags_plus_weather_soil",
)
FEATURE_SET_DESCRIPTIONS = {
    "prior_yield_lags_only": "Exact prior-year yields only",
    "verified_weather_soil_only": "Verified prior-season weather plus static soil",
    "prior_yield_lags_plus_weather_soil": (
        "Exact prior-year yields plus verified prior-season weather and static soil"
    ),
}


def atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def log(message: str, path: Path) -> None:
    print(message, flush=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(message + "\n")


def safe_name(value: str) -> str:
    return "".join(
        character.lower() if character.isalnum() else "_"
        for character in str(value)
    ).strip("_")


def metric_values(actual, predicted) -> dict:
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    if not len(actual_array):
        raise ValueError("Cannot score an empty forecast set.")
    return {
        "n": int(len(actual_array)),
        "mae": float(mean_absolute_error(actual_array, predicted_array)),
        "rmse": float(np.sqrt(mean_squared_error(actual_array, predicted_array))),
        "r2": (
            float(r2_score(actual_array, predicted_array))
            if len(actual_array) > 1
            else np.nan
        ),
        "bias": float(np.mean(predicted_array - actual_array)),
    }


def compare_values(provided: pd.Series, expected: pd.Series) -> dict:
    provided_values = pd.to_numeric(provided, errors="coerce")
    expected_values = pd.to_numeric(expected, errors="coerce")
    both_present = provided_values.notna() & expected_values.notna()
    equal = np.isclose(
        provided_values.loc[both_present].to_numpy(dtype=float),
        expected_values.loc[both_present].to_numpy(dtype=float),
        rtol=1e-5,
        atol=1e-6,
    )
    return {
        "provided_nonmissing": int(provided_values.notna().sum()),
        "source_nonmissing": int(expected_values.notna().sum()),
        "compared": int(both_present.sum()),
        "matches": int(equal.sum()),
        "mismatches": int((~equal).sum()),
        "provided_without_source": int(
            (provided_values.notna() & expected_values.isna()).sum()
        ),
        "missing_when_source_exists": int(
            (provided_values.isna() & expected_values.notna()).sum()
        ),
    }


def recompute_yield_lags(
    frame: pd.DataFrame, dataset_name: str
) -> tuple[pd.DataFrame, list[dict]]:
    data = frame.sort_values(KEYS).reset_index(drop=True).copy()
    base = data[KEYS + [TARGET]].copy()
    audit = []

    for lag, column in ((1, "yield_lag1"), (2, "yield_lag2"), (3, "_lag3")):
        prior = base.copy()
        prior["year_start"] += lag
        expected_name = f"_expected_lag{lag}"
        prior = prior.rename(columns={TARGET: expected_name})
        data = data.merge(
            prior,
            on=KEYS,
            how="left",
            validate="one_to_one",
            sort=False,
        )
        expected = data.pop(expected_name)
        if lag in (1, 2):
            provided = (
                data[column]
                if column in data
                else pd.Series(np.nan, index=data.index)
            )
            audit.append(
                {
                    "dataset": dataset_name,
                    "feature": column,
                    **compare_values(provided, expected),
                    "definition": (
                        f"Same district/crop/season target from year_start - {lag}"
                    ),
                    "decision": "discard supplied value; use recomputed exact lag",
                }
            )
            data[column] = expected
        else:
            data["_recomputed_lag3"] = expected

    expected_roll = data[
        ["yield_lag1", "yield_lag2", "_recomputed_lag3"]
    ].mean(axis=1)
    audit.append(
        {
            "dataset": dataset_name,
            "feature": "yield_roll3",
            **compare_values(
                data.get("yield_roll3", pd.Series(np.nan, index=data.index)),
                expected_roll,
            ),
            "definition": "Mean of available exact lags at t-1, t-2, and t-3",
            "decision": "discard supplied value; use recomputed exact rolling mean",
        }
    )
    data["yield_roll3"] = expected_roll
    data = data.drop(columns=["_recomputed_lag3"])
    return data, audit


def weather_window_description(season: str, stage: str) -> str:
    if season == "Kharif" and stage == "early":
        return "source year Jun 1 inclusive to Aug 1 exclusive"
    if season == "Kharif" and stage == "vegetative":
        return "source year Aug 1 inclusive to Oct 1 exclusive"
    if season == "Rabi" and stage == "early":
        return "source year Nov 1 inclusive to next Jan 1 exclusive"
    if season == "Rabi" and stage == "vegetative":
        return "next Jan 1 inclusive to next Mar 1 exclusive"
    raise ValueError(f"Unknown weather window: {season}/{stage}")


def load_weather_source() -> pd.DataFrame:
    if not WEATHER_SOURCE.is_file():
        raise FileNotFoundError(f"Weather source summary not found: {WEATHER_SOURCE}")
    weather = pd.read_csv(WEATHER_SOURCE)
    required = {
        "district",
        "year_start",
        "season",
        "stage",
        *WEATHER_SOURCE_FIELDS,
    }
    missing = sorted(required.difference(weather.columns))
    if missing:
        raise ValueError(f"Weather source is missing columns: {missing}")
    weather["year_start"] = pd.to_numeric(
        weather["year_start"], errors="raise"
    ).astype(int)
    weather["district_key"] = weather["district"].astype(str)
    if weather.duplicated(
        ["district_key", "year_start", "season", "stage"]
    ).any():
        raise ValueError("Weather source has duplicate district/year/season/stage rows.")
    return weather


def build_lagged_weather_source(weather: pd.DataFrame) -> pd.DataFrame:
    wide = weather.pivot(
        index=["district_key", "year_start", "season"],
        columns="stage",
        values=list(WEATHER_SOURCE_FIELDS),
    )
    wide.columns = [
        f"pre_weather_{field}_{stage}" for field, stage in wide.columns
    ]
    wide = wide.reset_index()
    wide["weather_source_year"] = wide["year_start"]
    wide["year_start"] += 1
    return wide


def load_satellite_source() -> pd.DataFrame:
    if not SATELLITE_SOURCE.is_file():
        raise FileNotFoundError(
            f"Satellite source export not found: {SATELLITE_SOURCE}"
        )
    satellite = pd.read_csv(SATELLITE_SOURCE)
    if "district" not in satellite.columns:
        raise ValueError("Satellite source export has no district column.")
    records = []
    for column in satellite.columns:
        match = SATELLITE_PATTERN.fullmatch(column)
        if not match:
            continue
        index_name, year, season, stage = match.groups()
        values = pd.to_numeric(satellite[column], errors="coerce")
        for district, value in zip(satellite["district"], values):
            records.append(
                {
                    "district_key": str(district),
                    "year_start": int(year),
                    "season": season,
                    "index": index_name.lower(),
                    "stage": stage,
                    "value": value,
                }
            )
    if not records:
        raise ValueError("No MODIS seasonal index fields matched the source schema.")
    long = pd.DataFrame.from_records(records)
    if long.duplicated(
        ["district_key", "year_start", "season", "index", "stage"]
    ).any():
        raise ValueError("Satellite source export has duplicate feature keys.")
    return long


def load_soil_source() -> tuple[pd.DataFrame, list[str]]:
    if not SOIL_SOURCE.is_file():
        raise FileNotFoundError(f"District soil source not found: {SOIL_SOURCE}")
    soil = pd.read_csv(SOIL_SOURCE)
    if "district" not in soil.columns:
        raise ValueError("District soil source has no district column.")
    soil["district_key"] = soil["district"].astype(str)
    columns = sorted(
        column for column in soil.columns if column.startswith(SOIL_PREFIXES)
    )
    if not columns or soil["district_key"].duplicated().any():
        raise ValueError("Soil source must have feature columns and unique districts.")
    if soil[columns].isna().any().any():
        raise ValueError("Soil source has missing static soil values.")
    return soil[["district_key"] + columns], columns


def dataset_audit(frame: pd.DataFrame, dataset_name: str, path: Path) -> dict:
    return {
        "dataset": dataset_name,
        "path": str(path),
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "first_year": int(frame["year_start"].min()),
        "last_year": int(frame["year_start"].max()),
        "unique_years": int(frame["year_start"].nunique()),
        "duplicate_keys": int(frame.duplicated(KEYS).sum()),
        "missing_targets": int(frame[TARGET].isna().sum()),
        "target_sources": "|".join(
            sorted(frame["target_source"].astype(str).unique())
        ),
    }


def coverage_audits(
    frame: pd.DataFrame, dataset_name: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    coverage = (
        frame.groupby(["target_source", "crop", "season"], dropna=False)
        .agg(
            rows=(TARGET, "size"),
            first_year=("year_start", "min"),
            last_year=("year_start", "max"),
            unique_years=("year_start", "nunique"),
            missing_targets=(TARGET, lambda values: int(values.isna().sum())),
        )
        .reset_index()
    )
    coverage.insert(0, "dataset", dataset_name)
    yearly = (
        frame.groupby(
            ["year_start", "target_source", "crop", "season"], dropna=False
        )
        .size()
        .rename("rows")
        .reset_index()
    )
    yearly.insert(0, "dataset", dataset_name)
    missingness = []
    availability = []
    for (source, crop, season), block in frame.groupby(
        ["target_source", "crop", "season"], dropna=False
    ):
        for column in frame.columns:
            missing = int(block[column].isna().sum())
            missingness.append(
                {
                    "dataset": dataset_name,
                    "target_source": source,
                    "crop": crop,
                    "season": season,
                    "feature": column,
                    "rows": int(len(block)),
                    "missing": missing,
                    "missing_fraction": missing / len(block),
                }
            )
    for (source, year, crop, season), block in frame.groupby(
        ["target_source", "year_start", "crop", "season"], dropna=False
    ):
        for column in frame.columns:
            missing = int(block[column].isna().sum())
            availability.append(
                {
                    "dataset": dataset_name,
                    "target_source": source,
                    "year_start": int(year),
                    "crop": crop,
                    "season": season,
                    "feature": column,
                    "rows": int(len(block)),
                    "available": int(len(block) - missing),
                    "missing": missing,
                    "availability_fraction": (len(block) - missing) / len(block),
                }
            )
    return (
        coverage,
        yearly,
        pd.DataFrame(missingness),
        pd.DataFrame(availability),
    )


def common_year_target_audit(
    kaggle: pd.DataFrame, combined: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    left = kaggle[KEYS + [TARGET]].rename(columns={TARGET: "yield_kaggle"})
    right = combined[KEYS + [TARGET, "target_source"]].rename(
        columns={TARGET: "yield_combined"}
    )
    rows = left.merge(
        right,
        on=KEYS,
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    shared = rows["_merge"].eq("both")
    matches = np.isclose(
        rows.loc[shared, "yield_kaggle"].to_numpy(dtype=float),
        rows.loc[shared, "yield_combined"].to_numpy(dtype=float),
        rtol=0,
        atol=1e-8,
    )
    rows["target_values_match"] = pd.Series(
        pd.NA, index=rows.index, dtype="boolean"
    )
    rows.loc[shared, "target_values_match"] = matches
    summary = pd.DataFrame(
        [
            {
                "common_rows": int(shared.sum()),
                "kaggle_only_rows": int(rows["_merge"].eq("left_only").sum()),
                "combined_only_rows": int(rows["_merge"].eq("right_only").sum()),
                "target_mismatches_on_common_keys": int((~matches).sum()),
                "common_first_year": int(rows.loc[shared, "year_start"].min()),
                "common_last_year": int(rows.loc[shared, "year_start"].max()),
            }
        ]
    )
    return rows, summary


def prepare_dataset(
    dataset_name: str,
    path: Path,
    soil_source: pd.DataFrame,
    soil_columns: list[str],
    weather_lagged: pd.DataFrame,
    satellite_source: pd.DataFrame,
) -> tuple[pd.DataFrame, dict, list[dict], list[dict]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input dataset not found: {path}")
    data = pd.read_csv(path)
    required = set(KEYS + [TARGET, "target_source"])
    missing_columns = sorted(required.difference(data.columns))
    if missing_columns:
        raise ValueError(f"{path.name} is missing required columns: {missing_columns}")
    data["year_start"] = pd.to_numeric(
        data["year_start"], errors="raise"
    ).astype(int)
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    if data[KEYS + ["target_source"]].isna().any().any():
        raise ValueError(f"{path.name} has missing forecast keys or target source.")
    if data.duplicated(KEYS).any():
        raise ValueError(f"{path.name} has duplicate district/crop/season/year keys.")
    if data[TARGET].isna().any():
        raise ValueError(f"{path.name} has missing targets; targets are never imputed.")

    data, lag_audit = recompute_yield_lags(data, dataset_name)
    timing_rows = []
    districts = set(data["district_key"].astype(str))
    source_districts = set(soil_source["district_key"])
    if districts != source_districts:
        raise ValueError(
            f"Soil district join mismatch in {dataset_name}: "
            f"missing={sorted(districts - source_districts)}, "
            f"unmatched={sorted(source_districts - districts)}"
        )
    soil_values = data[["district_key"] + soil_columns].merge(
        soil_source,
        on="district_key",
        how="left",
        suffixes=("_prepared", "_source"),
        validate="many_to_one",
    )
    if soil_values[[f"{column}_source" for column in soil_columns]].isna().any().any():
        raise ValueError(f"Missing static soil join in {dataset_name}.")
    for column in soil_columns:
        prepared = pd.to_numeric(soil_values[f"{column}_prepared"], errors="coerce")
        source = pd.to_numeric(soil_values[f"{column}_source"], errors="coerce")
        matched = prepared.notna() & source.notna()
        matches = np.isclose(
            prepared.loc[matched].to_numpy(dtype=float),
            source.loc[matched].to_numpy(dtype=float),
            rtol=1e-5,
            atol=1e-6,
        )
        if not matched.all() or not matches.all():
            raise ValueError(
                f"Prepared soil values do not exactly match district source: {column}"
            )
        data[column] = source.to_numpy(dtype=float)
        timing_rows.append(
            {
                "dataset": dataset_name,
                "feature": column,
                "decision": "included_verified_static_soil",
                "source_file": str(SOIL_SOURCE),
                "source_mapping": (
                    f"SoilGrids polygon mean for {column}; "
                    "data_pipeline/extract_soil_features.py"
                ),
                "source_year_lag": "",
                "source_date_window": "Static SoilGrids raster summary; no target-year measurement",
                "forecast_cutoff": "Available before either forecast season",
                "rows_compared": int(len(data)),
                "rows_matched": int(matches.sum()),
                "rows_mismatched": int((~matches).sum()),
                "reason": "13 unique source districts match all dataset districts and values.",
            }
        )

    if not set(WEATHER_AUDIT_FEATURES).issubset(data.columns):
        missing_weather = sorted(set(WEATHER_AUDIT_FEATURES).difference(data.columns))
        raise ValueError(f"Prepared dataset lacks weather fields: {missing_weather}")
    weather_join = data[
        ["district_key", "year_start", "season"] + WEATHER_AUDIT_FEATURES
    ].merge(
        weather_lagged,
        on=["district_key", "year_start", "season"],
        how="left",
        validate="many_to_one",
    )
    for column in WEATHER_AUDIT_FEATURES:
        expected = pd.to_numeric(weather_join[column + "_y"], errors="coerce")
        prepared = pd.to_numeric(weather_join[column + "_x"], errors="coerce")
        both = prepared.notna() & expected.notna()
        matches = np.isclose(
            prepared.loc[both].to_numpy(dtype=float),
            expected.loc[both].to_numpy(dtype=float),
            rtol=1e-5,
            atol=1e-6,
        )
        provided_without_source = int((prepared.notna() & expected.isna()).sum())
        if int((~matches).sum()) or provided_without_source:
            raise ValueError(
                f"Prepared prior-weather values are not source-verifiable for {column}: "
                f"{int((~matches).sum())} mismatches, "
                f"{provided_without_source} values without source."
            )
        source_year = weather_join.loc[both, "weather_source_year"]
        if not source_year.empty and not (
            source_year.to_numpy(dtype=int)
            == weather_join.loc[both, "year_start"].to_numpy(dtype=int) - 1
        ).all():
            raise ValueError(f"Weather source is not exactly one year prior: {column}")
        data[column] = expected.to_numpy(dtype=float)
        is_coverage = column.startswith("pre_weather_valid_days_")
        stage = column.rsplit("_", 1)[1]
        timing_rows.append(
            {
                "dataset": dataset_name,
                "feature": column,
                "decision": (
                    "excluded_coverage_metadata"
                    if is_coverage
                    else "included_verified_prior_season_weather"
                ),
                "source_file": str(WEATHER_SOURCE),
                "source_mapping": column.removeprefix("pre_weather_"),
                "source_year_lag": -1,
                "source_date_window": (
                    "Kharif: " + weather_window_description("Kharif", stage)
                    + "; Rabi: " + weather_window_description("Rabi", stage)
                ),
                "forecast_cutoff": (
                    "Kharif June 1; Rabi November 1. Prior-season windows end "
                    "before the cutoff, including Rabi windows ending March 1."
                ),
                "rows_compared": int(both.sum()),
                "rows_matched": int(matches.sum()),
                "rows_mismatched": int((~matches).sum()),
                "reason": (
                    "Exact match to weather-stage source at year_start - 1; "
                    "valid_days is coverage metadata, not a weather predictor."
                    if is_coverage
                    else "Recomputed from the prior-year source; no target-year weather used."
                ),
            }
        )

    satellite_columns = [column for column in data if column.startswith("pre_sat_")]
    for column in satellite_columns:
        match = re.fullmatch(r"pre_sat_(ndvi|evi|lswi)_(early|vegetative|ripening)", column)
        if not match:
            timing_rows.append(
                {
                    "dataset": dataset_name,
                    "feature": column,
                    "decision": "excluded_unverified_satellite_schema",
                    "source_file": str(SATELLITE_SOURCE),
                    "source_mapping": "",
                    "source_year_lag": "",
                    "source_date_window": "Unknown; stage aggregation code is absent.",
                    "forecast_cutoff": "Cannot verify against season cutoff.",
                    "rows_compared": 0,
                    "rows_matched": 0,
                    "rows_mismatched": 0,
                    "reason": "Satellite feature name does not match the audited source schema.",
                }
            )
            continue
        index_name, stage = match.groups()
        source = satellite_source.loc[
            satellite_source["index"].eq(index_name)
            & satellite_source["stage"].eq(stage),
            ["district_key", "year_start", "season", "value"],
        ].copy()
        source["year_start"] += 1
        source = source.rename(columns={"value": "_satellite_source"})
        joined = data[
            ["district_key", "year_start", "season", column]
        ].merge(
            source,
            on=["district_key", "year_start", "season"],
            how="left",
            validate="many_to_one",
        )
        provided = pd.to_numeric(joined[column], errors="coerce")
        expected = pd.to_numeric(joined["_satellite_source"], errors="coerce")
        both = provided.notna() & expected.notna()
        matches = np.isclose(
            provided.loc[both].to_numpy(dtype=float),
            expected.loc[both].to_numpy(dtype=float),
            rtol=1e-5,
            atol=1e-6,
        )
        timing_rows.append(
            {
                "dataset": dataset_name,
                "feature": column,
                "decision": "excluded_unverified_satellite_dates",
                "source_file": str(SATELLITE_SOURCE),
                "source_mapping": f"{index_name.upper()}_{'{year_start - 1}'}_<season>_{stage}",
                "source_year_lag": -1,
                "source_date_window": (
                    "Year/season/stage summaries are present, but the stage extraction "
                    "code and exact observation date ranges are absent."
                ),
                "forecast_cutoff": "Cannot certify every observation before Kharif/ Rabi cutoff.",
                "rows_compared": int(both.sum()),
                "rows_matched": int(matches.sum()),
                "rows_mismatched": int((~matches).sum()),
                "reason": (
                    "Values match the prior-year MODIS stage export, but stage date "
                    "bounds and source processing/availability dates are undocumented."
                ),
            }
        )

    audit_columns = set(data.columns)
    for column in sorted(audit_columns):
        if column in soil_columns or column in WEATHER_AUDIT_FEATURES or column in satellite_columns:
            continue
        if column in LAG_FEATURES:
            decision = "included_recomputed_prior_yield"
            reason = "Recomputed from exact earlier calendar years, grouped by district/crop/season."
        elif column == TARGET:
            decision = "target_only"
            reason = "Outcome; never used as a predictor."
        elif column in {"area_ha", "production_tonnes"}:
            decision = "excluded_target_year_outcome"
            reason = "Harvest outcome unavailable before the forecast."
        elif column in {"district_key", "crop", "season", "year_start"}:
            decision = "grouping_or_split_only"
            reason = (
                "Season is categorical input only for the pooled-crop model."
                if column == "season"
                else "Identifier/group/split field; not a numeric predictor."
            )
        elif column == "target_source":
            decision = "excluded_reporting_metadata"
            reason = "Retained only for reporting."
        else:
            decision = "excluded_unreviewed"
            reason = "Not explicitly verified as pre-season."
        timing_rows.append(
            {
                "dataset": dataset_name,
                "feature": column,
                "decision": decision,
                "source_file": "",
                "source_mapping": "",
                "source_year_lag": "",
                "source_date_window": "",
                "forecast_cutoff": "",
                "rows_compared": 0,
                "rows_matched": 0,
                "rows_mismatched": 0,
                "reason": reason,
            }
        )

    summary = dataset_audit(data, dataset_name, path)
    return data, summary, lag_audit, timing_rows


def model_feature_columns(
    feature_set: str, soil_columns: list[str]
) -> list[str]:
    if feature_set == "prior_yield_lags_only":
        return list(LAG_FEATURES)
    if feature_set == "verified_weather_soil_only":
        return list(WEATHER_FEATURES) + list(soil_columns)
    if feature_set == "prior_yield_lags_plus_weather_soil":
        return list(LAG_FEATURES) + list(WEATHER_FEATURES) + list(soil_columns)
    raise ValueError(f"Unknown feature set: {feature_set}")


def make_estimator(name: str):
    if name == "Ridge_a1":
        return Ridge(alpha=1.0)
    if name == "Ridge_a10":
        return Ridge(alpha=10.0)
    if name == "Ridge_a50":
        return Ridge(alpha=50.0)
    if name == "ElasticNet_a01":
        return ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000, random_state=42)
    if name == "ExtraTrees":
        return ExtraTreesRegressor(
            n_estimators=120,
            min_samples_leaf=4,
            max_features=0.8,
            random_state=42,
            n_jobs=1,
        )
    if name == "HistGradientBoosting":
        return HistGradientBoostingRegressor(
            max_iter=100,
            learning_rate=0.05,
            max_leaf_nodes=7,
            min_samples_leaf=10,
            l2_regularization=2.0,
            random_state=42,
        )
    if name == "CatBoost":
        return CatBoostRegressor(
            iterations=160,
            depth=3,
            learning_rate=0.03,
            l2_leaf_reg=6.0,
            loss_function="RMSE",
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
        )
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(
    model_name: str,
    numeric_features: list[str],
    categorical_features: list[str],
) -> Pipeline:
    transformers = []
    if numeric_features:
        numeric = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric, numeric_features))
    if categorical_features:
        categorical = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("categorical", categorical, categorical_features))
    if not transformers:
        raise ValueError("A model must have at least one predictor.")
    return Pipeline(
        [
            ("preprocess", ColumnTransformer(transformers, remainder="drop")),
            ("model", make_estimator(model_name)),
        ]
    )


def fit_predict(
    train: pd.DataFrame,
    future: pd.DataFrame,
    feature_set: str,
    approach: str,
    model_name: str,
    soil_columns: list[str],
) -> np.ndarray:
    numeric_features = model_feature_columns(feature_set, soil_columns)
    categorical_features = ["season"] if approach == "pooled_crop" else []
    columns = numeric_features + categorical_features
    estimator = build_pipeline(model_name, numeric_features, categorical_features)
    estimator.fit(train[columns], train[TARGET])
    return np.maximum(0.0, estimator.predict(future[columns]))


def previous_yield_baseline(
    train: pd.DataFrame, future: pd.DataFrame
) -> np.ndarray:
    predictions = np.full(len(future), np.nan, dtype=float)
    for season in future["season"].drop_duplicates():
        mask = future["season"].eq(season).to_numpy()
        season_train = train.loc[train["season"].eq(season)]
        if season_train.empty:
            raise ValueError(f"No earlier training rows for baseline season {season}.")
        fallback = float(season_train[TARGET].mean())
        predictions[mask] = pd.to_numeric(
            future.loc[mask, "yield_lag1"], errors="coerce"
        ).fillna(fallback)
    return np.maximum(0.0, predictions)


def predict_strategy(
    training: pd.DataFrame,
    future: pd.DataFrame,
    feature_set: str,
    approach: str,
    model_name: str,
    soil_columns: list[str],
) -> np.ndarray:
    if approach == "pooled_crop":
        return fit_predict(
            training, future, feature_set, approach, model_name, soil_columns
        )
    if approach != "separate_seasons":
        raise ValueError(f"Unknown approach: {approach}")
    output = np.full(len(future), np.nan, dtype=float)
    for season in future["season"].drop_duplicates():
        positions = np.flatnonzero(future["season"].eq(season).to_numpy())
        train_season = training.loc[training["season"].eq(season)]
        future_season = future.iloc[positions]
        output[positions] = fit_predict(
            train_season,
            future_season,
            feature_set,
            approach,
            model_name,
            soil_columns,
        )
    if np.isnan(output).any():
        raise ValueError("A seasonal forecast was not produced for every row.")
    return np.maximum(0.0, output)


def candidate_id(models: tuple[str, ...], weights: tuple[float, ...]) -> str:
    if len(models) == 1:
        return models[0]
    return "Blend_" + "_".join(
        f"{safe_name(model)}_w{weight:.2f}" for model, weight in zip(models, weights)
    )


def candidate_prediction(
    cache: dict,
    year: int,
    feature_set: str,
    approach: str,
    models: tuple[str, ...],
    weights: tuple[float, ...],
) -> np.ndarray:
    return sum(
        weight * cache[(feature_set, approach, model, year)]
        for model, weight in zip(models, weights)
    )


def make_records(
    dataset: str,
    split: str,
    crop: str,
    future: pd.DataFrame,
    predictions: np.ndarray,
    feature_set: str,
    approach: str,
    candidate: str,
    role: str,
    models: tuple[str, ...] = (),
    weights: tuple[float, ...] = (),
) -> list[dict]:
    records = []
    for row, prediction in zip(future.to_dict("records"), predictions):
        actual = float(row[TARGET])
        predicted = float(prediction)
        records.append(
            {
                "dataset": dataset,
                "split": split,
                "crop": crop,
                "season": row["season"],
                "forecast_year": int(row["year_start"]),
                "district_key": row["district_key"],
                "target_source": row["target_source"],
                "feature_set": feature_set,
                "approach": approach,
                "candidate": candidate,
                "model_members": "|".join(models),
                "model_weights": "|".join(f"{weight:.2f}" for weight in weights),
                "method_role": role,
                "actual_yield_t_ha": actual,
                "predicted_yield_t_ha": predicted,
                "error_pred_minus_actual_t_ha": predicted - actual,
                "absolute_error_t_ha": abs(predicted - actual),
            }
        )
    return records


def annual_mae(cache: dict, feature_set: str, approach: str, model: str, years: list[int]) -> float:
    values = []
    for year in years:
        actual = cache[("actual", year)]
        prediction = cache[(feature_set, approach, model, year)]
        values.append(float(np.mean(np.abs(actual - prediction))))
    return float(np.mean(values))


def summarize_candidate(
    dataset: str,
    crop: str,
    feature_set: str,
    approach: str,
    candidate: str,
    models: tuple[str, ...],
    weights: tuple[float, ...],
    predictions_by_year: dict[int, np.ndarray],
    valid_rows: dict[int, pd.DataFrame],
    years: list[int],
) -> dict:
    actual = np.concatenate(
        [valid_rows[year][TARGET].to_numpy(dtype=float) for year in years]
    )
    predicted = np.concatenate([predictions_by_year[year] for year in years])
    metrics = metric_values(actual, predicted)
    annual_scores = [
        float(
            np.mean(
                np.abs(
                    valid_rows[year][TARGET].to_numpy(dtype=float)
                    - predictions_by_year[year]
                )
            )
        )
        for year in years
    ]
    return {
        "dataset": dataset,
        "crop": crop,
        "feature_set": feature_set,
        "approach": approach,
        "candidate": candidate,
        "candidate_type": "single" if len(models) == 1 else "weighted_model_ensemble",
        "model_members": "|".join(models),
        "model_weights": "|".join(f"{weight:.2f}" for weight in weights),
        "validation_years": len(years),
        "mean_annual_mae": float(np.mean(annual_scores)),
        **metrics,
    }


def generate_validation_candidates(
    dataset: str,
    crop: str,
    cache: dict,
    baseline_by_year: dict[int, np.ndarray],
    valid_rows: dict[int, pd.DataFrame],
    years: list[int],
    model_names: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    summaries = []
    yearly_summaries = []
    specs = {}
    for feature_set in FEATURE_SETS:
        for approach in APPROACHES:
            model_scores = {
                model: annual_mae(cache, feature_set, approach, model, years)
                for model in model_names
            }
            ordered_models = sorted(model_names, key=lambda model: model_scores[model])
            candidate_configs = [
                (model, (model,), (1.0,)) for model in model_names
            ]
            top_two = tuple(ordered_models[:2])
            for weight in ENSEMBLE_WEIGHTS:
                weights = (weight, 1.0 - weight)
                candidate_configs.append(
                    (candidate_id(top_two, weights), top_two, weights)
                )
            for candidate, models, weights in candidate_configs:
                predictions_by_year = {
                    year: candidate_prediction(
                        cache, year, feature_set, approach, models, weights
                    )
                    for year in years
                }
                for year in years:
                    yearly_summaries.append(
                        {
                            "dataset": dataset,
                            "crop": crop,
                            "feature_set": feature_set,
                            "approach": approach,
                            "candidate": candidate,
                            "candidate_type": (
                                "single"
                                if len(models) == 1
                                else "weighted_model_ensemble"
                            ),
                            "forecast_year": year,
                            **metric_values(
                                valid_rows[year][TARGET],
                                predictions_by_year[year],
                            ),
                        }
                    )
                summaries.append(
                    summarize_candidate(
                        dataset,
                        crop,
                        feature_set,
                        approach,
                        candidate,
                        models,
                        weights,
                        predictions_by_year,
                        valid_rows,
                        years,
                    )
                )
                specs[(feature_set, approach, candidate)] = {
                    "models": models,
                    "weights": weights,
                    "candidate": candidate,
                }

    baseline_actual = np.concatenate(
        [valid_rows[year][TARGET].to_numpy(dtype=float) for year in years]
    )
    baseline_prediction = np.concatenate(
        [baseline_by_year[year] for year in years]
    )
    baseline_scores = [
        float(
            np.mean(
                np.abs(
                    valid_rows[year][TARGET].to_numpy(dtype=float)
                    - baseline_by_year[year]
                )
            )
        )
        for year in years
    ]
    summaries.append(
        {
            "dataset": dataset,
            "crop": crop,
            "feature_set": "previous_year_yield_baseline",
            "approach": "season_specific_baseline",
            "candidate": "PreviousYearYield",
            "candidate_type": "baseline",
            "model_members": "",
            "model_weights": "",
            "validation_years": len(years),
            "mean_annual_mae": float(np.mean(baseline_scores)),
            **metric_values(baseline_actual, baseline_prediction),
        }
    )
    for year in years:
        yearly_summaries.append(
            {
                "dataset": dataset,
                "crop": crop,
                "feature_set": "previous_year_yield_baseline",
                "approach": "season_specific_baseline",
                "candidate": "PreviousYearYield",
                "candidate_type": "baseline",
                "forecast_year": year,
                **metric_values(valid_rows[year][TARGET], baseline_by_year[year]),
            }
        )
    return pd.DataFrame(summaries), pd.DataFrame(yearly_summaries), specs


def select_validation_configs(scores: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    model_scores = scores.loc[
        scores["feature_set"].isin(FEATURE_SETS)
    ].copy()
    best_by_feature_set = {}
    selected_rows = []
    for feature_set in FEATURE_SETS:
        group = model_scores.loc[model_scores["feature_set"].eq(feature_set)]
        if group.empty:
            raise ValueError(f"No validation candidates for {feature_set}.")
        winner = group.sort_values(
            ["mean_annual_mae", "mae", "candidate"]
        ).iloc[0]
        config_key = (
            feature_set,
            str(winner["approach"]),
            str(winner["candidate"]),
        )
        best_by_feature_set[feature_set] = config_key
        selected_rows.append(
            {
                "feature_set": feature_set,
                "approach": winner["approach"],
                "candidate": winner["candidate"],
                "model_members": winner["model_members"],
                "model_weights": winner["model_weights"],
                "validation_mean_annual_mae": winner["mean_annual_mae"],
                "validation_mae": winner["mae"],
                "validation_rmse": winner["rmse"],
                "validation_r2": winner["r2"],
                "validation_bias": winner["bias"],
                "validation_n": winner["n"],
            }
        )
    overall_row = min(
        (
            model_scores.loc[
                model_scores["feature_set"].eq(feature_set)
                & model_scores["approach"].eq(best_by_feature_set[feature_set][1])
                & model_scores["candidate"].eq(best_by_feature_set[feature_set][2])
            ].iloc[0]
            for feature_set in FEATURE_SETS
        ),
        key=lambda row: float(row["mean_annual_mae"]),
    )
    overall_key = (
        str(overall_row["feature_set"]),
        str(overall_row["approach"]),
        str(overall_row["candidate"]),
    )
    baseline = scores.loc[
        scores["feature_set"].eq("previous_year_yield_baseline")
    ].iloc[0]
    lag_best_row = next(
        row for row in selected_rows if row["feature_set"] == "prior_yield_lags_only"
    )
    for row in selected_rows:
        row["validation_mae_gain_vs_previous_year_baseline"] = (
            float(baseline["mean_annual_mae"]) - row["validation_mean_annual_mae"]
        )
        row["validation_mae_gain_vs_lags_only_best"] = (
            float(lag_best_row["validation_mean_annual_mae"])
            - row["validation_mean_annual_mae"]
        )
        row["overall_selected"] = (
            row["feature_set"] == overall_key[0]
            and row["approach"] == overall_key[1]
            and row["candidate"] == overall_key[2]
        )
    return pd.DataFrame(selected_rows), best_by_feature_set, {
        "overall": overall_key,
        "baseline_mean_annual_mae": float(baseline["mean_annual_mae"]),
    }


def config_prediction(
    training: pd.DataFrame,
    future: pd.DataFrame,
    feature_set: str,
    approach: str,
    config: dict,
    soil_columns: list[str],
) -> np.ndarray:
    predictions = [
        predict_strategy(
            training,
            future,
            feature_set,
            approach,
            model,
            soil_columns,
        )
        for model in config["models"]
    ]
    return np.sum(
        [weight * prediction for weight, prediction in zip(config["weights"], predictions)],
        axis=0,
    )


def write_metrics(predictions: pd.DataFrame, run_dir: Path) -> None:
    if predictions.empty:
        return
    group_base = [
        "dataset",
        "split",
        "crop",
        "feature_set",
        "approach",
        "candidate",
        "method_role",
    ]
    per_year = summarize_predictions(
        predictions, group_base + ["season", "forecast_year"]
    )
    per_year_crop = summarize_predictions(
        predictions, group_base + ["forecast_year"]
    )
    per_year_crop.insert(3, "season", "ALL_SEASONS")
    per_year = pd.concat([per_year, per_year_crop], ignore_index=True, sort=False)
    pooled_season = summarize_predictions(predictions, group_base + ["season"])
    pooled_season.insert(3, "scope", "crop_season")
    pooled_crop = summarize_predictions(predictions, group_base)
    pooled_crop.insert(3, "season", "ALL_SEASONS")
    pooled_crop.insert(4, "scope", "crop_pooled")
    pooled = pd.concat([pooled_season, pooled_crop], ignore_index=True, sort=False)
    atomic_write_csv(per_year, run_dir / "metrics_per_year.csv")
    atomic_write_csv(pooled, run_dir / "metrics_pooled.csv")


def summarize_predictions(frame: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    rows = []
    for keys, block in frame.groupby(group_columns, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_columns, keys))
        row.update(
            metric_values(
                block["actual_yield_t_ha"],
                block["predicted_yield_t_ha"],
            )
        )
        row["target_source"] = "|".join(
            sorted(block["target_source"].dropna().astype(str).unique())
        )
        rows.append(row)
    return pd.DataFrame(rows)


def format_table(frame: pd.DataFrame, columns: list[str]) -> str:
    columns = [column for column in columns if column in frame.columns]
    if frame.empty or not columns:
        return "_No rows._"
    view = frame[columns].copy()
    for column in view:
        if pd.api.types.is_numeric_dtype(view[column]):
            view[column] = view[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.3f}"
            )
        else:
            view[column] = view[column].astype(str)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend(
        "| " + " | ".join(map(str, row)) + " |"
        for row in view.itertuples(index=False, name=None)
    )
    return "\n".join(lines)


def report_text(
    run_dir: Path,
    dataset_audits: pd.DataFrame,
    timing_audit: pd.DataFrame,
    lag_audit: pd.DataFrame,
    selections: pd.DataFrame,
    quick: bool,
) -> str:
    metrics_path = run_dir / "metrics_pooled.csv"
    pooled = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
    val = pooled.loc[
        pooled["split"].eq("validation") & pooled["scope"].eq("crop_pooled")
    ] if not pooled.empty else pd.DataFrame()
    test = pooled.loc[
        pooled["split"].eq("test_backtest") & pooled["scope"].eq("crop_pooled")
    ] if not pooled.empty else pd.DataFrame()
    test_by_season = (
        pooled.loc[
            pooled["split"].eq("test_backtest")
            & pooled["scope"].eq("crop_season")
            & pooled["method_role"].isin(["baseline", "overall_selected"])
        ]
        if not pooled.empty
        else pd.DataFrame()
    )
    comparison_path = run_dir / "feature_set_comparison.csv"
    comparison = (
        pd.read_csv(comparison_path) if comparison_path.is_file() else pd.DataFrame()
    )
    timing_counts = (
        timing_audit.groupby(["dataset", "decision"], dropna=False)
        .size()
        .rename("features")
        .reset_index()
    )
    lines = [
        "# Strict pre-season crop-yield feature-set backtest",
        "",
        f"Run type: **{'QUICK VALIDATION ONLY' if quick else 'FULL BACKTEST'}**",
        "",
        "## Input audit",
        "",
        format_table(
            dataset_audits,
            [
                "dataset",
                "rows",
                "columns",
                "first_year",
                "last_year",
                "unique_years",
                "duplicate_keys",
                "missing_targets",
                "target_sources",
            ],
        ),
        "",
        "The Kaggle-only input ends in 2014. Kaggle+DES has the same targets "
        "through 2014 and DES_APY targets thereafter. Inputs are read-only.",
        "",
        "## Feature timing audit",
        "",
        "- Forecast cutoffs used: before Kharif June 1 and before Rabi November 1. "
        "The project has no crop-specific sowing calendar; these are the season-start "
        "cutoffs selected for this run.",
        "- `pre_weather_*` values were compared field-by-field with "
        "`weather_stage_features.csv` at exactly `year_start - 1`; every available "
        "prepared value matched. Weather was then reattached from that source, not "
        "taken from the target year.",
        "- Kharif source windows are June 1-August 1 and August 1-October 1 "
        "(end dates exclusive). Rabi windows are November 1-January 1 and "
        "January 1-March 1 (end dates exclusive), with Rabi labeled by its start year. "
        "The prior Rabi windows therefore end by March 1 of the forecast year, before "
        "the selected November 1 cutoff.",
        "- The prepared satellite fields also matched the prior-year seasonal source "
        "values, but the stage aggregation code and exact observation date ranges are "
        "absent. All satellite features are excluded rather than inferred safe from "
        "their names or year shift.",
        "- Static SoilGrids fields are included only after confirming all 13 unique "
        "districts match the soil source and every prepared value matches its district "
        "source value. `valid_days` is audited but excluded as coverage metadata.",
        "- Target-year area, production, yield, and transformations of them are never "
        "predictors. Yield lags are recomputed from exact earlier years, grouped by "
        "district/crop/season. Imputation and scaling are fitted inside each training fold.",
        "",
        "See `feature_timing_audit.csv` and `lag_audit.csv` for per-column evidence.",
        "",
        "### Timing-audit dispositions",
        "",
        format_table(timing_counts, ["dataset", "decision", "features"]),
        "",
        "### Lag audit",
        "",
        format_table(
            lag_audit,
            [
                "dataset",
                "feature",
                "provided_nonmissing",
                "source_nonmissing",
                "compared",
                "matches",
                "mismatches",
                "provided_without_source",
                "definition",
            ],
        ),
        "",
        "## Evaluation design",
        "",
        "- Expanding rolling-origin folds keep all districts and seasons from a "
        "forecast year out of that fold's training data.",
        "- Validation years: 2005-2010. Final backtest years: 2011 onward "
        "(Kaggle-only through 2014; Kaggle+DES through 2021). No final-backtest score "
        "is used to select features, model, architecture, or ensemble weight.",
        "- For each crop, validation compares one pooled model with `season` as a "
        "categorical input against separate Kharif/Rabi models.",
        "- Feature sets: exact prior-yield lags only; verified prior-season weather "
        "and static soil only; and lags plus those verified features. Satellite is "
        "omitted because its dates cannot be verified.",
        "- Ridge, Elastic Net, Extra Trees, HistGradientBoosting, and CatBoost are "
        "tested. The top two validation models within each feature-set/approach pair "
        "are blended with weights 0.25/0.75, 0.50/0.50, and 0.75/0.25. Weights and "
        "winners are selected using validation predictions only.",
        "- The `PreviousYearYield` baseline uses exact lag1 and falls back to the "
        "training-only crop/season mean if lag1 is unavailable.",
        "",
        "## Validation-selected configurations",
        "",
        format_table(
            selections,
            [
                "dataset",
                "crop",
                "feature_set",
                "approach",
                "candidate",
                "model_members",
                "model_weights",
                "validation_mean_annual_mae",
                "validation_mae_gain_vs_previous_year_baseline",
                "overall_selected",
            ],
        ),
        "",
        "## Validation pooled-crop comparison",
        "",
        format_table(
            val,
            [
                "dataset",
                "crop",
                "feature_set",
                "approach",
                "candidate",
                "method_role",
                "n",
                "mae",
                "rmse",
                "r2",
                "bias",
            ],
        ),
        "",
        "## Final backtest pooled-crop comparison",
        "",
    ]
    if quick:
        lines.append("_Quick run does not score final backtest years._")
    else:
        lines.append(
            format_table(
                test,
                [
                    "dataset",
                    "crop",
                    "feature_set",
                    "approach",
                    "candidate",
                    "method_role",
                    "target_source",
                    "n",
                    "mae",
                    "rmse",
                    "r2",
                    "bias",
                ],
            )
        )
        lines.extend(
        [
            "",
            "### Feature-set gains (positive MAE gain means lower error)",
            "",
            format_table(
                comparison,
                [
                    "dataset",
                    "crop",
                    "feature_set",
                    "approach",
                    "validation_mae_gain_vs_previous_year_baseline",
                    "validation_mae_gain_vs_lags_only_best",
                    "test_mae_gain_vs_previous_year_baseline",
                    "test_mae_gain_vs_lags_only_best",
                ],
            ),
        ]
        )
    lines.extend(
        [
            "",
            "## Kharif/Rabi final backtest: overall selection vs lag baseline",
            "",
            format_table(
                test_by_season,
                [
                    "dataset",
                    "crop",
                    "season",
                    "feature_set",
                    "approach",
                    "candidate",
                    "method_role",
                    "target_source",
                    "n",
                    "mae",
                    "rmse",
                    "r2",
                    "bias",
                ],
            ),
            "",
            "`metrics_per_year.csv` contains the same metrics for every forecast "
            "year, season, and crop, including all feature-set winners and the lag "
            "baseline.",
            "",
            "The `common_year_backtest_comparison.csv` file reports matched "
            "2011-2014 forecasts across the two input datasets.",
            "",
            "## Limitations",
            "",
            "- There is no project crop-specific sowing calendar, operational issue "
            "date, or satellite stage-extraction script. The run uses the selected "
            "season-start cutoffs and excludes satellite until exact dates are "
            "documented.",
            "- Weather and satellite prepared fields are checked against source "
            "summaries; matching values alone do not establish when imagery products "
            "were published. Satellite is therefore not used.",
            "- Kaggle-to-DES source transition may change target measurement. A "
            "historical backtest does not prove future accuracy.",
            "",
            f"Outputs: `{run_dir}`",
        ]
    )
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode = "quick" if args.quick else "full"
    run_dir = RESULTS_ROOT / f"preseason_feature_backtest_{mode}_{stamp}_{uuid4().hex[:6]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    log_path = run_dir / "progress.log"
    log(f"Run directory: {run_dir}", log_path)

    weather = load_weather_source()
    weather_lagged = build_lagged_weather_source(weather)
    satellite = load_satellite_source()
    soil_source, soil_columns = load_soil_source()

    frames = {}
    dataset_audits = []
    coverage_frames = []
    yearly_frames = []
    missingness_frames = []
    availability_frames = []
    lag_audits = []
    timing_rows = []
    satellite_audits = []
    for name, path in DATASETS.items():
        log(f"Auditing {name}: {path.name}", log_path)
        frame, summary, lag_rows, timing = prepare_dataset(
            name,
            path,
            soil_source,
            soil_columns,
            weather_lagged,
            satellite,
        )
        frames[name] = frame
        dataset_audits.append(summary)
        lag_audits.extend(lag_rows)
        timing_rows.extend(timing)
        coverage, yearly, missingness, availability = coverage_audits(frame, name)
        coverage_frames.append(coverage)
        yearly_frames.append(yearly)
        missingness_frames.append(missingness)
        availability_frames.append(availability)

    dataset_audit_frame = pd.DataFrame(dataset_audits)
    if dataset_audit_frame["duplicate_keys"].any():
        raise ValueError("Duplicate target keys found.")
    if dataset_audit_frame["missing_targets"].any():
        raise ValueError("Missing target values found.")

    timing_audit = pd.DataFrame(timing_rows)
    lag_audit_frame = pd.DataFrame(lag_audits)
    common_keys, common_summary = common_year_target_audit(
        frames["kaggle_only"], frames["kaggle_plus_des"]
    )
    atomic_write_csv(dataset_audit_frame, run_dir / "dataset_summary.csv")
    atomic_write_csv(timing_audit, run_dir / "feature_timing_audit.csv")
    atomic_write_csv(lag_audit_frame, run_dir / "lag_audit.csv")
    atomic_write_csv(
        pd.concat(coverage_frames, ignore_index=True),
        run_dir / "coverage_by_source_crop_season.csv",
    )
    atomic_write_csv(
        pd.concat(yearly_frames, ignore_index=True),
        run_dir / "target_coverage_by_year.csv",
    )
    atomic_write_csv(
        pd.concat(missingness_frames, ignore_index=True),
        run_dir / "feature_missingness.csv",
    )
    atomic_write_csv(
        pd.concat(availability_frames, ignore_index=True),
        run_dir / "feature_availability_by_year.csv",
    )
    atomic_write_csv(common_summary, run_dir / "common_year_audit.csv")
    atomic_write_csv(common_keys, run_dir / "common_year_keys.csv")

    validation_years = [2005] if args.quick else list(VALIDATION_YEARS)
    model_names = QUICK_MODEL_CANDIDATES if args.quick else MODEL_CANDIDATES
    run_config = {
        "mode": mode,
        "datasets": {name: str(path) for name, path in DATASETS.items()},
        "weather_source": str(WEATHER_SOURCE),
        "satellite_source_audited_but_excluded": str(SATELLITE_SOURCE),
        "soil_source": str(SOIL_SOURCE),
        "target": TARGET,
        "validation_years": validation_years,
        "test_start_year": None if args.quick else TEST_START_YEAR,
        "forecast_cutoffs": {
            "Kharif": "June 1",
            "Rabi": "November 1",
            "basis": "User-selected season-start cutoff; crop-specific sowing dates not provided.",
        },
        "feature_sets": {
            "prior_yield_lags_only": LAG_FEATURES,
            "verified_weather_soil_only": WEATHER_FEATURES + soil_columns,
            "prior_yield_lags_plus_weather_soil": (
                LAG_FEATURES + WEATHER_FEATURES + soil_columns
            ),
        },
        "excluded_features": {
            "satellite": "Previous-year source values match, but stage date bounds and processing code are absent.",
            "pre_weather_valid_days_*": "Coverage metadata, not a physical weather variable.",
            "area_ha/production_tonnes": "Target-year outcome leakage.",
            "target_source": "Reporting metadata only.",
            "unreviewed_columns": "Not admitted as predictors.",
        },
        "models": model_names,
        "ensemble_weights": ENSEMBLE_WEIGHTS,
        "selection": "Validation mean annual MAE only; final backtest years are not used to select.",
    }
    atomic_write_text(json.dumps(run_config, indent=2), run_dir / "run_config.json")

    predictions = []
    all_candidate_scores = []
    all_candidate_year_scores = []
    all_selection_rows = []
    artifact_dir = run_dir / "selected_model_artifacts"
    for dataset_name, data in frames.items():
        log(
            f"Starting {dataset_name}: {data.year_start.min()}-{data.year_start.max()}",
            log_path,
        )
        for crop in sorted(data["crop"].unique()):
            crop_data = (
                data.loc[data["crop"].eq(crop)]
                .sort_values(["year_start", "season", "district_key"])
                .reset_index(drop=True)
            )
            valid_rows = {
                year: crop_data.loc[crop_data["year_start"].eq(year)].reset_index(drop=True)
                for year in validation_years
                if crop_data["year_start"].eq(year).any()
            }
            years = sorted(valid_rows)
            if not years:
                raise ValueError(f"No validation rows for {dataset_name}/{crop}.")
            model_cache = {}
            baseline_cache = {}
            for year in years:
                train = crop_data.loc[crop_data["year_start"].lt(year)]
                future = valid_rows[year]
                if train["year_start"].nunique() < MIN_TRAIN_YEARS:
                    raise ValueError(f"Insufficient training history before {year}.")
                model_cache[("actual", year)] = future[TARGET].to_numpy(dtype=float)
                baseline_cache[year] = previous_yield_baseline(train, future)
                log(
                    f"  {dataset_name} / {crop}: validation year {year}; "
                    f"train through {train.year_start.max()}, {len(future)} rows",
                    log_path,
                )
                for feature_set in FEATURE_SETS:
                    for approach in APPROACHES:
                        for model_name in model_names:
                            model_cache[
                                (feature_set, approach, model_name, year)
                            ] = predict_strategy(
                                train,
                                future,
                                feature_set,
                                approach,
                                model_name,
                                soil_columns,
                            )

            candidate_scores, candidate_year_scores, specs = generate_validation_candidates(
                dataset_name,
                crop,
                model_cache,
                baseline_cache,
                valid_rows,
                years,
                model_names,
            )
            selected_sets, best_by_feature_set, overall = select_validation_configs(
                candidate_scores
            )
            selected_sets.insert(0, "crop", crop)
            selected_sets.insert(0, "dataset", dataset_name)
            all_selection_rows.extend(selected_sets.to_dict("records"))
            all_candidate_scores.extend(candidate_scores.to_dict("records"))
            all_candidate_year_scores.extend(
                candidate_year_scores.to_dict("records")
            )
            log(
                f"  {dataset_name} / {crop}: overall validation selection "
                f"{overall['overall'][0]} / {overall['overall'][1]} / "
                f"{overall['overall'][2]}",
                log_path,
            )

            for year in years:
                future = valid_rows[year]
                predictions.extend(
                    make_records(
                        dataset_name,
                        "validation",
                        crop,
                        future,
                        baseline_cache[year],
                        "previous_year_yield_baseline",
                        "season_specific_baseline",
                        "PreviousYearYield",
                        "baseline",
                    )
                )
                for feature_set in FEATURE_SETS:
                    config_key = best_by_feature_set[feature_set]
                    config = specs[config_key]
                    forecast = candidate_prediction(
                        model_cache,
                        year,
                        feature_set,
                        config_key[1],
                        config["models"],
                        config["weights"],
                    )
                    predictions.extend(
                        make_records(
                            dataset_name,
                            "validation",
                            crop,
                            future,
                            forecast,
                            feature_set,
                            config_key[1],
                            config_key[2],
                            "feature_set_best",
                            config["models"],
                            config["weights"],
                        )
                    )
                overall_key = overall["overall"]
                overall_spec = specs[overall_key]
                overall_forecast = candidate_prediction(
                    model_cache,
                    year,
                    overall_key[0],
                    overall_key[1],
                    overall_spec["models"],
                    overall_spec["weights"],
                )
                predictions.extend(
                    make_records(
                        dataset_name,
                        "validation",
                        crop,
                        future,
                        overall_forecast,
                        overall_key[0],
                        overall_key[1],
                        overall_key[2],
                        "overall_selected",
                        overall_spec["models"],
                        overall_spec["weights"],
                    )
                )

            atomic_write_csv(
                pd.DataFrame(all_candidate_scores),
                run_dir / "validation_candidate_scores.csv",
            )
            atomic_write_csv(
                pd.DataFrame(all_candidate_year_scores),
                run_dir / "validation_candidate_scores_per_year.csv",
            )
            atomic_write_csv(
                pd.DataFrame(all_selection_rows),
                run_dir / "selected_feature_sets.csv",
            )
            atomic_write_csv(
                pd.DataFrame(predictions), run_dir / "prediction_level_errors.csv"
            )
            write_metrics(pd.DataFrame(predictions), run_dir)

            if not args.quick:
                test_years = sorted(
                    int(year)
                    for year in crop_data.loc[
                        crop_data["year_start"].ge(TEST_START_YEAR), "year_start"
                    ].unique()
                )
                configs_to_test = {
                    feature_set: (
                        best_by_feature_set[feature_set],
                        specs[best_by_feature_set[feature_set]],
                    )
                    for feature_set in FEATURE_SETS
                }
                overall_key = overall["overall"]
                configs_to_test["overall_selected"] = (
                    overall_key,
                    specs[overall_key],
                )
                for year in test_years:
                    train = crop_data.loc[crop_data["year_start"].lt(year)]
                    future = crop_data.loc[
                        crop_data["year_start"].eq(year)
                    ].reset_index(drop=True)
                    if train["year_start"].nunique() < MIN_TRAIN_YEARS:
                        raise ValueError(f"Insufficient training history before {year}.")
                    log(
                        f"  {dataset_name} / {crop}: test forecast {year}; "
                        f"train through {train.year_start.max()}, {len(future)} rows",
                        log_path,
                    )
                    baseline = previous_yield_baseline(train, future)
                    predictions.extend(
                        make_records(
                            dataset_name,
                            "test_backtest",
                            crop,
                            future,
                            baseline,
                            "previous_year_yield_baseline",
                            "season_specific_baseline",
                            "PreviousYearYield",
                            "baseline",
                        )
                    )
                    cached_test = {}
                    for label, (config_key, config) in configs_to_test.items():
                        config_id = (config_key, tuple(config["models"]), tuple(config["weights"]))
                        if config_id not in cached_test:
                            cached_test[config_id] = candidate_prediction_for_test(
                                train,
                                future,
                                config_key,
                                config,
                                soil_columns,
                            )
                        role = (
                            "overall_selected"
                            if label == "overall_selected"
                            else "feature_set_best"
                        )
                        predictions.extend(
                            make_records(
                                dataset_name,
                                "test_backtest",
                                crop,
                                future,
                                cached_test[config_id],
                                config_key[0],
                                config_key[1],
                                config_key[2],
                                role,
                                config["models"],
                                config["weights"],
                            )
                        )
                    atomic_write_csv(
                        pd.DataFrame(predictions),
                        run_dir / "prediction_level_errors.csv",
                    )
                    write_metrics(pd.DataFrame(predictions), run_dir)

                if not args.quick:
                    save_artifacts(
                        dataset_name,
                        crop,
                        crop_data,
                        soil_columns,
                        best_by_feature_set,
                        specs,
                        artifact_dir,
                    )

    predictions_frame = pd.DataFrame(predictions)
    candidate_scores_frame = pd.DataFrame(all_candidate_scores)
    candidate_year_scores_frame = pd.DataFrame(all_candidate_year_scores)
    selections_frame = pd.DataFrame(all_selection_rows)
    atomic_write_csv(
        candidate_scores_frame, run_dir / "validation_candidate_scores.csv"
    )
    atomic_write_csv(
        candidate_year_scores_frame,
        run_dir / "validation_candidate_scores_per_year.csv",
    )
    atomic_write_csv(selections_frame, run_dir / "selected_feature_sets.csv")
    atomic_write_csv(predictions_frame, run_dir / "prediction_level_errors.csv")
    write_metrics(predictions_frame, run_dir)
    atomic_write_csv(
        build_feature_set_comparison(
            candidate_scores_frame,
            selections_frame,
            pd.read_csv(run_dir / "metrics_pooled.csv"),
        ),
        run_dir / "feature_set_comparison.csv",
    )
    common_prediction = predictions_frame.loc[
        predictions_frame["split"].eq("test_backtest")
        & predictions_frame["forecast_year"].between(2011, 2014)
    ].copy()
    common_keys = [
        "crop",
        "season",
        "forecast_year",
        "district_key",
        "feature_set",
        "method_role",
    ]
    if not common_prediction.empty:
        paired = common_prediction.groupby(common_keys)["dataset"].nunique()
        common_prediction = common_prediction.loc[
            common_prediction.set_index(common_keys).index.isin(
                paired[paired.eq(len(DATASETS))].index
            )
        ]
    common_metrics = (
        summarize_predictions(
            common_prediction,
            [
                "dataset",
                "split",
                "crop",
                "season",
                "feature_set",
                "approach",
                "candidate",
                "method_role",
            ],
        )
        if not common_prediction.empty
        else pd.DataFrame()
    )
    atomic_write_csv(
        common_metrics, run_dir / "common_year_backtest_comparison.csv"
    )
    report = report_text(
        run_dir,
        dataset_audit_frame,
        timing_audit,
        lag_audit_frame,
        selections_frame,
        args.quick,
    )
    atomic_write_text(report, run_dir / "audit_and_results_report.md")
    log(
        f"Completed {mode} run. Report: {run_dir / 'audit_and_results_report.md'}",
        log_path,
    )
    return run_dir


def candidate_prediction_for_test(
    train: pd.DataFrame,
    future: pd.DataFrame,
    config_key: tuple[str, str, str],
    config: dict,
    soil_columns: list[str],
) -> np.ndarray:
    return config_prediction(
        train,
        future,
        config_key[0],
        config_key[1],
        config,
        soil_columns,
    )


def save_artifacts(
    dataset: str,
    crop: str,
    data: pd.DataFrame,
    soil_columns: list[str],
    best_by_feature_set: dict,
    specs: dict,
    artifact_dir: Path,
) -> None:
    for feature_set, config_key in best_by_feature_set.items():
        config = specs[config_key]
        fitted = {}
        if config_key[1] == "pooled_crop":
            for model in config["models"]:
                columns = model_feature_columns(feature_set, soil_columns)
                categorical = ["season"]
                estimator = build_pipeline(model, columns, categorical)
                estimator.fit(data[columns + categorical], data[TARGET])
                fitted[model] = estimator
        else:
            for season in sorted(data["season"].unique()):
                season_rows = data.loc[data["season"].eq(season)]
                columns = model_feature_columns(feature_set, soil_columns)
                fitted[season] = {}
                for model in config["models"]:
                    estimator = build_pipeline(model, columns, [])
                    estimator.fit(season_rows[columns], season_rows[TARGET])
                    fitted[season][model] = estimator
        payload = {
            "dataset": dataset,
            "crop": crop,
            "feature_set": feature_set,
            "approach": config_key[1],
            "candidate": config_key[2],
            "model_members": config["models"],
            "model_weights": config["weights"],
            "feature_columns": model_feature_columns(feature_set, soil_columns),
            "season_categorical": config_key[1] == "pooled_crop",
            "target": TARGET,
            "estimators": fitted,
        }
        path = artifact_dir / (
            f"selected_{dataset}_{safe_name(crop)}_{safe_name(feature_set)}.joblib"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(payload, path)


def build_feature_set_comparison(
    candidate_scores: pd.DataFrame,
    selections: pd.DataFrame,
    pooled_metrics: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for (dataset, crop), crop_selections in selections.groupby(
        ["dataset", "crop"], sort=True
    ):
        lag_selection = crop_selections.loc[
            crop_selections["feature_set"].eq("prior_yield_lags_only")
        ].iloc[0]
        lag_test = pooled_metrics.loc[
            pooled_metrics["dataset"].eq(dataset)
            & pooled_metrics["crop"].eq(crop)
            & pooled_metrics["feature_set"].eq("prior_yield_lags_only")
            & pooled_metrics["method_role"].eq("feature_set_best")
            & pooled_metrics["split"].eq("test_backtest")
            & pooled_metrics["scope"].eq("crop_pooled")
        ]
        lag_test_mae = float(lag_test.iloc[0]["mae"]) if not lag_test.empty else np.nan
        baseline_validation = candidate_scores.loc[
            candidate_scores["dataset"].eq(dataset)
            & candidate_scores["crop"].eq(crop)
            & candidate_scores["feature_set"].eq("previous_year_yield_baseline")
        ].iloc[0]
        baseline_test = pooled_metrics.loc[
            pooled_metrics["dataset"].eq(dataset)
            & pooled_metrics["crop"].eq(crop)
            & pooled_metrics["feature_set"].eq("previous_year_yield_baseline")
            & pooled_metrics["method_role"].eq("baseline")
            & pooled_metrics["split"].eq("test_backtest")
            & pooled_metrics["scope"].eq("crop_pooled")
        ]
        baseline_test_row = baseline_test.iloc[0] if not baseline_test.empty else {}

        for _, selected in crop_selections.iterrows():
            feature_set = selected["feature_set"]
            val_metrics = candidate_scores.loc[
                candidate_scores["dataset"].eq(dataset)
                & candidate_scores["crop"].eq(crop)
                & candidate_scores["feature_set"].eq(feature_set)
                & candidate_scores["approach"].eq(selected["approach"])
                & candidate_scores["candidate"].eq(selected["candidate"])
            ]
            test_metrics = pooled_metrics.loc[
                pooled_metrics["dataset"].eq(dataset)
                & pooled_metrics["crop"].eq(crop)
                & pooled_metrics["feature_set"].eq(feature_set)
                & pooled_metrics["approach"].eq(selected["approach"])
                & pooled_metrics["candidate"].eq(selected["candidate"])
                & pooled_metrics["method_role"].eq("feature_set_best")
                & pooled_metrics["split"].eq("test_backtest")
                & pooled_metrics["scope"].eq("crop_pooled")
            ]
            if val_metrics.empty:
                continue
            val_row = val_metrics.iloc[0]
            test_row = test_metrics.iloc[0] if not test_metrics.empty else {}
            rows.append(
                {
                    "dataset": dataset,
                    "crop": crop,
                    "feature_set": feature_set,
                    "approach": selected["approach"],
                    "candidate": selected["candidate"],
                    "validation_mean_annual_mae": val_row["mean_annual_mae"],
                    "validation_mae": val_row["mae"],
                    "validation_rmse": val_row["rmse"],
                    "validation_r2": val_row["r2"],
                    "validation_bias": val_row["bias"],
                    "validation_mae_gain_vs_previous_year_baseline": (
                        float(baseline_validation["mean_annual_mae"])
                        - float(val_row["mean_annual_mae"])
                    ),
                    "validation_mae_gain_vs_lags_only_best": (
                        float(lag_selection["validation_mean_annual_mae"])
                        - float(val_row["mean_annual_mae"])
                    ),
                    "test_n": test_row.get("n", np.nan),
                    "test_mae": test_row.get("mae", np.nan),
                    "test_rmse": test_row.get("rmse", np.nan),
                    "test_r2": test_row.get("r2", np.nan),
                    "test_bias": test_row.get("bias", np.nan),
                    "test_mae_gain_vs_previous_year_baseline": (
                        float(baseline_test_row["mae"]) - float(test_row["mae"])
                        if not test_metrics.empty and not baseline_test.empty
                        else np.nan
                    ),
                    "test_mae_gain_vs_lags_only_best": (
                        lag_test_mae - float(test_row["mae"])
                        if not test_metrics.empty and not np.isnan(lag_test_mae)
                        else np.nan
                    ),
                    "overall_selected": bool(selected["overall_selected"]),
                }
            )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run strict pre-season crop-yield feature-set backtests."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run one validation year with two models; skip final backtest/artifacts.",
    )
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
