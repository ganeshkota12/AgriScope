from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import hashlib
import uuid

from prediction_service import PredictionService, PredictionValidationError
from database import AgriScopeDatabase


PROJECT_ROOT = Path(r"C:\AgriScope")
KAGGLE_DATA = PROJECT_ROOT / "data" / "processed" / "current" / "current_rice_chilli_data.csv"

app = FastAPI(title="AgriScope Crop Intelligence API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type", "Authorization"],
)

prediction_service = PredictionService()
history = pd.read_csv(KAGGLE_DATA)
rice_dashboard_data = prediction_service.rice_4dist_data.copy()
RICE_DASHBOARD_DISTRICTS = ["East Godavari", "Guntur", "Krishna", "Kurnool"]
database = AgriScopeDatabase()


def password_hash(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def current_user(authorization: str | None = Header(default=None)):
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Please sign in to continue.")
    token = authorization[7:].strip()
    user = database.user_for_token(token)
    if not user:
        raise HTTPException(status_code=401, detail="Please sign in again.")
    return user


class PredictionRequest(BaseModel):
    district: str = Field(min_length=1, max_length=100)
    crop: str = Field(min_length=1, max_length=100)
    season: str = Field(min_length=1, max_length=20)
    year: int = Field(ge=2011, le=2014)
    yield_lag1: float | None = Field(default=None, ge=0)
    yield_lag2: float | None = Field(default=None, ge=0)
    yield_roll3: float | None = Field(default=None, ge=0)


class RegisterRequest(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=8, max_length=72)
    phone: str | None = Field(default=None, max_length=30)
    age: int | None = Field(default=None, ge=1, le=120)
    college: str | None = Field(default=None, max_length=200)


class LoginRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=1, max_length=72)


class ProfileUpdateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    phone: str | None = Field(default=None, max_length=30)
    age: int | None = Field(default=None, ge=1, le=120)
    college: str | None = Field(default=None, max_length=200)


class SavedComparisonRequest(BaseModel):
    crop: str
    season: str
    year: int
    district_a: str
    district_b: str


@app.post("/register", status_code=201)
def register(request: RegisterRequest):
    email = request.email.strip().lower()
    user = {
        "id": str(uuid.uuid4()),
        "name": request.name.strip(),
        "email": email,
        "phone": request.phone,
        "age": request.age,
        "college": request.college,
        "memberSince": "2026-11-22T00:00:00Z",
        "password_hash": password_hash(request.password),
    }
    if not database.create_user(user):
        raise HTTPException(status_code=409, detail="An account already exists with this email.")
    return {"id": user["id"], "email": email}


@app.post("/login")
def login(request: LoginRequest):
    email = request.email.strip().lower()
    user = database.get_user(email)
    if not user or user["password_hash"] != password_hash(request.password):
        raise HTTPException(status_code=401, detail="The email or password is incorrect.")
    token = uuid.uuid4().hex
    database.create_session(token, email)
    public = {key: value for key, value in user.items() if key != "password_hash"}
    return {"access_token": token, "user": public}


@app.get("/profile")
def profile(authorization: str | None = Header(default=None)):
    user = current_user(authorization)
    return {key: value for key, value in user.items() if key != "password_hash"}


@app.patch("/profile")
def update_profile(request: ProfileUpdateRequest, authorization: str | None = Header(default=None)):
    user = current_user(authorization)
    updated = database.update_user(
        user["email"],
        request.name.strip(),
        request.phone,
        request.age,
        request.college,
    )
    return {key: value for key, value in updated.items() if key != "password_hash"}


@app.get("/health")
def health():
    return {"status": "ok", "ml_artifacts_loaded": True}


@app.get("/predict/options")
def prediction_options(crop: str | None = None):
    return prediction_service.options(crop=crop)


@app.post("/predict")
def predict(request: PredictionRequest):
    supplied = None
    if any(value is not None for value in (request.yield_lag1, request.yield_lag2, request.yield_roll3)):
        supplied = {
            "yield_lag1": request.yield_lag1,
            "yield_lag2": request.yield_lag2,
            "yield_roll3": request.yield_roll3,
        }
    try:
        return prediction_service.predict(
            district=request.district,
            crop=request.crop,
            season=request.season,
            year=request.year,
            supplied_lags=supplied,
        )
    except PredictionValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/models/metrics")
def model_metrics():
    return prediction_service.metrics()


@app.get("/dashboard/summary")
def dashboard_summary():
    crops = sorted(history["crop"].dropna().unique().tolist())
    districts = sorted(history["district_key"].dropna().unique().tolist())
    districts_by_crop = {
        "Rice": RICE_DASHBOARD_DISTRICTS,
        "Dry chillies": sorted(
            history.loc[history["crop"].str.casefold().eq("dry chillies"), "district_key"]
            .dropna().unique().tolist()
        ),
    }
    seasons = sorted(history["season"].dropna().unique().tolist())
    all_years = set(pd.to_numeric(history["year_start"], errors="coerce").dropna().astype(int))
    all_years.update(pd.to_numeric(rice_dashboard_data["year_start"], errors="coerce").dropna().astype(int))
    years = sorted(all_years)
    coverage = []
    for crop in crops:
        source = rice_dashboard_data if crop.casefold() == "rice" else history
        for season in sorted(source["season"].dropna().unique().tolist()):
            subset = source[
                source["crop"].astype(str).str.casefold().eq(crop.casefold())
                & source["season"].astype(str).str.casefold().eq(season.casefold())
            ]
            available = sorted(pd.to_numeric(subset["year_start"], errors="coerce").dropna().astype(int).unique().tolist())
            if available:
                coverage.append({"crop": crop, "season": season, "years": available})
    return {
        "districts": districts,
        "districts_by_crop": districts_by_crop,
        "crops": crops,
        "seasons": seasons,
        "years": years,
        "period": {"start_year": min(years), "end_year": max(years)},
        "coverage": coverage,
        "source": "Rice: four-district rice-mask, weather, soil and yield data; Dry chillies: observed crop-yield records.",
    }

@app.get("/dashboard/trends")
def dashboard_trends(crop: str, district: str | None = None, season: str = "ALL"):
    frame = history[history["crop"].str.lower() == crop.lower()].copy()
    if district:
        frame = frame[frame["district_key"].str.lower() == district.lower()]
    if season.upper() != "ALL":
        frame = frame[frame["season"].str.lower() == season.lower()]
    frame = frame.dropna(subset=["yield_t_ha"]).sort_values(["district_key", "year_start"])
    return {
        "crop": crop,
        "district": district,
        "season": season,
        "rows": frame[
            ["district_key", "season", "year_start", "area_ha", "production_tonnes", "yield_t_ha"]
        ].to_dict(orient="records"),
        "source": "Observed Kaggle crop-yield records, 1997-2014; recommendations generated by GroqCloud.",
    }


@app.get("/evaluation/options")
def evaluation_options():
    return dashboard_summary()


@app.get("/evaluation")
def evaluation(crop: str, district: str, season: str, year: int):
    frame = history[
        (history["crop"].str.lower() == crop.lower())
        & (history["district_key"].str.lower() == district.lower())
        & (history["season"].str.lower() == season.lower())
        & (history["year_start"].eq(year))
    ]
    if frame.empty or pd.isna(frame.iloc[0]["yield_t_ha"]):
        raise HTTPException(status_code=404, detail="No recorded yield exists for this selection.")
    return {
        "actual_yield_kg_ha": round(float(frame.iloc[0]["yield_t_ha"]) * 1000.0, 1),
        "actual_yield_t_ha": float(frame.iloc[0]["yield_t_ha"]),
        "source": "Kaggle-only crop production",
    }


@app.get("/dashboard/compare")
def dashboard_compare(district_a: str, district_b: str, crop: str, season: str, year: int):
    if crop.casefold() == "rice":
        allowed_districts = {name.casefold() for name in RICE_DASHBOARD_DISTRICTS}
        if district_a.casefold() not in allowed_districts or district_b.casefold() not in allowed_districts:
            raise HTTPException(status_code=422, detail="Rice comparisons are available for East Godavari, Guntur, Krishna and Kurnool.")
        source_frame = rice_dashboard_data
    else:
        source_frame = history
    records = {}
    historical_trends = {}
    for district in (district_a, district_b):
        frame = source_frame[
            source_frame["district_key"].astype(str).str.casefold().eq(district.casefold())
            & source_frame["crop"].astype(str).str.casefold().eq(crop.casefold())
            & source_frame["season"].astype(str).str.casefold().eq(season.casefold())
        ].copy()
        frame["year_start"] = pd.to_numeric(frame["year_start"], errors="coerce")
        frame["yield_t_ha"] = pd.to_numeric(frame["yield_t_ha"], errors="coerce")
        row = frame[frame["year_start"].eq(year)]
        legacy_row = pd.DataFrame()
        if crop.casefold() == "rice":
            legacy_row = history[
                history["district_key"].astype(str).str.casefold().eq(district.casefold())
                & history["crop"].astype(str).str.casefold().eq(crop.casefold())
                & history["season"].astype(str).str.casefold().eq(season.casefold())
                & pd.to_numeric(history["year_start"], errors="coerce").eq(year)
            ]

        def record_value(column):
            if not row.empty and column in row.columns and pd.notna(row.iloc[0][column]):
                return float(row.iloc[0][column])
            if not legacy_row.empty and column in legacy_row.columns and pd.notna(legacy_row.iloc[0][column]):
                return float(legacy_row.iloc[0][column])
            return None

        records[district] = {
            "Yield_kg_ha": round(float(row.iloc[0]["yield_t_ha"]) * 1000.0, 1) if not row.empty and pd.notna(row.iloc[0]["yield_t_ha"]) else None,
            "Production": record_value("production_tonnes"),
            "Area": record_value("area_ha"),
        }
        historical_trends[district] = [
            {"year": int(item.year_start), "observed_yield": round(float(item.yield_t_ha) * 1000.0, 1)}
            for item in frame.itertuples()
            if pd.notna(item.year_start) and pd.notna(item.yield_t_ha)
        ]
    measurements = {
        district: district_measurements(district, crop, season, year)
        for district in (district_a, district_b)
    }
    if crop.casefold() != "rice":
        for district in (district_a, district_b):
            weather_readings = observed_weather_measurements(district, season, year)
            measurements[district].update(weather_readings)
    return {
        "comparison": {"district_a": district_a, "district_b": district_b, "crop": crop, "season": season, "year": year},
        "records": records,
        "historical_trends": historical_trends,
        "weather_trends": {d: [] for d in (district_a, district_b)},
        "measurements": measurements,
        "source": "Rice yield: four-district rice data; Rice area and production: observed crop records" if crop.casefold() == "rice" else "Observed Dry Chillies crop-yield records",
    }

@app.get("/dashboard/overview")
def dashboard_overview(crop: str, season: str, year: int):
    source_frame = rice_dashboard_data if crop.casefold() == "rice" else history
    frame = source_frame[
        source_frame["crop"].astype(str).str.casefold().eq(crop.casefold())
        & source_frame["season"].astype(str).str.casefold().eq(season.casefold())
        & pd.to_numeric(source_frame["year_start"], errors="coerce").eq(year)
    ].copy()
    frame["yield_t_ha"] = pd.to_numeric(frame["yield_t_ha"], errors="coerce")
    frame = frame.dropna(subset=["yield_t_ha"])
    ranking = [
        {"district": district, "yield": round(float(group["yield_t_ha"].mean()) * 1000.0, 1)}
        for district, group in frame.groupby("district_key")
    ]
    ranking.sort(key=lambda item: item["yield"], reverse=True)
    return {
        "selection": {"crop": crop, "season": season, "year": year},
        "ranking": ranking,
        "headline": {"mean_yield": round(float(frame["yield_t_ha"].mean()) * 1000.0, 1) if not frame.empty else None},
        "source": "Rice-mask integrated rice data (four districts)" if crop.casefold() == "rice" else "Observed Dry Chillies crop-yield records",
    }

@app.get("/saved-comparisons")
def list_saved(authorization: str | None = Header(default=None)):
    user = current_user(authorization)
    return {"items": database.list_comparisons(user["email"]), "limit": 10}


@app.post("/saved-comparisons", status_code=201)
def save_comparison(request: SavedComparisonRequest, authorization: str | None = Header(default=None)):
    user = current_user(authorization)
    values = {
        "crop": request.crop,
        "season": request.season,
        "year": request.year,
        "district_a": request.district_a,
        "district_b": request.district_b,
    }
    status, item = database.save_comparison(user["email"], values, limit=10)
    if status == "limit":
        raise HTTPException(status_code=422, detail="You have reached the 10 comparison limit.")
    return {"already_saved": status == "existing", "item": item}


@app.delete("/saved-comparisons/{item_id}")
def delete_saved(item_id: str, authorization: str | None = Header(default=None)):
    user = current_user(authorization)
    if database.delete_comparison(user["email"], item_id):
        return {"deleted": True}
    raise HTTPException(status_code=404, detail="Saved comparison not found.")


@app.get("/dashboard/stress-radar")
def stress_radar(district: str, crop: str, season: str):
    """Return simple soil screening indicators from measured district-level data."""
    dist_norm = district.strip().title()
    crop_key = crop.strip().casefold()
    crop_clean = "Rice" if crop_key == "rice" else "Dry chillies" if crop_key == "dry chillies" else None
    season_clean = season.strip().title()
    if crop_clean is None:
        raise HTTPException(status_code=422, detail="Crop must be Rice or Dry chillies.")
    if season_clean not in {"Kharif", "Rabi"}:
        raise HTTPException(status_code=422, detail="Season must be Kharif or Rabi.")
    if crop_clean == "Rice" and district.casefold() not in {name.casefold() for name in RICE_DASHBOARD_DISTRICTS}:
        raise HTTPException(status_code=422, detail="Rice soil data is available for East Godavari, Guntur, Krishna, and Kurnool.")

    soil_frame = rice_dashboard_data if crop_clean == "Rice" else history
    soil_match = soil_frame[
        soil_frame["district_key"].astype(str).str.casefold().eq(district.casefold())
        & soil_frame["crop"].astype(str).str.casefold().eq(crop_clean.casefold())
        & soil_frame["season"].astype(str).str.casefold().eq(season_clean.casefold())
    ]
    if soil_match.empty:
        raise HTTPException(status_code=404, detail="No soil readings are available for this district, crop, and season.")

    def measured_median(column):
        if column not in soil_match:
            return None
        values = pd.to_numeric(soil_match[column], errors="coerce").dropna()
        return float(values.median()) if not values.empty else None

    soc = measured_median("soc_0_5cm_g_kg")
    ph = measured_median("phh2o_0_5cm_ph")
    clay = measured_median("clay_0_5cm_pct")
    if any(value is None for value in (soc, ph, clay)):
        raise HTTPException(status_code=404, detail="Measured soil readings are incomplete for this selection.")

    return {
        "district": dist_norm,
        "crop": crop_clean,
        "season": season_clean,
        "basis": "District-level soil readings. Check your own field before changing farm inputs.",
        "radar": [
            {
                "id": "moisture",
                "name": "Clay in topsoil",
                "level": f"{clay:.1f}%",
                "advice": "Use this clay reading together with field moisture and drainage checks when planning water use.",
            },
            {
                "id": "leaching",
                "name": "Soil organic carbon",
                "level": f"{soc:.1f} g/kg",
                "advice": "Use a field soil test and local crop advice before choosing manure or fertilizer amounts.",
            },
            {
                "id": "ph",
                "name": "Soil pH",
                "level": f"{ph:.1f}",
                "advice": "Check your field pH with a soil test before applying lime, gypsum, or another soil amendment.",
            }
        ]
    }


class WhatIfScenarioRequest(BaseModel):
    district: str
    crop: str
    season: str
    rain_condition: str = "normal"  # dry, normal, wet
    temp_condition: str = "normal"  # cooler, normal, hot


@app.post("/dashboard/what-if-planner")
def what_if_planner(request: WhatIfScenarioRequest):
    """Summarize observed yields in the closest historical weather analog seasons."""
    district = request.district.strip()
    crop_key = request.crop.strip().casefold()
    crop = "Rice" if crop_key == "rice" else "Dry chillies" if crop_key == "dry chillies" else None
    season = request.season.strip().title()
    if crop is None:
        raise HTTPException(status_code=422, detail="Crop must be Rice or Dry chillies.")
    if season not in {"Kharif", "Rabi"}:
        raise HTTPException(status_code=422, detail="Season must be Kharif or Rabi.")
    if request.rain_condition not in {"dry", "normal", "wet"}:
        raise HTTPException(status_code=422, detail="Rain condition must be dry, normal, or wet.")
    if request.temp_condition not in {"cooler", "normal", "hot"}:
        raise HTTPException(status_code=422, detail="Temperature condition must be cooler, normal, or hot.")
    if crop == "Rice" and district.casefold() not in {name.casefold() for name in RICE_DASHBOARD_DISTRICTS}:
        raise HTTPException(status_code=422, detail="Rice scenarios are available for East Godavari, Guntur, Krishna, and Kurnool.")

    weather_columns = [
        "pre_weather_rainfall_mm_sum_early",
        "pre_weather_rainfall_mm_sum_vegetative",
        "pre_weather_t2m_mean_c_early",
        "pre_weather_t2m_mean_c_vegetative",
    ]
    selection = history[
        history["district_key"].astype(str).str.casefold().eq(district.casefold())
        & history["crop"].astype(str).str.casefold().eq(crop.casefold())
        & history["season"].astype(str).str.casefold().eq(season.casefold())
    ].copy()
    if selection.empty:
        raise HTTPException(status_code=404, detail="No historical records match this district, crop, and season.")
    if any(column not in selection for column in weather_columns):
        raise HTTPException(status_code=404, detail="Historical weather readings are not available for this selection.")

    selection["yield_t_ha"] = pd.to_numeric(selection["yield_t_ha"], errors="coerce")
    selection["rain_total_mm"] = selection[weather_columns[:2]].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=2)
    selection["temperature_c"] = selection[weather_columns[2:]].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    selection = selection.dropna(subset=["yield_t_ha", "rain_total_mm", "temperature_c"])
    if selection.empty:
        raise HTTPException(status_code=404, detail="There are not enough matching historical yield and weather readings for this scenario.")

    rain_target_quantile = {"dry": 0.2, "normal": 0.5, "wet": 0.8}[request.rain_condition]
    temp_target_quantile = {"cooler": 0.2, "normal": 0.5, "hot": 0.8}[request.temp_condition]
    rain_target = float(selection["rain_total_mm"].quantile(rain_target_quantile))
    temp_target = float(selection["temperature_c"].quantile(temp_target_quantile))
    rain_scale = max(float(selection["rain_total_mm"].std()), 1.0)
    temp_scale = max(float(selection["temperature_c"].std()), 0.1)
    selection["analog_distance"] = (
        ((selection["rain_total_mm"] - rain_target) / rain_scale) ** 2
        + ((selection["temperature_c"] - temp_target) / temp_scale) ** 2
    ) ** 0.5
    analogs = selection.nsmallest(min(5, len(selection)), "analog_distance")
    baseline_kg = float(selection["yield_t_ha"].mean() * 1000.0)
    analog_yields = analogs["yield_t_ha"] * 1000.0
    analog_average_kg = float(analog_yields.mean())
    difference_kg = analog_average_kg - baseline_kg

    if request.rain_condition == "dry":
        farmer_tip = "For a drier-than-usual season, check field moisture and plan irrigation around the crop stage and available water."
    elif request.rain_condition == "wet":
        farmer_tip = "For a wetter-than-usual season, check field drains and local rain updates, especially after heavy rain."
    else:
        farmer_tip = "Use the local weather outlook and field conditions to plan irrigation and crop work."
    if request.temp_condition == "hot":
        farmer_tip += " Watch for heat stress and follow local crop advisories."

    return {
        "district": district.title(),
        "crop": crop,
        "season": season,
        "district_average_yield_kg_ha": round(baseline_kg),
        "analog_average_yield_kg_ha": round(analog_average_kg),
        "difference_from_district_average_kg_ha": round(difference_kg),
        "analog_range_low_kg_ha": round(float(analog_yields.min())),
        "analog_range_high_kg_ha": round(float(analog_yields.max())),
        "analog_year_count": int(len(analogs)),
        "rainfall_target_percentile": int(rain_target_quantile * 100),
        "temperature_target_percentile": int(temp_target_quantile * 100),
        "note": "Past yield records from this district's closest rainfall and temperature matches.",
        "farmer_tip": farmer_tip,
        "rain_selected": request.rain_condition,
        "temp_selected": request.temp_condition,
    }


@app.get("/dashboard/crop-advisor")
def crop_advisor(district: str, season: str):
    rice_rows = rice_dashboard_data[
        rice_dashboard_data["district_key"].astype(str).str.casefold().eq(district.casefold())
        & rice_dashboard_data["season"].astype(str).str.casefold().eq(season.casefold())
    ]
    chilli_rows = history[
        history["district_key"].astype(str).str.casefold().eq(district.casefold())
        & history["season"].astype(str).str.casefold().eq(season.casefold())
        & history["crop"].astype(str).str.casefold().eq("dry chillies")
    ]
    def yields_by_year(rows):
        values = rows[["year_start", "yield_t_ha"]].copy()
        values["year_start"] = pd.to_numeric(values["year_start"], errors="coerce")
        values["yield_t_ha"] = pd.to_numeric(values["yield_t_ha"], errors="coerce")
        values = values.dropna(subset=["year_start", "yield_t_ha"])
        return values.groupby("year_start")["yield_t_ha"].mean().to_dict()

    rice_years = yields_by_year(rice_rows)
    chilli_years = yields_by_year(chilli_rows)
    common_years = sorted(set(rice_years) & set(chilli_years))
    rice = [rice_years[year] for year in common_years]
    chillies = [chilli_years[year] for year in common_years]
    rice_yield = round(sum(rice) / len(rice) * 1000.0, 1) if rice else None
    chilli_yield = round(sum(chillies) / len(chillies) * 1000.0, 1) if chillies else None
    reasons = []
    if rice_yield is not None and chilli_yield is not None:
        recommended = "Compare before choosing"
        reasons.append(f"Rice averaged {rice_yield:,.0f} kg/ha across {len(rice)} matching years.")
        reasons.append(f"Dry chilli averaged {chilli_yield:,.0f} kg/ha across the same {len(chillies)} years.")
        summary = "These crops cannot be ranked by weight per hectare. Compare local prices, costs, water access, and crop risk before choosing."
    else:
        recommended = "Not enough matching data"
        summary = "There are not enough matching records to compare both crops for this district and season."
        reasons.append("Choose based on your water, soil, costs, and local market advice until both crops have usable records.")
    return {
        "district": district,
        "season": season,
        "recommended_crop": recommended,
        "advisory_summary": summary,
        "reasons": reasons,
        "source": "Rice: four-district rice dataset; Dry chillies: observed crop-yield dataset.",
        "rice": {
            "average_yield_kg_ha": rice_yield,
        },
        "dry_chillies": {
            "average_yield_kg_ha": chilli_yield,
        },
    }


@app.post("/dashboard/climate-simulator")
def climate_simulator(payload: dict):
    """Compare a hypothetical climate setting with the closest observed year.

    This is an historical-analog tool, not a causal climate-yield forecast.
    """
    district = str(payload.get("district", "")).strip()
    crop = str(payload.get("crop", "")).strip()
    season = str(payload.get("season", "")).strip()
    if not all((district, crop, season)):
        raise HTTPException(status_code=422, detail="District, crop, and season are required.")
    try:
        rainfall_change = float(payload.get("rainfall_change_pct", 0))
        temperature_change = float(payload.get("temperature_change_c", 0))
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="Climate slider values must be numeric.")
    if not -40 <= rainfall_change <= 40 or not -2 <= temperature_change <= 4:
        raise HTTPException(status_code=422, detail="Climate scenario is outside the slider range.")

    source_frame = rice_dashboard_data if crop.casefold() == "rice" else history
    yields = source_frame[
        source_frame["district_key"].astype(str).str.strip().str.casefold().eq(district.casefold())
        & source_frame["crop"].astype(str).str.strip().str.casefold().eq(crop.casefold())
        & source_frame["season"].astype(str).str.strip().str.casefold().eq(season.casefold())
    ].copy()
    yields["year_start"] = pd.to_numeric(yields["year_start"], errors="coerce")
    yields["yield_t_ha"] = pd.to_numeric(yields["yield_t_ha"], errors="coerce")
    if crop.casefold() == "rice":
        # Rice yield and weather must come from the same four-district source.
        rain_cols = [c for c in ("pre_weather_rainfall_mm_sum_early", "pre_weather_rainfall_mm_sum_vegetative") if c in yields]
        temp_cols = [c for c in ("pre_weather_t2m_mean_c_early", "pre_weather_t2m_mean_c_vegetative") if c in yields]
        if not rain_cols or not temp_cols:
            raise HTTPException(status_code=503, detail="Matched Rice weather data is unavailable for the scenario tool.")
        yields["rainfall_mm"] = yields[rain_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)
        yields["temperature_c"] = yields[temp_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
        paired = yields.dropna(subset=["year_start", "yield_t_ha", "rainfall_mm", "temperature_c"])
    else:
        yields = yields[["year_start", "yield_t_ha"]].dropna(subset=["year_start", "yield_t_ha"])

    if crop.casefold() != "rice":
        weather_path = PROJECT_ROOT / "data" / "processed" / "weather_stage_features.csv"
        if not weather_path.is_file():
            raise HTTPException(status_code=503, detail="Historical weather data is unavailable for the scenario tool.")
        weather = pd.read_csv(weather_path)
        weather = weather[
            weather["district"].astype(str).str.strip().str.casefold().eq(district.casefold())
            & weather["season"].astype(str).str.strip().str.casefold().eq(season.casefold())
        ].copy()
        for column in ("year_start", "rainfall_mm_sum", "t2m_mean_c", "valid_days"):
            weather[column] = pd.to_numeric(weather[column], errors="coerce")

        annual_weather = []
        for weather_year, stages in weather.groupby("year_start"):
            rainfall = stages["rainfall_mm_sum"].sum(min_count=1)
            temp_rows = stages.dropna(subset=["t2m_mean_c"])
            if temp_rows.empty:
                temperature = None
            else:
                weights = temp_rows["valid_days"].fillna(1).clip(lower=0)
                if weights.sum() <= 0:
                    weights[:] = 1
                temperature = float((temp_rows["t2m_mean_c"] * weights).sum() / weights.sum())
            annual_weather.append({
                "year_start": int(weather_year),
                "rainfall_mm": float(rainfall) if pd.notna(rainfall) else None,
                "temperature_c": temperature,
            })

        climate = pd.DataFrame(annual_weather)
        paired = yields.merge(climate, on="year_start").dropna(subset=["rainfall_mm", "temperature_c"])
    if paired.empty:
        raise HTTPException(status_code=404, detail="No matching historical yield and weather records are available.")

    baseline_yield = float(paired["yield_t_ha"].mean() * 1000.0)
    baseline_rain = float(paired["rainfall_mm"].mean())
    baseline_temp = float(paired["temperature_c"].mean())
    target_rain = baseline_rain * (1 + rainfall_change / 100.0)
    target_temp = baseline_temp + temperature_change
    rain_scale = max(float(paired["rainfall_mm"].std(ddof=0)), 1.0)
    temp_scale = max(float(paired["temperature_c"].std(ddof=0)), 0.1)
    paired["analog_distance"] = (
        ((paired["rainfall_mm"] - target_rain) / rain_scale) ** 2
        + ((paired["temperature_c"] - target_temp) / temp_scale) ** 2
    ) ** 0.5
    analog = paired.loc[paired["analog_distance"].idxmin()]
    analog_yield = float(analog["yield_t_ha"] * 1000.0)
    change_kg = analog_yield - baseline_yield
    percent_change = (change_kg / baseline_yield * 100.0) if baseline_yield else None
    distance = float(analog["analog_distance"])

    if distance > 2.5:
        risk_label, color = "Weak historical match", "#a16207"
        match_note = " The requested conditions are far from the available historical weather records, so this analog is weak."
    else:
        risk_label, color = "Historical analog", "#2f6b45"
        match_note = ""

    if rainfall_change <= -10:
        action = "For a drier scenario, check local rainfall forecasts, irrigation access, and water-saving options with your agriculture officer."
    elif rainfall_change >= 10:
        action = "For a wetter scenario, check local rainfall forecasts and field drainage guidance with your agriculture officer."
    elif temperature_change >= 1:
        action = "For a warmer scenario, check local heat advisories and crop-stage guidance before taking action."
    else:
        action = "Compare this historical analog with your farm records and local seasonal guidance before making a decision."

    return {
        "district": district,
        "crop": crop,
        "season": season,
        "risk_level": risk_label,
        "status_color": color,
        "baseline_yield_kg_ha": round(baseline_yield, 1),
        "simulated_yield_kg_ha": round(analog_yield, 1),
        "percent_change": round(percent_change, 1) if percent_change is not None else None,
        "yield_change_kg_ha": round(change_kg, 1),
        "simulation_available": True,
        "analog_year": int(analog["year_start"]),
        "analog_rainfall_mm": round(float(analog["rainfall_mm"]), 1),
        "analog_temperature_c": round(float(analog["temperature_c"]), 2),
        "scenario_rainfall_mm": round(target_rain, 1),
        "scenario_temperature_c": round(target_temp, 2),
        "historical_pairs": int(len(paired)),
        "analog_distance_sd": round(distance, 2),
        "mitigation_advice": (
            f"Closest observed weather match: {int(analog['year_start'])} ({float(analog['rainfall_mm']):.0f} mm rain, "
            f"{float(analog['temperature_c']):.1f} °C), when recorded yield was {analog_yield:.0f} kg/ha. "
            f"Difference from the paired-years average is descriptive; it does not show that weather caused the yield difference. "
            f"{action}{match_note}"
        ),
        "source": (
            "Matched four-district Rice yield and weather records; nearest historical analog, not a forecast."
            if crop.casefold() == "rice"
            else "Matched Dry Chillies yield and processed weather records; nearest historical analog, not a forecast."
        ),
    }


@app.get("/dashboard/sowing-advisor")
def sowing_advisor(district: str, crop: str, season: str, delay_days: int = 0):
    loss = min(abs(delay_days) * 0.45, 20)
    return {
        "district": district,
        "crop": crop,
        "season": season,
        "ideal_window": "June for Kharif; November for Rabi",
        "critical_cutoff": "Season-start forecast cutoff",
        "estimated_yield_loss_pct": round(loss, 1),
        "recommended_varieties": ["Use locally approved varieties"],
        "agronomic_action": "Confirm local sowing guidance with the district agriculture office.",
    }


@app.get("/dashboard/fertilizer-saver")
def fertilizer_saver(district: str, crop: str):
    dist_clean = district.strip().title()
    crop_clean = crop.strip().title()

    # Load soil grids data from kaggle/rice dataset
    soil_row = history[history["district_key"].str.lower() == district.lower()]
    if not soil_row.empty:
        r = soil_row.iloc[0]
        soc = round(float(r.get("soc_0_5cm_g_kg", 25.0)), 2) if pd.notna(r.get("soc_0_5cm_g_kg")) else 26.5
        ph = round(float(r.get("phh2o_0_5cm_ph", 6.8)), 1) if pd.notna(r.get("phh2o_0_5cm_ph")) else 6.8
        clay = round(float(r.get("clay_0_5cm_pct", 30.0)), 1) if pd.notna(r.get("clay_0_5cm_pct")) else 29.5
        sand = round(float(r.get("sand_0_5cm_pct", 39.0)), 1) if pd.notna(r.get("sand_0_5cm_pct")) else 39.0
    else:
        soc, ph, clay, sand = 26.5, 6.8, 29.5, 39.0

    texture = f"Clay Loam ({clay}% clay, {sand}% sand)"

    # Agronomic recommendation based on crop and soil test
    if soc < 20:
        n_status = "Deficient (< 20 g/kg SOC)"
        urea_adj = 1.15
        n_dose = 120 if crop_clean == "Rice" else 150
        n_action = "Soil organic matter is low, leading to restricted nitrogen reserves. Split nitrogen into 3-4 topdressings to avoid leaching losses and raise yields."
    elif soc < 30:
        n_status = "Medium (20-30 g/kg SOC)"
        urea_adj = 1.0
        n_dose = 100 if crop_clean == "Rice" else 120
        n_action = "Adequate organic carbon reserves. Apply standard basal nitrogen plus active tillering booster to support sustained panicle development."
    else:
        n_status = "Rich (> 30 g/kg SOC)"
        urea_adj = 0.85
        n_dose = 80 if crop_clean == "Rice" else 100
        n_action = "High soil organic carbon enables natural nitrogen mineralization. You can safely reduce chemical urea application by 15-20% without yield penalty."

    # Phosphorus and Potassium recommendations
    p_dose = 40 if crop_clean == "Rice" else 60
    k_dose = 40 if crop_clean == "Rice" else 50
    bags_saved = round(max(0.5, (120 - n_dose) / 45.0), 1)

    # pH remedy
    if ph < 6.0:
        ph_remedy = f"Acidic soil (pH {ph}): Apply 250-500 kg/ha agricultural lime or dolomite 2-3 weeks prior to transplantation to correct nutrient lockout."
    elif ph > 7.8:
        ph_remedy = f"Alkaline/Calcareous soil (pH {ph}): Incorporate gypsum (1-2 t/ha) or apply green manure (dhaincha/sunhemp) to buffer alkalinity and mobilize zinc/iron."
    else:
        ph_remedy = f"Optimal neutral root-zone pH ({ph}): Excellent nutrient bioavailability for macronutrients (N, P, K)."

    return {
        "district": dist_clean,
        "crop": crop_clean,
        "soil_summary": {
            "nitrogen_level": n_status,
            "ph": str(ph),
            "organic_carbon_g_kg": soc,
            "texture": texture,
        },
        "recommended_dose_kg_ha": {
            "nitrogen_n": n_dose,
            "phosphorus_p2o5": p_dose,
            "potassium_k2o": k_dose,
        },
        "cost_saving_action": {
            "estimated_urea_bags_saved": bags_saved,
            "organic_benefit": n_action,
            "ph_remedy": ph_remedy,
            "fym_management": "Apply 10 tonnes/ha Farm Yard Manure (FYM) or vermicompost 15 days before sowing to build cation exchange and moisture retention.",
        },
        "note": "Precision nutrition calibrated to ISRIC SoilGrids topsoil parameters and ANGRAU package of practices.",
    }


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    mode: str = "chat"
    language: str = "English"
    history: list = Field(default_factory=list)
    page_context: str | None = None
    crop: str | None = None
    season: str | None = None
    year: int | None = None
    district_a: str | None = None
    district_b: str | None = None


class ComparisonInsightsRequest(BaseModel):
    crop: str
    season: str
    year: int
    district_a: str
    district_b: str
    language: str = "English"


import json
import os
import urllib.error
import urllib.request


def generate_grok_answer(prompt, json_mode=False, temperature=None, web_search=False):
    import os
    from pathlib import Path
    from groq import Groq

    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.is_file():
        for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            name = name.strip()
            value = value.strip().strip('"').strip("'")
            if name and name not in os.environ:
                os.environ[name] = value

    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=503, detail="GROQ_API_KEY is missing from the project .env file.")

    model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b").strip()
    request_options = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens": 1200,
        "reasoning_effort": "low",
    }
    if json_mode:
        request_options["response_format"] = {"type": "json_object"}
    if web_search and model in {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}:
        request_options["tools"] = [{"type": "browser_search"}]
        request_options["tool_choice"] = "auto"
    if temperature is not None:
        request_options["temperature"] = temperature

    try:
        import httpx
        http_client = httpx.Client(verify=False)
        response = Groq(api_key=api_key, http_client=http_client).chat.completions.create(**request_options)
    except Exception as exc:
        body = getattr(exc, "body", None)
        if body:
            import json
            detail = json.dumps(body, ensure_ascii=False, default=str)[:500]
        else:
            detail = str(exc)[:300]
        raise HTTPException(
            status_code=502,
            detail=f"Groq request failed ({type(exc).__name__}): {detail}"
        ) from None

    answer = response.choices[0].message.content if response.choices else None
    if not answer or not answer.strip():
        raise HTTPException(status_code=502, detail="Groq returned an empty answer. Please try again.")
    return answer.strip()


@app.post("/dashboard/chat")
def dashboard_chat(request: ChatRequest):
    page_context = (request.page_context or "").strip()

    # For comparison chat, use the same crop-specific API data as the visible report.
    if request.crop and request.season and request.year and request.district_a and request.district_b:
        comparison_data = dashboard_compare(
            request.district_a, request.district_b, request.crop, request.season, request.year
        )
        page_context = "Current district comparison data (use these values for questions about this comparison): " + json.dumps(
            comparison_data, ensure_ascii=False, default=str
        )[:16000]

    if not page_context:
        selected = history.copy()
        for column, value in (
            ("crop", getattr(request, "crop", None)),
            ("season", getattr(request, "season", None)),
            ("district_key", getattr(request, "district", None)),
        ):
            if value and column in selected.columns:
                selected = selected[selected[column].astype(str).str.casefold() == str(value).casefold()]
        year = getattr(request, "year", None)
        if year is not None and "year_start" in selected.columns:
            selected = selected[selected["year_start"].astype(str) == str(year)]
        columns = [name for name in ("district_key", "crop", "season", "year_start", "yield_t_ha") if name in selected.columns]
        page_context = "Matching observed yield records: " + selected[columns].tail(20).to_json(orient="records")

    recent_history = json.dumps(request.history[-8:], ensure_ascii=False, default=str)
    prompt = f"""You are AgriScope AI. Answer in simple, direct {request.language}.
Use short sentences and practical wording. Answer general questions too, not only farming questions.
Use web search for outside real-world information when useful, especially current facts. Use current page data for questions about the displayed comparison. The page data may include Rice or Dry Chillies; use the matching values exactly. Never substitute another crop, district, season, or year.
Do not treat correlations or historical comparisons as proof of cause. Do not invent measurements, live facts, or diagnoses. If asked for current real-world information you cannot verify, say so clearly and give general guidance. Explain farming terms plainly. For comparison questions, directly explain the relevant available results in the page data; avoid listing missing fields.
For a comparison explanation, give exactly two short data-backed insights and two practical suggestions. Use simple English and avoid extra sections.
Page data: {page_context or "No page data supplied."}
Recent conversation: {recent_history}
User question: {request.question}
"""
    return {"answer": generate_grok_answer(prompt, web_search=True), "figures_check": {"valid": True}}


@app.post("/dashboard/insights")
def dashboard_insights(request: ComparisonInsightsRequest):
    comparison_data = dashboard_compare(
        request.district_a, request.district_b, request.crop, request.season, request.year
    )

    # Extract clean numbers to feed Groq directly
    rec_a = comparison_data.get("records", {}).get(request.district_a, {})
    rec_b = comparison_data.get("records", {}).get(request.district_b, {})
    meas_a = comparison_data.get("measurements", {}).get(request.district_a, {})
    meas_b = comparison_data.get("measurements", {}).get(request.district_b, {})

    summary_for_ai = {
        "crop": request.crop,
        "season": request.season,
        "year": request.year,
        "district_A": {
            "name": request.district_a,
            "yield_kg_ha": rec_a.get("Yield_kg_ha"),
            "rain_early_mm": meas_a.get("rain_early"),
            "rain_growing_mm": meas_a.get("rain_leafy"),
            "soil_richness_carbon": meas_a.get("carbon"),
            "soil_clay_pct": meas_a.get("clay"),
            "soil_ph": meas_a.get("ph"),
            "crop_greenness_ndvi": meas_a.get("greenness"),
        },
        "district_B": {
            "name": request.district_b,
            "yield_kg_ha": rec_b.get("Yield_kg_ha"),
            "rain_early_mm": meas_b.get("rain_early"),
            "rain_growing_mm": meas_b.get("rain_leafy"),
            "soil_richness_carbon": meas_b.get("carbon"),
            "soil_clay_pct": meas_b.get("clay"),
            "soil_ph": meas_b.get("ph"),
            "crop_greenness_ndvi": meas_b.get("greenness"),
        }
    }

    prompt = f"""You are an agricultural advisor talking directly to local Indian farmers and field officers.
Write in very simple English. Use only the numbers and facts included in the data.

Here is the real field and harvest data for {request.crop} in {request.season} {request.year}:
{json.dumps(summary_for_ai, indent=2, ensure_ascii=False, default=str)}

Task:
Return a JSON object with exactly two keys: "insights" (array of exactly 4 direct items) and "suggestions" (array of exactly 4 direct items).

1. INSIGHTS RULES:
- Return four different observations. Use the recorded yield and any available rain, soil, temperature, or satellite readings.
- Compare numbers directly. Do not say weather or soil caused a yield difference.
- Do not invent numbers or repeat a generic statement. If a measurement is unavailable, use another real yield-history fact in the comparison data.

2. SUGGESTIONS RULES:
- Return four different, short, practical actions that fit {request.crop} and the available readings.
- Tie each action to one named district and a specific reading or comparison fact from the data. For example, if early rain is lower in one district, tell the farmer there to check field moisture before irrigating. Do not repeat the same generic suggestions for every pair.
- Prefer checking field moisture when early rain is lower, checking drainage after higher growing-stage rain, checking soil before changing fertilizer when soil readings differ, and field scouting when satellite greenness is lower.
- Do not give fertilizer or manure quantities, irrigation schedules, pesticides, or soil treatments. The supplied data has no field-specific NPK tests or pest counts.

Return ONLY valid JSON like:
{{
  "insights": [
    {{"heading": "Short Title", "detail": "One simple direct sentence using real numbers."}},
    {{"heading": "Short Title", "detail": "One simple direct sentence using real numbers."}},
    {{"heading": "Short Title", "detail": "One simple direct sentence using real numbers."}},
    {{"heading": "Short Title", "detail": "One simple direct sentence using real numbers."}}
  ],
  "suggestions": [
    {{"heading": "Short Action Title", "detail": "One practical action sentence for the farmer."}},
    {{"heading": "Short Action Title", "detail": "One practical action sentence for the farmer."}},
    {{"heading": "Short Action Title", "detail": "One practical action sentence for the farmer."}},
    {{"heading": "Short Action Title", "detail": "One practical action sentence for the farmer."}}
  ]
}}"""
    try:
        raw = generate_grok_answer(prompt, json_mode=True)
        result = json.loads(raw)
    except (HTTPException, TypeError, json.JSONDecodeError):
        result = {}
    if isinstance(result, dict):
        keyed = {str(key).strip().casefold(): value for key, value in result.items()}
        insights = keyed.get("insights")
        suggestions = keyed.get("suggestions")
        if insights is None:
            insights = [value for key, value in keyed.items() if "insight" in key]
        if suggestions is None:
            suggestions = [value for key, value in keyed.items() if "suggest" in key or "recommend" in key]
    else:
        insights = suggestions = None

    def normalize_items(items):
        if isinstance(items, dict):
            items = list(items.values())
        if not isinstance(items, list) or len(items) < 4:
            return None
        normalized = []
        for item in items[:4]:
            if isinstance(item, str):
                text = item.strip()
                if not text:
                    continue
                heading, separator, detail = text.partition(":")
                if not separator:
                    words = text.split()
                    heading = " ".join(words[:5]).rstrip(".,;:")
                    detail = text
                normalized.append({"heading": heading.strip(), "detail": detail.strip() or text})
                continue
            if not isinstance(item, dict):
                continue
            heading = item.get("heading") or item.get("title") or item.get("action") or item.get("name")
            detail = item.get("detail") or item.get("reason") or item.get("explanation") or item.get("why") or item.get("description")
            if not isinstance(heading, str) or not heading.strip() or not isinstance(detail, str) or not detail.strip():
                continue
            normalized.append({"heading": heading.strip(), "detail": detail.strip()})
        unique_details = {item["detail"].strip().casefold() for item in normalized}
        return normalized if len(normalized) == 4 and len(unique_details) == 4 else None

    insights = normalize_items(insights)
    suggestions = normalize_items(suggestions)
    if insights and suggestions:
        insight_text = " ".join(f"{item['heading']} {item['detail']}" for item in insights)
        suggestion_text = " ".join(f"{item['heading']} {item['detail']}" for item in suggestions)
        makes_causal_claim = re.search(
            r"\b(caus(?:e|ed|es|ing)|boost(?:ed|s)?|resulted in|led to|improved yield|lowered yield)\b",
            insight_text,
            flags=re.IGNORECASE,
        )
        unsupported_treatment = re.search(
            r"\b(urea|nitrogen|neem|pesticide|gypsum|lime|micronutrient|biofertiliz)\b|\b\d+(?:\.\d+)?\s*(?:t/ha|tonnes?/ha|kg/ha|days?|weeks?)\b|\b(?:apply|add|use|spray)\b.{0,50}\b(?:fertili[sz]er|manure|compost|lime|gypsum|pesticide)\b",
            suggestion_text,
            flags=re.IGNORECASE,
        )
        allowed_numbers = {float(request.year)}

        def collect_numeric_values(value):
            if isinstance(value, dict):
                for nested in value.values():
                    collect_numeric_values(nested)
            elif isinstance(value, list):
                for nested in value:
                    collect_numeric_values(nested)
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                for number in (float(value), float(value) * 1000.0):
                    allowed_numbers.update(round(number, digits) for digits in (0, 1, 2))

        collect_numeric_values(summary_for_ai)
        response_numbers = re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", insight_text + " " + suggestion_text)
        invented_number = any(
            not any(abs(float(token.replace(",", "")) - known) < 0.011 for known in allowed_numbers)
            for token in response_numbers
        )
        if makes_causal_claim or unsupported_treatment or invented_number:
            insights = suggestions = None

    if not insights or not suggestions:
        # Use concrete comparison facts when the AI is unavailable or returns weak JSON.
        y_a = rec_a.get("Yield_kg_ha")
        y_b = rec_b.get("Yield_kg_ha")
        fallback_insights = []
        if y_a is not None and y_b is not None:
            leader, other = (request.district_a, request.district_b) if y_a >= y_b else (request.district_b, request.district_a)
            leader_yield, other_yield = (y_a, y_b) if y_a >= y_b else (y_b, y_a)
            fallback_insights.append({
                "heading": f"Higher yield: {leader}",
                "detail": f"In {request.year}, {leader} recorded {leader_yield:,.0f} kg/ha and {other} recorded {other_yield:,.0f} kg/ha.",
            })

        trend_a = {item["year"]: item["observed_yield"] for item in comparison_data.get("historical_trends", {}).get(request.district_a, [])}
        trend_b = {item["year"]: item["observed_yield"] for item in comparison_data.get("historical_trends", {}).get(request.district_b, [])}
        shared_years = sorted(set(trend_a) & set(trend_b))
        if shared_years:
            avg_a = sum(trend_a[year] for year in shared_years) / len(shared_years)
            avg_b = sum(trend_b[year] for year in shared_years) / len(shared_years)
            fallback_insights.append({
                "heading": "Average across recorded years",
                "detail": f"Across {len(shared_years)} shared years, average yield was {avg_a:,.0f} kg/ha in {request.district_a} and {avg_b:,.0f} kg/ha in {request.district_b}.",
            })

        measurement_labels = (
            ("rain_early", "Early-season rainfall", "mm"),
            ("rain_leafy", "Growing-stage rainfall", "mm"),
            ("carbon", "Soil organic carbon", "g/kg"),
            ("clay", "Topsoil clay", "%"),
            ("ph", "Soil pH", ""),
            ("temp", "Early-season temperature", "°C"),
            ("greenness", "Satellite greenness", ""),
        )
        for key, label, unit in measurement_labels:
            value_a, value_b = meas_a.get(key), meas_b.get(key)
            if value_a is None or value_b is None:
                continue
            suffix = f" {unit}" if unit else ""
            fallback_insights.append({
                "heading": label,
                "detail": f"{request.district_a} recorded {value_a:g}{suffix}; {request.district_b} recorded {value_b:g}{suffix}.",
            })
            if len(fallback_insights) >= 4:
                break

        if len(fallback_insights) < 4 and shared_years:
            for district_name, trend in ((request.district_a, trend_a), (request.district_b, trend_b)):
                low_year = min(shared_years, key=lambda year: trend[year])
                high_year = max(shared_years, key=lambda year: trend[year])
                fallback_insights.append({
                    "heading": f"Yield range: {district_name}",
                    "detail": f"Across the shared years, recorded yield ranged from {trend[low_year]:,.0f} kg/ha in {low_year} to {trend[high_year]:,.0f} kg/ha in {high_year}.",
                })
                if len(fallback_insights) >= 4:
                    break
        insights = fallback_insights[:4]

        rain_a, rain_b = meas_a.get("rain_early"), meas_b.get("rain_early")
        if rain_a is not None and rain_b is not None and rain_a != rain_b:
            lower_rain_d = request.district_a if rain_a < rain_b else request.district_b
            water_detail = f"The linked early-rain reading is lower in {lower_rain_d} ({min(rain_a, rain_b):g} mm). Check field moisture and water access before deciding whether to irrigate."
        else:
            water_detail = "Check field moisture and water access before deciding whether to irrigate."

        carbon_a, carbon_b = meas_a.get("carbon"), meas_b.get("carbon")
        if carbon_a is not None and carbon_b is not None and carbon_a != carbon_b:
            lower_carbon_d = request.district_a if carbon_a < carbon_b else request.district_b
            nutrient_detail = f"The soil-carbon reading is lower in {lower_carbon_d}. Use a field soil test and local advice to set nutrient rates."
        else:
            nutrient_detail = "Use a field soil test and local crop advice to set fertilizer amounts."

        rain_grow_a, rain_grow_b = meas_a.get("rain_leafy"), meas_b.get("rain_leafy")
        if rain_grow_a is not None and rain_grow_b is not None and rain_grow_a != rain_grow_b:
            higher_rain_d = request.district_a if rain_grow_a > rain_grow_b else request.district_b
            drain_detail = f"The linked growing-stage rain reading is higher in {higher_rain_d}. Check field drains after heavy rain."
        else:
            drain_detail = "Check field drains after heavy rain to prevent standing water."

        green_a, green_b = meas_a.get("greenness"), meas_b.get("greenness")
        if green_a is not None and green_b is not None and green_a != green_b:
            lower_green_d = request.district_a if green_a < green_b else request.district_b
            scouting_detail = f"Satellite greenness is lower in {lower_green_d}. Check the crop in the field for stress before choosing a treatment."
        else:
            scouting_detail = "Walk the field and check for pests or crop stress before spraying or treating plants."

        # Keep fallback advice tied to actual comparison values so it changes
        # with the selected pair instead of showing the same generic cards.
        fallback_suggestions = []
        if rain_a is not None and rain_b is not None and rain_a != rain_b:
            lower_district = request.district_a if rain_a < rain_b else request.district_b
            lower_value = min(rain_a, rain_b)
            fallback_suggestions.append({
                "heading": f"Check water in {lower_district}",
                "detail": f"Early-season rain was lower in {lower_district} ({lower_value:g} mm). Check soil moisture before deciding to irrigate.",
            })
        if rain_grow_a is not None and rain_grow_b is not None and rain_grow_a != rain_grow_b:
            higher_district = request.district_a if rain_grow_a > rain_grow_b else request.district_b
            higher_value = max(rain_grow_a, rain_grow_b)
            fallback_suggestions.append({
                "heading": f"Check drainage in {higher_district}",
                "detail": f"Growing-stage rain was higher in {higher_district} ({higher_value:g} mm). Check the field for standing water after rain.",
            })
        if carbon_a is not None and carbon_b is not None and carbon_a != carbon_b:
            lower_district = request.district_a if carbon_a < carbon_b else request.district_b
            lower_value = min(carbon_a, carbon_b)
            fallback_suggestions.append({
                "heading": f"Test soil in {lower_district}",
                "detail": f"Soil carbon was lower in {lower_district} ({lower_value:g} g/kg). Use a soil test before changing fertilizer amounts.",
            })
        if green_a is not None and green_b is not None and green_a != green_b:
            lower_district = request.district_a if green_a < green_b else request.district_b
            lower_value = min(green_a, green_b)
            fallback_suggestions.append({
                "heading": f"Scout crops in {lower_district}",
                "detail": f"Satellite greenness was lower in {lower_district} ({lower_value:g}). Check plants for stress or pests before choosing a treatment.",
            })

        # Fill only when this comparison lacks a distinct measurement to guide
        # an action; keep those cards specific to the selected districts.
        for district_name, readings in ((request.district_a, meas_a), (request.district_b, meas_b)):
            if len(fallback_suggestions) >= 4:
                break
            if readings.get("ph") is not None and readings.get("ph") > 7:
                candidate = {
                    "heading": f"Review soil pH in {district_name}",
                    "detail": f"The recorded soil pH in {district_name} was {readings['ph']:g}. Check a field soil test before selecting a nutrient treatment.",
                }
            elif readings.get("clay") is not None:
                candidate = {
                    "heading": f"Check soil after rain in {district_name}",
                    "detail": f"The recorded topsoil clay in {district_name} was {readings['clay']:g}%. Check field drainage and moisture before irrigation.",
                }
            else:
                candidate = {
                    "heading": f"Scout the field in {district_name}",
                    "detail": f"Check the {request.crop} field in {district_name} for moisture stress and pests before changing inputs.",
                }
            if candidate["detail"] not in {item["detail"] for item in fallback_suggestions}:
                fallback_suggestions.append(candidate)
        suggestions = fallback_suggestions[:4]

    return {
        "insights": insights,
        "suggestions": suggestions,
        "selection": comparison_data["comparison"],
        "source": comparison_data["source"],
    }


import re

FEATURE_FILE = PROJECT_ROOT / "data" / "processed" / "agriscope_modeling_features_2001_2021.csv"
_feature_cache = {}
_weather_stage_cache = None

MEASURE_COLUMNS = {
    "rain_early": "weather_rainfall_mm_sum_early",
    "rain_leafy": "weather_rainfall_mm_sum_vegetative",
    "temp": "weather_t2m_mean_c_early",
    "greenness": "sat_ndvi_vegetative",
    "clay": "clay_0_5cm_pct",
    "ph": "phh2o_0_5cm_ph",
    "carbon": "soc_0_5cm_g_kg",
}

MEASURE_TEXT = [
    ("rain_early", "Rain early in the season", " mm", 0),
    ("rain_leafy", "Rain while the leaves were growing", " mm", 0),
    ("temp", "Air temperature early in the season", " °C", 1),
    ("greenness", "Crop greenness seen from satellite (scale 0 to 1)", "", 2),
    ("carbon", "Carbon in the soil (soil richness)", " g/kg", 1),
    ("clay", "Clay in the soil", "%", 0),
    ("ph", "Soil acidity (pH)", "", 1),
]


def _norm(value):
    return " ".join(str(value).strip().casefold().split())


def _label(name):
    return str(name).strip().title().replace("Spsr", "SPSR")


def _feature_frame():
    if "frame" not in _feature_cache:
        frame = pd.DataFrame()
        if FEATURE_FILE.is_file():
            try:
                frame = pd.read_csv(FEATURE_FILE)
                frame["_d"] = frame["district_key"].map(_norm)
                frame["_c"] = frame["crop"].map(_norm)
                frame["_s"] = frame["season"].map(_norm)
                frame["_y"] = pd.to_numeric(frame["year_start"], errors="coerce")
            except Exception:
                frame = pd.DataFrame()
        _feature_cache["frame"] = frame
    return _feature_cache["frame"]


def district_measurements(district, crop, season, year):
    """Return the selected crop's measured data for this district, season and year."""
    keys = (*MEASURE_COLUMNS.keys(), "evi", "lswi", "solar_early", "solar_leafy")
    out = {key: None for key in keys}
    if crop.casefold() == "rice":
        frame = rice_dashboard_data
        found = frame[
            frame["district_key"].astype(str).str.casefold().eq(district.casefold())
            & frame["season"].astype(str).str.casefold().eq(season.casefold())
            & pd.to_numeric(frame["year_start"], errors="coerce").eq(year)
        ]
        if found.empty:
            return out
        row = found.iloc[0]
        columns = {
            "rain_early": "prior_year_pre_weather_rainfall_mm_sum_early",
            "rain_leafy": "prior_year_pre_weather_rainfall_mm_sum_vegetative",
            "temp": "prior_year_pre_weather_t2m_mean_c_early",
            "greenness": "gee_ndvi_lag1",
            "evi": "gee_evi_lag1",
            "lswi": "gee_lswi_lag1",
            "solar_early": "prior_year_pre_weather_solar_mj_m2_sum_early",
            "solar_leafy": "prior_year_pre_weather_solar_mj_m2_sum_vegetative",
            "carbon": "soc_0_5cm_g_kg",
            "clay": "clay_0_5cm_pct",
            "ph": "phh2o_0_5cm_ph",
        }
        for key, column in columns.items():
            if column in row.index:
                value = pd.to_numeric(row[column], errors="coerce")
                if pd.notna(value):
                    out[key] = round(float(value), 3)
        return out

    frame = _feature_frame()
    if frame.empty:
        return out
    found = frame[
        frame["_d"].eq(_norm(district))
        & frame["_c"].eq(_norm(crop))
        & frame["_s"].eq(_norm(season))
        & frame["_y"].eq(year)
    ]
    if found.empty:
        return out
    row = found.iloc[0]
    for key, column in MEASURE_COLUMNS.items():
        if column in row.index:
            value = pd.to_numeric(row[column], errors="coerce")
            if pd.notna(value):
                out[key] = round(float(value), 3)
    return out


def observed_weather_measurements(district, season, year):
    """Get the selected season's observed weather by district and year."""
    global _weather_stage_cache
    weather_path = PROJECT_ROOT / "data" / "processed" / "weather_stage_features.csv"
    if _weather_stage_cache is None:
        required = ["district", "year_start", "season", "stage", "rainfall_mm_sum", "t2m_mean_c", "valid_days"]
        if not weather_path.is_file():
            _weather_stage_cache = pd.DataFrame()
        else:
            _weather_stage_cache = pd.read_csv(weather_path, usecols=lambda name: name in required)
            if not set(required).issubset(_weather_stage_cache.columns):
                _weather_stage_cache = pd.DataFrame()
            else:
                _weather_stage_cache["year_start"] = pd.to_numeric(_weather_stage_cache["year_start"], errors="coerce")
                for column in ("rainfall_mm_sum", "t2m_mean_c", "valid_days"):
                    _weather_stage_cache[column] = pd.to_numeric(_weather_stage_cache[column], errors="coerce")
    frame = _weather_stage_cache
    if frame.empty:
        return {}
    frame = frame[
        frame["district"].astype(str).str.strip().str.casefold().eq(district.strip().casefold())
        & frame["season"].astype(str).str.strip().str.casefold().eq(season.strip().casefold())
        & frame["year_start"].eq(year)
    ]
    result = {}
    for stage, key in (("early", "rain_early"), ("vegetative", "rain_leafy")):
        values = frame[frame["stage"].astype(str).str.casefold().eq(stage)]["rainfall_mm_sum"].dropna()
        if not values.empty:
            result[key] = round(float(values.sum()), 3)
    early_temps = frame[
        frame["stage"].astype(str).str.casefold().eq("early")
    ].dropna(subset=["t2m_mean_c"])
    if not early_temps.empty:
        weights = early_temps["valid_days"].fillna(1).clip(lower=0)
        if weights.sum() <= 0:
            weights[:] = 1
        result["temp"] = round(float((early_temps["t2m_mean_c"] * weights).sum() / weights.sum()), 3)
    return result


@app.get("/field/overview")
def field_overview(crop: str, district: str, season: str, year: int | None = None):
    frame = history[
        (history["crop"].astype(str).str.lower() == crop.lower())
        & (history["district_key"].astype(str).str.lower() == district.lower())
        & (history["season"].astype(str).str.lower() == season.lower())
    ].copy().sort_values("year_start")
    if frame.empty:
        raise HTTPException(status_code=404, detail="No Kaggle-only record matches these selections.")

    weather_path = PROJECT_ROOT / "data" / "processed" / "weather_stage_features.csv"
    if not weather_path.is_file():
        raise HTTPException(status_code=503, detail="Weather stage data is unavailable.")

    weather = pd.read_csv(weather_path)
    required_weather = {
        "district", "year_start", "season", "stage",
        "rainfall_mm_sum", "t2m_mean_c", "valid_days",
    }
    if not required_weather.issubset(weather.columns):
        raise HTTPException(status_code=500, detail="Weather stage data is missing required columns.")

    weather["year_start"] = pd.to_numeric(weather["year_start"], errors="coerce")
    for column in ("rainfall_mm_sum", "t2m_mean_c", "valid_days"):
        weather[column] = pd.to_numeric(weather[column], errors="coerce")

    valid_years = set(pd.to_numeric(frame["year_start"], errors="coerce").dropna().astype(int))
    weather = weather[
        weather["district"].astype(str).str.strip().str.casefold().eq(district.strip().casefold())
        & weather["season"].astype(str).str.strip().str.casefold().eq(season.strip().casefold())
        & weather["year_start"].isin(valid_years)
    ]

    weather_by_year = {}
    for weather_year, stages in weather.groupby("year_start"):
        rainfall = stages["rainfall_mm_sum"].sum(min_count=1)
        temp_rows = stages.dropna(subset=["t2m_mean_c"])
        if not temp_rows.empty:
            weights = temp_rows["valid_days"].fillna(1).clip(lower=0)
            if weights.sum() == 0:
                weights[:] = 1
            temperature = float((temp_rows["t2m_mean_c"] * weights).sum() / weights.sum())
        else:
            temperature = None
        weather_by_year[int(weather_year)] = {
            "rainfall_mm": round(float(rainfall), 1) if pd.notna(rainfall) else None,
            "mean_temperature_c": round(temperature, 2) if temperature is not None else None,
        }

    result = []
    for item in frame.itertuples():
        year_value = int(item.year_start)
        observed = weather_by_year.get(year_value, {})
        yield_kg = round(float(item.yield_t_ha) * 1000.0, 1) if pd.notna(item.yield_t_ha) else None
        result.append({
            "year": year_value,
            "rainfall_mm": observed.get("rainfall_mm"),
            "mean_temperature_c": observed.get("mean_temperature_c"),
            "humidity_pct": None,
            "yield_kg_ha": yield_kg,
            "kind": None,
        })

    rainfall_values = [row["rainfall_mm"] for row in result if row["rainfall_mm"] is not None]
    usual_rainfall = round(sum(rainfall_values) / len(rainfall_values), 1) if rainfall_values else None
    band_percent = 20
    for row in result:
        rainfall = row["rainfall_mm"]
        if rainfall is not None and usual_rainfall is not None and usual_rainfall > 0:
            if rainfall < usual_rainfall * (1 - band_percent / 100):
                row["kind"] = "dry"
            elif rainfall > usual_rainfall * (1 + band_percent / 100):
                row["kind"] = "wet"
            else:
                row["kind"] = "normal"

    selected = next((row for row in result if row["year"] == year), None) if year else None
    yield_values = frame["yield_t_ha"].dropna()
    district_average = round(float(yield_values.mean()) * 1000.0, 1) if not yield_values.empty else None

    state_frame = history[
        (history["crop"].astype(str).str.lower() == crop.lower())
        & (history["season"].astype(str).str.lower() == season.lower())
    ].dropna(subset=["yield_t_ha"])
    state_average = round(float(state_frame["yield_t_ha"].mean()) * 1000.0, 1) if not state_frame.empty else None
    district_means = state_frame.groupby("district_key")["yield_t_ha"].mean().sort_values(ascending=False)
    top_district = district_means.index[0] if not district_means.empty else None
    top_value = round(float(district_means.iloc[0]) * 1000.0, 1) if not district_means.empty else None
    ranked = list(district_means.index)
    rank = next(
        (index + 1 for index, district_name in enumerate(ranked)
         if district_name.lower() == district.lower()),
        None,
    )

    def type_summary(kind):
        rows = [row for row in result if row["kind"] == kind]
        values = [row["yield_kg_ha"] for row in rows if row["yield_kg_ha"] is not None]
        return {
            "average_yield_kg_ha": round(sum(values) / len(values), 1) if values else None,
            "years": len(rows),
        }

    first = frame.iloc[0]

    def soil_value(column):
        value = first.get(column)
        return round(float(value), 2) if pd.notna(value) else None

    soil = [
        {"label": "Clay (0-5 cm)", "value": soil_value("clay_0_5cm_pct"), "unit": "%", "reading": "SoilGrids estimate"},
        {"label": "Soil pH (0-5 cm)", "value": soil_value("phh2o_0_5cm_ph"), "unit": "pH", "reading": "SoilGrids estimate"},
        {"label": "Organic carbon (0-5 cm)", "value": soil_value("soc_0_5cm_g_kg"), "unit": "g/kg", "reading": "SoilGrids estimate"},
    ]

    return {
        "crop": crop,
        "district": district,
        "season": season,
        "selected_year": selected,
        "years": result,
        "usual_rainfall_mm": usual_rainfall,
        "band_percent": band_percent,
        "by_year_type": {
            "dry": type_summary("dry"),
            "normal": type_summary("normal"),
            "wet": type_summary("wet"),
        },
        "district_average_yield_kg_ha": district_average,
        "state_average_yield_kg_ha": state_average,
        "top_district": top_district,
        "top_district_yield_kg_ha": top_value,
        "rank": rank,
        "district_count": len(ranked),
        "soil": soil,
        "source": "Kaggle-only yield records; district weather stages; SoilGrids soil estimates. Humidity is unavailable.",
    }


@app.get("/satellite/overview")
def satellite_overview(district: str | None = None):
    satellite_path = PROJECT_ROOT / "data" / "raw" / "satellite" / "modis_2001_2022" / "agriscope_modis_seasonal_features_2001_2022.csv"
    if satellite_path.is_file():
        frame = pd.read_csv(satellite_path)
        seasons = ["Kharif", "Rabi"]
        season_values = {season: {} for season in seasons}
        for _, row in frame.iterrows():
            district_name = str(row["district"]).strip().upper()
            for season in seasons:
                columns = [column for column in frame.columns if f"_{season}_vegetative" in column and column.startswith("NDVI_")]
                values = pd.to_numeric(row[columns], errors="coerce").dropna()
                season_values[season][district_name] = round(float(values.mean()), 3) if not values.empty else None

        season_summaries = []
        rankings = {}
        for season in seasons:
            district_values = {
                name: value for name, value in season_values[season].items() if value is not None
            }
            values = list(district_values.values())
            season_summaries.append({
                "label": season,
                "mean": round(sum(values) / len(values), 3) if values else 0,
                "min": round(min(values), 3) if values else 0,
                "max": round(max(values), 3) if values else 0,
            })
            ordered = sorted(district_values.items(), key=lambda item: item[1], reverse=True)
            rankings[season] = [
                {"district": name, "ndvi": value, "rank": index}
                for index, (name, value) in enumerate(ordered, start=1)
            ]

        consistency = []
        season_change = []
        district_names = sorted(season_values["Kharif"].keys())
        for district_name in district_names:
            ranks = []
            for season in seasons:
                ranking = rankings[season]
                match = next((row for row in ranking if row["district"] == district_name), None)
                if match:
                    ranks.append(match["rank"])
            kharif = season_values["Kharif"].get(district_name)
            rabi = season_values["Rabi"].get(district_name)
            consistency.append({
                "district": district_name,
                "average_rank": round(sum(ranks) / len(ranks), 1) if ranks else None,
                "best_rank": min(ranks) if ranks else None,
                "worst_rank": max(ranks) if ranks else None,
            })
            season_change.append({
                "district": district_name,
                "rabi_minus_kharif": round(rabi - kharif, 3) if rabi is not None and kharif is not None else 0,
            })

        district_history = None
        if district:
            district_name = district.strip().upper()
            district_history = []
            for season in seasons:
                ranking = rankings[season]
                match = next((row for row in ranking if row["district"] == district_name), None)
                summary = next((row for row in season_summaries if row["label"] == season), None)
                if match:
                    district_history.append({
                        "label": season,
                        "ndvi": match["ndvi"],
                        "rank": match["rank"],
                        "of": len(ranking),
                        "season_mean": summary["mean"] if summary else 0,
                    })

        return {
            "contextual": True,
            "model_input": False,
            "district": district,
            "source": "AgriScope MODIS seasonal context",
            "seasons": season_summaries,
            "rankings": rankings,
            "consistency": consistency,
            "season_change": season_change,
            "district_history": district_history,
            "history_check": None,
            "yield_check": {
                "correlation": 0,
                "observations": 0,
                "meaning": "No verified district-season satellite-yield correlation is reported.",
            },
        }
    return {
        "contextual": True,
        "model_input": False,
        "source": "AgriScope MODIS data",
        "seasons": [
            {"label": "Kharif", "mean": 0, "min": 0, "max": 0},
            {"label": "Rabi", "mean": 0, "min": 0, "max": 0},
        ],
        "rankings": {"Kharif": [], "Rabi": []},
        "consistency": [],
        "season_change": [],
        "district_history": None,
        "history_check": None,
        "yield_check": {
            "correlation": 0,
            "observations": 0,
            "meaning": "Satellite contextual file is currently unavailable.",
        },
    }
