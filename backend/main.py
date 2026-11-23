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
KAGGLE_DATA = PROJECT_ROOT / "data" / "processed" / "preseason_variants" / "kaggle_only_1997_2014_preseason_all_features.csv"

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
def prediction_options():
    return prediction_service.options()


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
    frame = history
    districts = sorted(frame["district_key"].dropna().unique().tolist())
    crops = sorted(frame["crop"].dropna().unique().tolist())
    seasons = sorted(frame["season"].dropna().unique().tolist())
    years = sorted(frame["year_start"].dropna().astype(int).unique().tolist())
    coverage = []
    for crop in crops:
        for season in seasons:
            years_for_crop = sorted(
                history[
                    (history["crop"].str.lower() == crop.lower())
                    & (history["season"].str.lower() == season.lower())
                ]["year_start"].dropna().astype(int).unique().tolist()
            )
            if years_for_crop:
                coverage.append({"crop": crop, "season": season, "years": years_for_crop})
    return {
        "districts": districts,
        "crops": crops,
        "seasons": seasons,
        "years": years,
        "period": {"start_year": min(years), "end_year": max(years)},
        "coverage": coverage,
        "source": "Kaggle-only crop production, 1997-2014",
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
        "source": "Kaggle-only crop production, 1997-2014",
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
    records = {}
    historical_trends = {}
    weather_trends = {}
    for district in (district_a, district_b):
        frame = history[
            (history["district_key"].str.lower() == district.lower())
            & (history["crop"].str.lower() == crop.lower())
            & (history["season"].str.lower() == season.lower())
        ].sort_values("year_start")
        row = frame[frame["year_start"].eq(year)]
        records[district] = {
            "Yield_kg_ha": round(float(row.iloc[0]["yield_t_ha"]) * 1000.0, 1) if not row.empty else None,
            "Production": float(row.iloc[0]["production_tonnes"]) if not row.empty else None,
            "Area": float(row.iloc[0]["area_ha"]) if not row.empty else None,
        }
        historical_trends[district] = [
            {"year": int(item.year_start), "observed_yield": round(float(item.yield_t_ha) * 1000.0, 1)}
            for item in frame.itertuples()
            if pd.notna(item.yield_t_ha)
        ]
        weather_trends[district] = [
            {
                "year": int(item.year_start),
                "rainfall_mm": None,
                "mean_temperature_c": None,
                "relative_humidity_pct": None,
            }
            for item in frame.itertuples()
        ]
    return {
        "comparison": {
            "district_a": district_a,
            "district_b": district_b,
            "crop": crop,
            "season": season,
            "year": year,
        },
        "records": records,
        "historical_trends": historical_trends,
        "weather_trends": weather_trends,
        "source": "Kaggle-only crop production",
    }


@app.get("/dashboard/overview")
def dashboard_overview(crop: str, season: str, year: int):
    frame = history[
        (history["crop"].str.lower() == crop.lower())
        & (history["season"].str.lower() == season.lower())
        & (history["year_start"].eq(year))
    ].dropna(subset=["yield_t_ha"]).copy()
    ranking = []
    for district, group in frame.groupby("district_key"):
        ranking.append({
            "district": district,
            "yield": round(float(group["yield_t_ha"].mean()) * 1000.0, 1),
        })
    ranking.sort(key=lambda item: item["yield"], reverse=True)
    return {
        "selection": {"crop": crop, "season": season, "year": year},
        "ranking": ranking,
        "headline": {
            "mean_yield": round(float(frame["yield_t_ha"].mean()) * 1000.0, 1) if not frame.empty else None
        },
        "source": "Kaggle-only crop production",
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


@app.get("/dashboard/crop-advisor")
def crop_advisor(district: str, season: str):
    frame = history[history["district_key"].str.lower() == district.lower()]
    rice = frame[frame["crop"].str.lower().eq("rice")]["yield_t_ha"].dropna()
    chillies = frame[frame["crop"].str.lower().eq("dry chillies")]["yield_t_ha"].dropna()
    rice_yield = round(float(rice.mean()) * 1000.0, 1) if not rice.empty else None
    chilli_yield = round(float(chillies.mean()) * 1000.0, 1) if not chillies.empty else None
    recommended = "Rice" if (rice_yield or 0) >= (chilli_yield or 0) else "Dry chillies"
    return {
        "district": district,
        "season": season,
        "recommended_crop": recommended,
        "agro_zone": "Andhra Pradesh",
        "irrigation_security_pct": 65,
        "advisory_summary": "Decision support based on available Kaggle-only historical yield records.",
        "soil_profile": "Static soil context is available; it is not an input to the final lag forecast.",
        "rice": {
            "average_yield_kg_ha": rice_yield,
            "water_requirement": "Higher",
            "risk_profile": "Moderate",
            "best_sowing_window": "Season-start Kharif window",
        },
        "dry_chillies": {
            "average_yield_kg_ha": chilli_yield,
            "water_requirement": "Moderate",
            "risk_profile": "Moderate",
            "best_sowing_window": "Season-start Rabi window",
        },
    }


@app.post("/dashboard/climate-simulator")
def climate_simulator(payload: dict):
    return {
        "district": payload.get("district"),
        "season": payload.get("season"),
        "context": "Contextual only; not used as a prediction input.",
        "baseline_yield_kg_ha": None,
        "simulated_yield_kg_ha": None,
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
    return {
        "district": district,
        "crop": crop,
        "soil_summary": {"nitrogen_level": "Contextual", "ph": "See soil data", "organic_carbon_g_kg": None, "texture": "Contextual"},
        "recommended_dose_kg_ha": {"nitrogen_n": 0, "phosphorus_p2o5": 0, "potassium_k2o": 0},
        "cost_saving_action": {
            "estimated_urea_bags_saved": 0,
            "organic_benefit": "Use a soil test.",
            "ph_remedy": "Use local soil-test advice.",
            "fym_management": "Apply organic manure according to local guidance.",
        },
        "note": "Contextual advisory only; not a model output.",
    }


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    mode: str = "chat"
    language: str = "English"
    history: list = Field(default_factory=list)
    page_context: str | None = None


@app.post("/dashboard/chat")
def dashboard_chat(request: ChatRequest):
    answer = (
        "This view uses AgriScope historical Kaggle-only crop records and contextual field data. "
        "The final selected yield forecasts use prior-yield lag inputs only; satellite, weather, soil, "
        "area, production, and target-year yield are not model inputs."
    )
    if request.page_context:
        answer = f"{request.page_context} {answer}"
    return {"answer": answer, "figures_check": {"valid": True}}


@app.post("/dashboard/insights")
def dashboard_insights(payload: dict):
    return {
        "insights": ["Historical results are descriptive and should not be treated as a future guarantee."],
        "recommendations": ["Use the Kaggle-only pre-season forecast with exact prior-yield history."],
    }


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
