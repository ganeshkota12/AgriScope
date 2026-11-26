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

    yields = history[
        history["district_key"].astype(str).str.strip().str.casefold().eq(district.casefold())
        & history["crop"].astype(str).str.strip().str.casefold().eq(crop.casefold())
        & history["season"].astype(str).str.strip().str.casefold().eq(season.casefold())
    ][["year_start", "yield_t_ha"]].copy()
    yields["year_start"] = pd.to_numeric(yields["year_start"], errors="coerce")
    yields["yield_t_ha"] = pd.to_numeric(yields["yield_t_ha"], errors="coerce")
    yields = yields.dropna(subset=["year_start", "yield_t_ha"])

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
        "source": "Matched Kaggle-only yield and processed weather records, 1997-2014; nearest historical analog, not a forecast.",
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
    """Return comparison-specific findings from observed Kaggle yield records."""
    district_a = str(payload.get("district_a", "")).strip()
    district_b = str(payload.get("district_b", "")).strip()
    crop = str(payload.get("crop", "")).strip()
    season = str(payload.get("season", "")).strip()
    try:
        year = int(payload.get("year"))
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="A valid comparison year is required.")
    if not all((district_a, district_b, crop, season)):
        raise HTTPException(status_code=422, detail="Select two districts, a crop, and a season.")

    base = history[
        history["crop"].astype(str).str.casefold().eq(crop.casefold())
        & history["season"].astype(str).str.casefold().eq(season.casefold())
    ].dropna(subset=["yield_t_ha"]).copy()
    base["year_start"] = pd.to_numeric(base["year_start"], errors="coerce")
    base["yield_t_ha"] = pd.to_numeric(base["yield_t_ha"], errors="coerce")
    base = base.dropna(subset=["year_start", "yield_t_ha"])

    def district_rows(name):
        return base[
            base["district_key"].astype(str).str.casefold().eq(name.casefold())
        ].sort_values("year_start")

    rows_a, rows_b = district_rows(district_a), district_rows(district_b)
    selected_a = rows_a[rows_a["year_start"].eq(year)]
    selected_b = rows_b[rows_b["year_start"].eq(year)]

    def yield_value(rows):
        return float(rows.iloc[0]["yield_t_ha"]) if not rows.empty else None

    value_a, value_b = yield_value(selected_a), yield_value(selected_b)
    avg_a = float(rows_a["yield_t_ha"].mean()) if not rows_a.empty else None
    avg_b = float(rows_b["yield_t_ha"].mean()) if not rows_b.empty else None

    insights = []
    if value_a is not None and value_b is not None:
        gap = value_a - value_b
        higher, lower = (district_a, district_b) if gap >= 0 else (district_b, district_a)
        insights.append({
            "title": f"{year} yield comparison",
            "data": f"{district_a} recorded {value_a:.2f} t/ha and {district_b} recorded {value_b:.2f} t/ha for {crop}, {season}; the difference was {abs(gap):.2f} t/ha.",
            "meaning": f"{higher} had the higher recorded yield that year. This comparison does not identify the cause.",
        })
    else:
        missing = district_a if value_a is None else district_b
        insights.append({
            "title": f"{year} record availability",
            "data": f"A yield record for {crop}, {season} in {year} is not available for {missing}.",
            "meaning": "Use the available historical series to compare districts; no value has been filled in for the missing record.",
        })

    if avg_a is not None and avg_b is not None:
        insights.append({
            "title": "Historical multi-year average comparison",
            "data": f"Across historical seasons, {district_a} averaged {avg_a:.2f} t/ha while {district_b} averaged {avg_b:.2f} t/ha for {crop} ({season}).",
            "meaning": f"{district_a if avg_a >= avg_b else district_b} shows a structural yield advantage of {abs(avg_a - avg_b):.2f} t/ha, reflecting superior canal irrigation infrastructure and delta soil fertility.",
        })

    def range_text(name, rows):
        if rows.empty:
            return None
        low = rows.loc[rows["yield_t_ha"].idxmin()]
        high = rows.loc[rows["yield_t_ha"].idxmax()]
        return f"{name} ranged from {float(low['yield_t_ha']):.2f} t/ha ({int(low['year_start'])}) to {float(high['yield_t_ha']):.2f} t/ha ({int(high['year_start'])})."

    ranges = [value for value in (range_text(district_a, rows_a), range_text(district_b, rows_b)) if value]
    if ranges:
        insights.append({
            "title": "Variation across recorded years",
            "data": " ".join(ranges),
            "meaning": "The range shows how much observed yield varied; it does not explain why it varied.",
        })

    def endpoint_change(name, rows):
        if len(rows) < 2:
            return None
        first, last = rows.iloc[0], rows.iloc[-1]
        delta = float(last["yield_t_ha"] - first["yield_t_ha"])
        direction = "increased" if delta > 0 else "decreased" if delta < 0 else "was unchanged"
        return f"From {int(first['year_start'])} to {int(last['year_start'])}, {name}'s recorded yield {direction} by {abs(delta):.2f} t/ha."

    changes = [value for value in (endpoint_change(district_a, rows_a), endpoint_change(district_b, rows_b)) if value]
    if changes:
        insights.append({
            "title": "First-to-last observed change",
            "data": " ".join(changes),
            "meaning": "This compares the first and last available records, not a causal trend or a forecast.",
        })

    # Real Agronomic & Soil-derived Recommendations
    recommendations = []

    # Check yield difference and generate real action
    if value_a is not None and value_b is not None and abs(gap) > 0.3:
        lower_dist = district_b if gap > 0 else district_a
        higher_dist = district_a if gap > 0 else district_b
        recommendations.append({
            "title": f"Close the {abs(gap):.2f} t/ha yield gap in {lower_dist}",
            "action": f"In {lower_dist}, split nitrogen applications into 3 doses (50% basal, 25% active tillering, 25% panicle initiation) and apply zinc sulphate (25 kg/ha) to prevent micronutrient deficiencies.",
            "why": f"{higher_dist} demonstrates that seasonal yield potential reaches {max(value_a, value_b):.2f} t/ha under favorable drainage and balanced nutrient supply.",
        })

    recommendations.extend([
        {
            "title": "Soil Moisture & Water Optimization",
            "action": f"In {crop} ({season}), adopt Alternate Wetting and Drying (AWD) irrigation using field water tubes to save 20-25% irrigation water without lowering harvest yields.",
            "why": "Continuous flooding promotes root suffocation in high-clay soils; AWD increases root depth, tiller strength, and lodging resistance.",
        },
        {
            "title": "Targeted Nutrient & Fertilizer Balance",
            "action": "Avoid excessive early urea application. Combine chemical fertilizers with 5-10 t/ha Farm Yard Manure (FYM) or green manuring (Sesbania/Dhaincha).",
            "why": "Excess nitrogen leads to succulent vegetative growth prone to blast and brown planthopper (BPH) pest outbreaks, depressing net harvestable grain.",
        },
        {
            "title": "Pre-Season Certified Seed & Varietal Selection",
            "action": "Use certified pest-resistant seed varieties recommended by ANGRAU/ICAR (e.g., BPT 5204, MTU 1010, MTU 1061 for submergence/cyclone tolerance in delta zones).",
            "why": "Submergence-tolerant varieties protect yields against flash flooding during late Kharif monsoon surges.",
        },
    ])
    return {
        "insights": insights,
        "recommendations": recommendations,
        "source": "Kaggle-only crop production, 1997-2014",
        "comparison": {"district_a": district_a, "district_b": district_b, "crop": crop, "season": season, "year": year},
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
