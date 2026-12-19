import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(r"C:\AgriScope\backend")))

import main


def test_stress_radar_uses_measured_soil_and_rejects_unknown_district():
    result = main.stress_radar("Guntur", "Rice", "Kharif")
    assert len(result["radar"]) == 3
    assert "district-level" in result["basis"].casefold()
    assert result["radar"][0]["level"] == "29.7%"

    with pytest.raises(HTTPException) as error:
        main.stress_radar("NotARealDistrict", "Rice", "Kharif")
    assert error.value.status_code == 422


def test_what_if_uses_observed_analogs_and_rejects_invalid_selections():
    result = main.what_if_planner(main.WhatIfScenarioRequest(
        district="Guntur",
        crop="Rice",
        season="Kharif",
        rain_condition="dry",
        temp_condition="hot",
    ))
    assert result["analog_year_count"] == 5
    assert result["analog_range_low_kg_ha"] <= result["analog_average_yield_kg_ha"]
    assert result["analog_average_yield_kg_ha"] <= result["analog_range_high_kg_ha"]
    assert "note" in result
    assert "expected_yield_kg_ha" not in result

    with pytest.raises(HTTPException) as error:
        main.what_if_planner(main.WhatIfScenarioRequest(
            district="NotARealDistrict",
            crop="Rice",
            season="Kharif",
            rain_condition="unexpected",
            temp_condition="hot",
        ))
    assert error.value.status_code == 422


def test_insights_fallback_uses_observations_without_causal_or_dose_claims(monkeypatch):
    def ai_unavailable(*args, **kwargs):
        raise HTTPException(status_code=503, detail="test outage")

    monkeypatch.setattr(main, "generate_grok_answer", ai_unavailable)
    result = main.dashboard_insights(main.ComparisonInsightsRequest(
        district_a="East Godavari",
        district_b="Krishna",
        crop="Rice",
        season="Kharif",
        year=2007,
    ))
    assert len(result["insights"]) == 4
    assert len(result["suggestions"]) == 4
    assert len({item["detail"] for item in result["insights"]}) == 4
    text = " ".join(item["detail"] for item in result["insights"] + result["suggestions"]).casefold()
    assert "3,617" in text
    assert "boosted" not in text
    assert "directly affecting" not in text
    assert "tonnes" not in text
    assert "urea" not in text


def test_insights_reject_ai_causal_claims_and_unprovided_rates(monkeypatch):
    bad_answer = {
        "insights": [
            {"heading": "Rain", "detail": "Rain boosted yield by 999 kg/ha."},
            {"heading": "Soil", "detail": "Soil reading was 25."},
            {"heading": "Yield", "detail": "Yield was strong."},
            {"heading": "Greenness", "detail": "Greenness differed."},
        ],
        "suggestions": [
            {"heading": "Fertilizer", "detail": "Apply urea at 5 tonnes/ha."},
            {"heading": "Water", "detail": "Check the field moisture."},
            {"heading": "Drainage", "detail": "Check the drains."},
            {"heading": "Pests", "detail": "Scout plants before spraying."},
        ],
    }
    monkeypatch.setattr(main, "generate_grok_answer", lambda *args, **kwargs: __import__("json").dumps(bad_answer))
    result = main.dashboard_insights(main.ComparisonInsightsRequest(
        district_a="East Godavari",
        district_b="Krishna",
        crop="Rice",
        season="Kharif",
        year=2007,
    ))
    text = " ".join(item["detail"] for item in result["insights"] + result["suggestions"]).casefold()
    assert "3,617" in text
    assert "999" not in text
    assert "urea" not in text
