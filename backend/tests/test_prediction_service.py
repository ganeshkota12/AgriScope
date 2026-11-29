import sys
from pathlib import Path

sys.path.insert(0, str(Path(r"C:\AgriScope\backend")))

from prediction_service import PredictionService, PredictionValidationError


def test_selected_artifacts_load_and_feature_order_matches():
    service = PredictionService()
    assert service.models["rice"]["config"]["feature_order"] == ["yield_lag1", "yield_lag2", "yield_roll3"]
    assert service.models["dry chillies"]["config"]["feature_order"] == ["yield_lag1", "yield_lag2", "yield_roll3"]


def test_year_before_test_window_is_rejected():
    service = PredictionService()
    try:
        service.predict("Anantapuram", "Rice", "Kharif", 2010)
        assert False, "A year before the test window should be rejected"
    except PredictionValidationError as exc:
        assert "2011-2014" in str(exc)


def test_rice_uses_saved_statewide_ridge_and_serves_only_mask_districts():
    service = PredictionService()
    result = service.predict(
        "Guntur",
        "Rice",
        "Kharif",
        2014,
    )
    assert result["predicted_yield_t_ha"] >= 0
    assert result["feature_order"] == ["yield_lag1", "yield_lag2", "yield_roll3"]
    assert result["training_through_year"] is None
    assert result["prediction_type"] == "saved_statewide_ridge_artifact"
    assert result["training_district_count"] == 13
    assert result["backtest_metrics"]["r2"] == 0.752
    assert result["backtest_metrics_scope"].startswith("Statewide Rice test")
    assert service.options("Rice")["districts"] == ["East Godavari", "Guntur", "Krishna", "Kurnool"]


def test_saved_rice_artifact_predicts_for_all_four_available_districts():
    service = PredictionService()
    expected = ["East Godavari", "Guntur", "Krishna", "Kurnool"]
    assert service.options("Rice")["districts"] == expected
    for district in expected:
        result = service.predict(district, "Rice", "Kharif", 2014)
        assert result["prediction_type"] == "saved_statewide_ridge_artifact"
        assert result["predicted_yield_t_ha"] >= 0


def test_invalid_crop_is_rejected():
    service = PredictionService()
    try:
        service.predict("Anantapuram", "Wheat", "Kharif", 2014)
        assert False, "Invalid crop should be rejected"
    except PredictionValidationError as exc:
        assert "Crop must be" in str(exc)


def test_dry_chillies_supplied_lags_make_prediction():
    service = PredictionService()
    result = service.predict(
        "Anantapuram",
        "Dry chillies",
        "Rabi",
        2014,
        supplied_lags={"yield_lag1": 2.4, "yield_lag2": 2.2, "yield_roll3": 2.3},
    )
    assert result["crop"] == "Dry chillies"
    assert result["predicted_yield_t_ha"] >= 0
