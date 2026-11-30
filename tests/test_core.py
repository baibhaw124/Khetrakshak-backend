import io
from PIL import Image
from fastapi.testclient import TestClient

from app.main import app
from ml.inference.risk_assessment import assess_risk
from ml.inference.treatment_engine import get_treatment

client = TestClient(app)


# 1. Crop-specific treatment lookup (BUG-01)
def test_crop_specific_treatment_lookup():
    tomato = get_treatment("Tomato", "Early_blight")
    potato = get_treatment("Potato", "Early_blight")
    assert tomato["severity"] == "Medium"
    assert potato["severity"] == "Medium"
    assert tomato["symptoms"] != potato["symptoms"]


def test_healthy_returns_low_severity():
    res = get_treatment("Tomato", "healthy")
    assert res["severity"] == "Low"


def test_unknown_disease_returns_safe_fallback():
    res = get_treatment("UnknownCrop", "FakeDisease")
    assert res["severity"] == "Unknown"


# 2. Confidence decoupled from agricultural risk (BUG-02 & BUG-03)
def test_risk_decoupled_from_confidence():
    high_conf_medium_sev = assess_risk(98.0, "Early_blight", severity="Medium", weather=None)
    assert high_conf_medium_sev["risk_level"] == "Medium"
    assert high_conf_medium_sev["weather_applied"] is False

    low_conf_high_sev = assess_risk(55.0, "Late_blight", severity="High", weather=None)
    assert low_conf_high_sev["risk_level"] == "High"
    assert low_conf_high_sev["uncertainty_flag"] is True


def test_weather_modifier_applied_only_when_provided():
    base = assess_risk(90.0, "Early_blight", severity="Medium", weather=None)
    wet = assess_risk(
        90.0,
        "Early_blight",
        severity="Medium",
        weather={"temperature": 26, "humidity": 90, "rain": 12},
    )
    assert wet["weather_applied"] is True
    assert wet["risk_score"] > base["risk_score"]


# 3. Upload security & health checks
def test_health_and_readiness_endpoints():
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200


def test_reject_corrupted_image_upload():
    files = {"file": ("fake.jpg", b"not-a-real-image", "image/jpeg")}
    res = client.post("/disease/analyze", files=files)
    assert res.status_code == 400


def test_reject_unsupported_extension():
    files = {"file": ("malware.exe", b"MZ...", "application/octet-stream")}
    res = client.post("/disease/analyze", files=files)
    assert res.status_code == 400


def test_protected_routes_require_auth():
    assert client.get("/auth/me").status_code in (401, 403)
    assert client.get("/dashboard/summary").status_code in (401, 403)
    assert client.get("/fields").status_code in (401, 403)