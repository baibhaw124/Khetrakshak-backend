# ============================================================
# KHETRAKSHAK AI
# WEATHER-AWARE RISK ASSESSMENT (DECOUPLED FROM CONFIDENCE)
# ============================================================

SEVERITY_BASE_SCORE = {
    "high": 75,
    "medium": 50,
    "low": 25,
    "unknown": 45,
}


def assess_risk(
    confidence: float,
    disease: str,
    severity: str = "Medium",
    weather: dict | None = None,
) -> dict:
    confidence = round(float(confidence), 2)
    normalized_disease = str(disease or "").strip().lower()
    normalized_severity = str(severity or "Unknown").strip().lower()

    # 1. Healthy crop
    if normalized_disease in {"healthy", "healthy leaf", "healthy plant"}:
        return {
            "risk": "Low",
            "risk_level": "Low",
            "risk_score": 10,
            "disease_severity": "Low",
            "prediction_confidence": confidence,
            "weather_applied": False,
            "weather_adjustment": 0,
            "uncertainty_flag": confidence < 70,
            "message": "The leaf appears healthy. Continue routine monitoring.",
        }

    # 2. Base agricultural risk driven by disease severity (NOT model confidence)
    base_score = SEVERITY_BASE_SCORE.get(normalized_severity, 45)
    uncertainty_flag = confidence < 70

    # 3. Weather modifiers (applied only if valid weather inputs are provided)
    weather_adjustment = 0
    weather_applied = False

    if isinstance(weather, dict):
        temperature = weather.get("temperature")
        humidity = weather.get("humidity")
        rain = weather.get("rain")
        precipitation = weather.get("precipitation")

        if humidity is not None:
            weather_applied = True
            humidity = float(humidity)
            if humidity >= 85:
                weather_adjustment += 12
            elif humidity >= 70:
                weather_adjustment += 6

        rain_val = rain if rain is not None else precipitation
        if rain_val is not None:
            weather_applied = True
            rain_val = float(rain_val)
            if rain_val > 5:
                weather_adjustment += 10
            elif rain_val > 0:
                weather_adjustment += 5

        if temperature is not None:
            weather_applied = True
            temperature = float(temperature)
            if 20 <= temperature <= 30:
                weather_adjustment += 5

    risk_score = min(base_score + weather_adjustment, 100)

    # 4. Final risk level and honest messaging
    if risk_score >= 75:
        risk_level = "High"
        base_msg = "High agricultural risk based on disease severity."
    elif risk_score >= 45:
        risk_level = "Medium"
        base_msg = "Moderate agricultural risk based on disease severity."
    else:
        risk_level = "Low"
        base_msg = "Low agricultural risk detected."

    if weather_applied and weather_adjustment > 0:
        base_msg += " Local weather conditions may increase disease spread."
    if uncertainty_flag:
        base_msg += " Model confidence is low—retake a clearer photo or consult an expert."

    return {
        "risk": risk_level,
        "risk_level": risk_level,
        "risk_score": risk_score,
        "disease_severity": severity,
        "prediction_confidence": confidence,
        "weather_applied": weather_applied,
        "weather_adjustment": weather_adjustment,
        "uncertainty_flag": uncertainty_flag,
        "message": base_msg,
    }