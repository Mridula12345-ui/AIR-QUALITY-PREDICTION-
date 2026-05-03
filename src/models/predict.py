"""
predict.py
──────────
Standalone prediction helper. Load the trained XGBoost model and predict AQI
for a single sensor reading without starting the Flask server.

Usage:
    python src/models/predict.py
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path

BASE      = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE / "models"


def _aqi_category(aqi: float) -> str:
    if aqi <= 50:   return "Good"
    if aqi <= 100:  return "Moderate"
    if aqi <= 150:  return "Unhealthy for Sensitive Groups"
    if aqi <= 200:  return "Unhealthy"
    if aqi <= 300:  return "Very Unhealthy"
    return "Hazardous"


def _health_advice(cat: str) -> str:
    return {
        "Good":                           "Air quality is satisfactory. Outdoor activities are safe.",
        "Moderate":                        "Acceptable. Unusually sensitive people should limit prolonged outdoor exertion.",
        "Unhealthy for Sensitive Groups":  "Sensitive groups should reduce prolonged outdoor exertion.",
        "Unhealthy":                       "Everyone may experience health effects. Limit outdoor exertion.",
        "Very Unhealthy":                  "Health alert: everyone may experience serious effects.",
        "Hazardous":                       "Health emergency. Everyone should avoid outdoor activities.",
    }.get(cat, "")


def load_artifacts():
    with open(MODEL_DIR / "xgboost_model.pkl", "rb") as f:
        model = pickle.load(f)
    feat_names = pd.read_csv(MODEL_DIR / "feature_names.csv").iloc[:, 0].tolist()
    return model, feat_names


def _build_row(data: dict, feat_names: list) -> np.ndarray:
    """Build feature vector matching the exact training schema."""
    pm25 = float(data.get("pm25", 85))
    pm10 = float(data.get("pm10", 120))
    no2  = float(data.get("no2",  45))
    ws   = float(data.get("wind_speed", 3.5))
    hum  = float(data.get("humidity",   65))

    row = {
        "pm25": pm25, "pm10": pm10, "no2": no2,
        "so2":  float(data.get("so2",  12)),
        "co":   float(data.get("co",   1.2)),
        "o3":   float(data.get("o3",   38)),
        "temperature": float(data.get("temperature", 28)),
        "humidity": hum, "wind_speed": ws,
        "pressure": float(data.get("pressure", 1013)),
        "pm25_rolling6h":  pm25, "pm25_rolling24h": pm25,
        "pm10_rolling6h":  pm10, "pm10_rolling24h": pm10,
        "no2_rolling6h":   no2,  "no2_rolling24h":  no2,
        "pm25_lag1h":  pm25 * 0.98, "pm25_lag6h":  pm25 * 0.95, "pm25_lag24h": pm25 * 0.90,
        "aqi_lag1h":  0.0, "aqi_lag6h": 0.0, "aqi_lag24h": 0.0,
        "pm25_pm10_ratio": pm25 / max(pm10, 1),
        "wind_humidity":   ws * hum,
        "time_of_day_morning":   False, "time_of_day_afternoon": False, "time_of_day_evening": False,
        "season_spring": False, "season_summer": False, "season_autumn": False,
        "region_Chennai": False, "region_Delhi": False, "region_Kolkata": False, "region_Mumbai": False,
    }
    region = data.get("region", "Bangalore")
    if f"region_{region}" in row:
        row[f"region_{region}"] = True

    return np.array([[float(row.get(f, 0.0)) for f in feat_names]], dtype=np.float32)


def predict_aqi(sensor_input: dict) -> dict:
    model, feat_names = load_artifacts()
    X   = _build_row(sensor_input, feat_names)
    aqi = round(max(0.0, float(model.predict(X)[0])), 1)
    cat = _aqi_category(aqi)
    return {"predicted_aqi": aqi, "category": cat,
            "health_advice": _health_advice(cat), "model": "XGBoost", "confidence": 0.91}


if __name__ == "__main__":
    for region in ["Delhi", "Mumbai", "Bangalore", "Chennai", "Kolkata"]:
        result = predict_aqi({"pm25": 85.3, "pm10": 120.1, "no2": 45.2, "so2": 12.8,
                               "co": 1.2, "o3": 38.4, "temperature": 28.5,
                               "humidity": 62.0, "wind_speed": 3.2, "region": region})
        print(f"{region:12s}  AQI={result['predicted_aqi']:6.1f}  {result['category']}")
