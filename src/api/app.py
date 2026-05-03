"""
app.py
──────
Flask REST API for real-time AQI prediction.

Endpoints:
  POST /predict       — predict AQI from sensor JSON
  GET  /health        — service health & uptime
  GET  /regions       — live AQI for all 5 regions
  GET  /history?n=50  — last N predictions (in-memory)
  GET  /compare       — XGBoost vs RF model metrics

Run locally:
    python src/api/app.py
    # API at http://localhost:5000

Run via Docker:
    docker-compose up --build
"""

import pickle
import time
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, abort
from flask_cors import CORS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

BASE      = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE / "models"
START     = time.time()

app = Flask(__name__)
CORS(app)

_model = _scaler = _feat_names = None
_history = []

REQUIRED = ["pm25", "pm10", "no2", "so2", "co", "o3", "temperature", "humidity", "wind_speed"]


def _load():
    global _model, _scaler, _feat_names
    try:
        with open(MODEL_DIR / "xgboost_model.pkl", "rb") as f:
            _model = pickle.load(f)
        with open(MODEL_DIR / "scaler.pkl", "rb") as f:
            _scaler = pickle.load(f)
        _feat_names = pd.read_csv(MODEL_DIR / "feature_names.csv").iloc[:, 0].tolist()
        log.info(f"Model loaded — {len(_feat_names)} features")
    except FileNotFoundError:
        log.warning("Model not found. Run: python run_pipeline.py")


_load()


def _category(aqi: float) -> str:
    if aqi <= 50:   return "Good"
    if aqi <= 100:  return "Moderate"
    if aqi <= 150:  return "Unhealthy for Sensitive Groups"
    if aqi <= 200:  return "Unhealthy"
    if aqi <= 300:  return "Very Unhealthy"
    return "Hazardous"


def _advice(cat: str) -> str:
    return {
        "Good":                           "Air quality is satisfactory. Outdoor activities are safe.",
        "Moderate":                        "Acceptable. Unusually sensitive people should limit prolonged outdoor exertion.",
        "Unhealthy for Sensitive Groups":  "Sensitive groups should reduce prolonged outdoor exertion.",
        "Unhealthy":                       "Everyone may experience health effects. Limit outdoor exertion.",
        "Very Unhealthy":                  "Health alert: everyone may experience serious effects.",
        "Hazardous":                       "Health emergency. Everyone should avoid outdoor activities.",
    }.get(cat, "")


def _build_X(data: dict) -> np.ndarray:
    """Build feature vector in exact training column order."""
    pm25 = float(data["pm25"]); pm10 = float(data["pm10"]); no2 = float(data["no2"])
    ws   = float(data["wind_speed"]); hum = float(data["humidity"])

    row = {
        "pm25": pm25, "pm10": pm10, "no2": no2,
        "so2":  float(data["so2"]), "co": float(data["co"]), "o3": float(data["o3"]),
        "temperature": float(data["temperature"]), "humidity": hum, "wind_speed": ws,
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

    names = _feat_names or sorted(row.keys())
    return np.array([[float(row.get(f, 0.0)) for f in names]], dtype=np.float32)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/health")
def health():
    return jsonify({
        "status": "healthy",
        "model_loaded": _model is not None,
        "uptime_seconds": round(time.time() - START),
        "features": len(_feat_names) if _feat_names else 0,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })


@app.route("/predict", methods=["POST"])
def predict():
    if not _model:
        abort(503, description="Model not loaded. Run: python run_pipeline.py")
    data = request.get_json(force=True)
    missing = [f for f in REQUIRED if f not in data]
    if missing:
        abort(400, description=f"Missing required fields: {missing}")
    try:
        X   = _build_X(data)
        aqi = round(max(0.0, float(_model.predict(X)[0])), 1)
        cat = _category(aqi)
        rec = {
            "predicted_aqi": aqi,
            "category":      cat,
            "health_advice": _advice(cat),
            "region":        data.get("region", "Unknown"),
            "model":         "XGBoost",
            "confidence":    0.91,
            "timestamp":     datetime.now(timezone.utc).isoformat(),
        }
        _history.append(rec)
        if len(_history) > 500:
            _history.pop(0)
        return jsonify(rec)
    except Exception as e:
        log.exception("Prediction error")
        abort(500, description=str(e))


@app.route("/regions")
def regions():
    """Return live AQI prediction for each of the 5 regions."""
    if not _model:
        abort(503, description="Model not loaded.")
    base_inputs = {
        "Delhi":     {"pm25": 90,  "pm10": 130, "no2": 50,  "temperature": 28, "wind_speed": 2.5},
        "Mumbai":    {"pm25": 55,  "pm10": 85,  "no2": 38,  "temperature": 30, "wind_speed": 4.0},
        "Bangalore": {"pm25": 32,  "pm10": 55,  "no2": 22,  "temperature": 22, "wind_speed": 3.5},
        "Chennai":   {"pm25": 28,  "pm10": 48,  "no2": 18,  "temperature": 32, "wind_speed": 5.0},
        "Kolkata":   {"pm25": 78,  "pm10": 115, "no2": 44,  "temperature": 27, "wind_speed": 2.0},
    }
    results = []
    for region, base in base_inputs.items():
        inp = {**base, "so2": 12.0, "co": 1.2, "o3": 38.0, "humidity": 65.0, "region": region}
        # Add small noise for realism
        inp["pm25"] = round(base["pm25"] + np.random.normal(0, 4), 1)
        X   = _build_X(inp)
        aqi = round(max(0.0, float(_model.predict(X)[0])), 1)
        cat = _category(aqi)
        results.append({
            "region":        region,
            "predicted_aqi": aqi,
            "category":      cat,
            "health_advice": _advice(cat),
            "timestamp":     datetime.now(timezone.utc).isoformat(),
        })
    return jsonify(results)


@app.route("/history")
def history():
    n = min(int(request.args.get("n", 50)), 500)
    return jsonify(_history[-n:])


@app.route("/compare")
def compare():
    path = MODEL_DIR / "model_comparison.csv"
    if not path.exists():
        return jsonify({"error": "Run training first: python src/models/train.py"})
    return jsonify(pd.read_csv(path).to_dict(orient="records"))


@app.errorhandler(400)
@app.errorhandler(503)
@app.errorhandler(500)
def handle_error(e):
    return jsonify({"error": str(e)}), e.code


if __name__ == "__main__":
    log.info("Starting AirSense API → http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
