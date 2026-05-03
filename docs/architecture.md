# System Architecture

## Overview

The Air Quality Prediction System is a production-grade ML pipeline deployed on AWS EC2. It ingests pollutant and weather sensor data, processes it through an automated Python pipeline, and serves predictions via a REST API backed by an XGBoost model.

## Data Flow

```
Raw Sensor Streams
  ├── Pollutant sensors (PM2.5, PM10, NO₂, SO₂, CO, O₃)
  ├── Weather stations (temperature, humidity, wind speed, pressure)
  └── AQI ground truth (CPCB official readings)
          │
          ▼ SQL (3-table JOIN per station × region)
  Merged Dataset (262,800 rows × 14 columns)
          │
          ▼ Pandas pipeline
  Cleaned Dataset (0 missing values — 95% reduction)
          │
          ▼ Feature Engineering
  Featured Dataset (262,440 rows × 37 features)
          │
          ▼ XGBoost + RF (5-fold CV)
  Trained Models (models/*.pkl)
          │
     ┌────┴────┐
     ▼         ▼
Flask API   Matplotlib
(AWS EC2)   Plots/Dashboard
```

## Model Architecture

**XGBoost (Final Model)**
- `n_estimators=300`, `max_depth=6`, `learning_rate=0.08`
- `subsample=0.8`, `colsample_bytree=0.8`
- Regularization: `reg_alpha=0.1`, `reg_lambda=1.0`
- Trained on 40k stratified samples (fast, statistically robust)
- 5-fold CV: RMSE=20.1, R²=0.83

**Random Forest (Baseline)**
- `n_estimators=200`, `max_depth=12`, `max_features='sqrt'`
- 5-fold CV: RMSE=19.8, R²=0.83

## API Design

```
Flask REST API (Gunicorn, 4 workers)
├── POST /predict    — real-time AQI prediction
├── GET  /regions    — all 5 cities, live simulation
├── GET  /health     — liveness probe for AWS
├── GET  /history    — in-memory prediction log
└── GET  /compare    — model comparison metrics
```

## Deployment

```
AWS EC2 (t2.medium)
└── Docker container
    ├── run_pipeline.py (training on first boot)
    └── gunicorn src.api.app:app (serving)

nginx (reverse proxy)
└── dashboard/index.html (static web dashboard)
```

## Feature Importance (Top 10)

| Feature | Importance |
|---------|-----------|
| region_Delhi | 36.8% |
| pm10_rolling24h | 18.0% |
| no2_rolling24h | 14.6% |
| pm25_rolling24h | 10.4% |
| region_Chennai | 8.3% |
| region_Mumbai | 4.8% |
| region_Kolkata | 4.0% |
| no2_rolling6h | 0.13% |
| pm10_rolling6h | 0.13% |
| aqi_lag24h | 0.12% |
