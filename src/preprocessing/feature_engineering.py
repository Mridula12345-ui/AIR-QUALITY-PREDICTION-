"""
feature_engineering.py
───────────────────────
Builds the full feature set used by the ML models:
  • Rolling means  : 6h, 24h for PM2.5, PM10, NO2
  • Lag features   : t-1h, t-6h, t-24h for PM2.5 and AQI
  • Interactions   : PM2.5/PM10 ratio, wind×humidity
  • Temporal       : time-of-day (4 buckets) and season one-hot
  • Regional       : one-hot encode region
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

BASE     = Path(__file__).resolve().parents[2]
PROC_DIR = BASE / "data" / "processed"

ROLL_COLS  = ["pm25", "pm10", "no2"]
WINDOWS    = [6, 24]
LAG_COLS   = ["pm25", "aqi"]
LAGS       = [1, 6, 24]


def add_rolling(df):
    log.info("Rolling means …")
    df = df.sort_values(["station_id", "hour_offset"]).copy()
    for col in ROLL_COLS:
        for w in WINDOWS:
            df[f"{col}_rolling{w}h"] = (
                df.groupby("station_id")[col]
                  .transform(lambda s, win=w: s.rolling(win, min_periods=1).mean())
            )
    return df


def add_lags(df):
    log.info("Lag features …")
    for col in LAG_COLS:
        for lag in LAGS:
            df[f"{col}_lag{lag}h"] = df.groupby("station_id")[col].transform(lambda s, l=lag: s.shift(l))
    return df


def add_interactions(df):
    log.info("Interaction features …")
    df["pm25_pm10_ratio"] = (df["pm25"] / df["pm10"].replace(0, np.nan)).fillna(1.0).clip(0, 10)
    df["wind_humidity"]   = df["wind_speed"] * df["humidity"]
    return df


def add_temporal(df):
    log.info("Temporal encodings …")
    hod = df["hour_offset"] % 24
    df["time_of_day"] = pd.cut(
        hod, bins=[0, 6, 12, 18, 24],
        labels=["night", "morning", "afternoon", "evening"],
        right=False, include_lowest=True)
    df["season"] = pd.cut(
        df["hour_offset"] % (365 * 24),
        bins=[0, 90*24, 180*24, 270*24, 365*24],
        labels=["winter", "spring", "summer", "autumn"],
        include_lowest=True)
    df = pd.get_dummies(df, columns=["time_of_day", "season"], drop_first=True)
    df = pd.get_dummies(df, columns=["region"],     drop_first=True)
    return df


def engineer_features(input_path=None, output_path=None) -> pd.DataFrame:
    input_path  = input_path  or PROC_DIR / "cleaned_dataset.csv"
    output_path = output_path or PROC_DIR / "featured_dataset.csv"

    df = pd.read_csv(input_path)
    log.info(f"Loaded cleaned data — {df.shape}")

    df = add_rolling(df)
    df = add_lags(df)
    df = add_interactions(df)
    df = add_temporal(df)

    before = len(df)
    df.dropna(inplace=True)
    log.info(f"Dropped {before - len(df):,} NaN rows (from lagging).")

    df.to_csv(output_path, index=False)
    log.info(f"Featured dataset → {output_path}  shape={df.shape}  features={df.shape[1]}")
    return df


if __name__ == "__main__":
    df = engineer_features()
    feat_cols = [c for c in df.columns if c not in ["station_id", "hour_offset", "aqi"]]
    print(f"\n{len(feat_cols)} features created:")
    for f in feat_cols:
        print(f"  {f}")
