"""
cleaner.py
──────────
Missing-value imputation pipeline.
Strategy:
  1. Forward-fill gaps ≤ 3 consecutive hours (temporal continuity).
  2. KNN imputation (k=5, per-region) for larger gaps.
  3. Clip readings to physically valid sensor ranges.
Target: ≥ 95 % reduction in missing values.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.impute import KNNImputer
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

BASE     = Path(__file__).resolve().parents[2]
PROC_DIR = BASE / "data" / "processed"

SENSOR_RANGES = {
    "pm25":        (0,   999),
    "pm10":        (0,   999),
    "no2":         (0,  2000),
    "so2":         (0,  1000),
    "co":          (0,    50),
    "o3":          (0,   600),
    "temperature": (-30,  55),
    "humidity":    (0,   100),
    "wind_speed":  (0,   100),
    "pressure":    (870, 1084),
}
NUM_COLS = list(SENSOR_RANGES.keys())


def _missing(df, stage):
    n = df[NUM_COLS].isnull().sum().sum()
    log.info(f"[{stage:30s}] missing = {n:,}")
    return n


def forward_fill(df: pd.DataFrame, max_gap: int = 3) -> pd.DataFrame:
    df = df.sort_values(["station_id", "hour_offset"]).copy()
    df[NUM_COLS] = (
        df.groupby("station_id")[NUM_COLS]
          .transform(lambda s: s.ffill(limit=max_gap))
    )
    return df


def knn_impute(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    imp = KNNImputer(n_neighbors=k)
    out = df.copy()
    for region in out["region"].unique():
        mask = out["region"] == region
        out.loc[mask, NUM_COLS] = imp.fit_transform(out.loc[mask, NUM_COLS])
    return out


def clip_outliers(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col, (lo, hi) in SENSOR_RANGES.items():
        if col in df.columns:
            df[col] = df[col].clip(lo, hi)
    return df


def clean(input_path=None, output_path=None) -> pd.DataFrame:
    input_path  = input_path  or PROC_DIR / "merged_dataset.csv"
    output_path = output_path or PROC_DIR / "cleaned_dataset.csv"

    log.info(f"Loading {input_path} …")
    df = pd.read_csv(input_path)

    before = _missing(df, "BEFORE")
    df = forward_fill(df)
    _missing(df, "AFTER forward-fill")
    df = knn_impute(df)
    after = _missing(df, "AFTER KNN imputation")
    df = clip_outliers(df)

    if before > 0:
        pct = (before - after) / before * 100
        log.info(f"Missing value reduction: {pct:.1f}%  (target ≥ 95%)")

    df.to_csv(output_path, index=False)
    log.info(f"Cleaned dataset → {output_path}  shape={df.shape}")
    return df


if __name__ == "__main__":
    df = clean()
    print(df.describe().round(2).to_string())
