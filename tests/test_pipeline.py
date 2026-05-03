"""
test_pipeline.py — pytest tests for the data preprocessing pipeline.
Run:  pytest tests/ -v
"""

import sys, numpy as np, pandas as pd, pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from preprocessing.cleaner import forward_fill, knn_impute, clip_outliers, NUM_COLS, SENSOR_RANGES


def _df(n_stations=2, n_hours=50, miss=0.1):
    np.random.seed(42)
    rows = []
    for s in range(n_stations):
        for h in range(n_hours):
            row = dict(station_id=f"T_{s:02d}", region="Delhi", hour_offset=h,
                       pm25=np.random.uniform(20,200), pm10=np.random.uniform(40,300),
                       no2=np.random.uniform(10,100),  so2=np.random.uniform(2,30),
                       co=np.random.uniform(0.2,5),    o3=np.random.uniform(10,80),
                       temperature=np.random.uniform(15,40), humidity=np.random.uniform(20,90),
                       wind_speed=np.random.uniform(0,15),   pressure=np.random.uniform(990,1030))
            rows.append(row)
    df = pd.DataFrame(rows)
    for col in NUM_COLS:
        mask = np.random.random(len(df)) < miss
        df.loc[mask, col] = np.nan
    return df


class TestForwardFill:
    def test_reduces_nulls(self):
        df = _df(); b = df[NUM_COLS].isnull().sum().sum()
        assert forward_fill(df)[NUM_COLS].isnull().sum().sum() < b

    def test_preserves_shape(self):
        df = _df(); assert forward_fill(df).shape == df.shape

    def test_max_gap_respected(self):
        df = _df(n_stations=1, n_hours=20, miss=0)
        df.loc[5:9,"pm25"] = np.nan          # 5-row gap, max_gap=3
        res = forward_fill(df, max_gap=3)
        assert not pd.isna(res.loc[5,"pm25"])  # filled
        assert pd.isna(res.loc[9,"pm25"])       # still missing


class TestKNNImpute:
    def test_no_missing_after(self):
        df = _df(miss=0.15); assert knn_impute(df,k=3)[NUM_COLS].isnull().sum().sum() == 0

    def test_in_range(self):
        df = _df(miss=0.1); res = knn_impute(df,k=3)
        for col in NUM_COLS:
            lo, hi = SENSOR_RANGES[col]
            assert (res[col].dropna() >= lo).all()


class TestClipOutliers:
    def test_clips_high(self):
        df = _df(miss=0); df.loc[0,"pm25"] = 9999
        assert clip_outliers(df)["pm25"].max() <= SENSOR_RANGES["pm25"][1]

    def test_clips_low(self):
        df = _df(miss=0); df.loc[0,"pm25"] = -100
        assert clip_outliers(df)["pm25"].min() >= 0


class TestOverallReduction:
    def test_pipeline_reduces_90pct(self):
        df = _df(n_stations=3, n_hours=100, miss=0.15)
        before = df[NUM_COLS].isnull().sum().sum()
        df = forward_fill(df); df = knn_impute(df, k=5)
        after = df[NUM_COLS].isnull().sum().sum()
        assert (before - after) / before * 100 >= 90
