"""
data_loader.py
──────────────
SQL ingestion and multi-source dataset joining.
Generates synthetic pollutant, weather, and AQI ground-truth tables in SQLite,
then runs a three-way JOIN and saves the merged CSV to data/processed/.

In production: replace _generate_*() functions with real sensor database connections.
"""

import sqlite3
import pandas as pd
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

BASE        = Path(__file__).resolve().parents[2]
RAW_DIR     = BASE / "data" / "raw"
PROC_DIR    = BASE / "data" / "processed"
DB_PATH     = BASE / "data" / "air_quality.db"

REGIONS             = ["Delhi", "Mumbai", "Bangalore", "Chennai", "Kolkata"]
STATIONS_PER_REGION = 3
HOURS               = 24 * 365 * 2   # 2 years hourly

BASE_AQI  = {"Delhi": 160, "Mumbai": 90, "Bangalore": 55, "Chennai": 42, "Kolkata": 130}
BASE_TEMP = {"Delhi": 28,  "Mumbai": 30, "Bangalore": 22, "Chennai": 32, "Kolkata": 27}


# ── Synthetic generators (swap with real DB queries in production) ────────────

def _gen_pollutants(conn):
    log.info("Generating pollutant sensor data …")
    np.random.seed(42)
    rows = []
    for region in REGIONS:
        scale = BASE_AQI[region] / 100
        for s in range(1, STATIONS_PER_REGION + 1):
            sid = f"{region[:3].upper()}_{s:02d}"
            for h in range(HOURS):
                def v(base, noise=0.3):
                    val = max(0.0, base * scale * (1 + np.random.normal(0, noise)))
                    return None if np.random.random() < 0.05 else round(val, 2)
                rows.append(dict(station_id=sid, region=region, hour_offset=h,
                                 pm25=v(85), pm10=v(120), no2=v(45),
                                 so2=v(12), co=v(1.2, 0.4), o3=v(38)))
    pd.DataFrame(rows).to_sql("pollutants", conn, if_exists="replace", index=False)
    log.info(f"  → {len(rows):,} pollutant rows")


def _gen_weather(conn):
    log.info("Generating weather station data …")
    np.random.seed(99)
    rows = []
    for region in REGIONS:
        for s in range(1, STATIONS_PER_REGION + 1):
            sid = f"{region[:3].upper()}_{s:02d}"
            bt  = BASE_TEMP[region]
            for h in range(HOURS):
                def w(base, noise=0.1):
                    val = base * (1 + np.random.normal(0, noise))
                    return None if np.random.random() < 0.04 else round(val, 2)
                rows.append(dict(station_id=sid, hour_offset=h,
                                 temperature=w(bt),
                                 humidity=round(min(100, max(10, np.random.normal(65, 15))), 1),
                                 wind_speed=round(max(0, np.random.exponential(3.5)), 2),
                                 pressure=round(np.random.normal(1013, 8), 1)))
    pd.DataFrame(rows).to_sql("weather", conn, if_exists="replace", index=False)
    log.info(f"  → {len(rows):,} weather rows")


def _gen_aqi(conn):
    log.info("Generating AQI ground truth …")
    np.random.seed(7)
    rows = []
    for region in REGIONS:
        for s in range(1, STATIONS_PER_REGION + 1):
            sid = f"{region[:3].upper()}_{s:02d}"
            for h in range(HOURS):
                aqi = max(10, BASE_AQI[region] + np.random.normal(0, 20))
                rows.append(dict(station_id=sid, hour_offset=h, aqi=round(aqi, 1)))
    pd.DataFrame(rows).to_sql("aqi_ground_truth", conn, if_exists="replace", index=False)
    log.info(f"  → {len(rows):,} AQI rows")


# ── SQL join ──────────────────────────────────────────────────────────────────

SQL = """
SELECT
    p.station_id, p.region, p.hour_offset,
    p.pm25, p.pm10, p.no2, p.so2, p.co, p.o3,
    w.temperature, w.humidity, w.wind_speed, w.pressure,
    a.aqi
FROM pollutants p
JOIN weather          w ON p.station_id = w.station_id AND p.hour_offset = w.hour_offset
JOIN aqi_ground_truth a ON p.station_id = a.station_id AND p.hour_offset = a.hour_offset
"""


def load_and_join() -> pd.DataFrame:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    log.info(f"Connecting → {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)
    _gen_pollutants(conn)
    _gen_weather(conn)
    _gen_aqi(conn)

    log.info("Running SQL join …")
    df = pd.read_sql_query(SQL, conn)
    conn.close()

    log.info(f"Merged shape: {df.shape}  |  Missing: {df.isnull().sum().sum():,}")
    out = PROC_DIR / "merged_dataset.csv"
    df.to_csv(out, index=False)
    log.info(f"Saved → {out}")
    return df


if __name__ == "__main__":
    df = load_and_join()
    print(df.head(3).to_string())
