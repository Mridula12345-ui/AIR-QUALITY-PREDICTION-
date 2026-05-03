"""
run_pipeline.py
───────────────
ONE-CLICK runner. Executes the full pipeline end-to-end:
  1. Data ingestion (SQL join)
  2. Cleaning & imputation
  3. Feature engineering
  4. Model training (XGBoost + RF, 5-fold CV)
  5. Visualization plots
  6. Starts the Flask API on http://localhost:5000

Usage:
    python run_pipeline.py
"""

import sys
import subprocess
from pathlib import Path

BASE = Path(__file__).parent

steps = [
    ("Data ingestion",       "src/preprocessing/data_loader.py"),
    ("Cleaning",             "src/preprocessing/cleaner.py"),
    ("Feature engineering",  "src/preprocessing/feature_engineering.py"),
    ("Model training",       "src/models/train.py"),
    ("Plots",                "src/visualization/dashboard.py"),
]

print("\n" + "="*55)
print("  AIR QUALITY PREDICTION SYSTEM — Full Pipeline")
print("="*55 + "\n")

for label, script in steps:
    print(f"▶  {label}...")
    result = subprocess.run([sys.executable, BASE / script], capture_output=False)
    if result.returncode != 0:
        print(f"\n✗  {label} failed. Check output above.")
        sys.exit(1)
    print(f"✓  {label} complete\n")

print("="*55)
print("  All steps done! Starting API server...")
print("  Dashboard → open dashboard/index.html in browser")
print("  API       → http://localhost:5000")
print("="*55 + "\n")

subprocess.run([sys.executable, BASE / "src/api/app.py"])
