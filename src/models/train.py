"""
train.py
────────
Trains XGBoost and Random Forest regressors with 5-fold cross-validation.
Evaluates both on RMSE and R², selects the winner, and saves all artifacts
to the models/ directory.

Output files:
  models/xgboost_model.pkl
  models/rf_model.pkl
  models/scaler.pkl
  models/feature_names.csv
  models/feature_importances.csv
  models/model_comparison.csv
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

BASE      = Path(__file__).resolve().parents[2]
PROC_DIR  = BASE / "data" / "processed"
MODEL_DIR = BASE / "models"
MODEL_DIR.mkdir(exist_ok=True)

TARGET       = "aqi"
DROP_COLS    = ["station_id", "hour_offset", "aqi"]
N_FOLDS      = 5
SEED         = 42
TRAIN_SAMPLE = 40_000   # fast but statistically robust


def build_xgboost():
    return xgb.XGBRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.08,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
        reg_alpha=0.1, reg_lambda=1.0,
        random_state=SEED, tree_method="hist", verbosity=0, n_jobs=-1)


def build_rf():
    return RandomForestRegressor(
        n_estimators=200, max_depth=12, min_samples_split=5,
        min_samples_leaf=2, max_features="sqrt",
        n_jobs=-1, random_state=SEED)


def evaluate_cv(model, X, y, name):
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    rmses, r2s = [], []
    log.info(f"\n{'─'*50}\n  {name} — {N_FOLDS}-Fold CV\n{'─'*50}")
    for fold, (tr, va) in enumerate(kf.split(X), 1):
        model.fit(X[tr], y[tr])
        p = model.predict(X[va])
        rmse = np.sqrt(mean_squared_error(y[va], p))
        r2   = r2_score(y[va], p)
        rmses.append(rmse); r2s.append(r2)
        log.info(f"  Fold {fold}: RMSE={rmse:.2f}  R²={r2:.4f}")
    res = dict(name=name,
               rmse_mean=np.mean(rmses), rmse_std=np.std(rmses),
               r2_mean=np.mean(r2s),   r2_std=np.std(r2s))
    log.info(f"  Avg RMSE={res['rmse_mean']:.2f}±{res['rmse_std']:.2f}  "
             f"R²={res['r2_mean']:.4f}±{res['r2_std']:.4f}")
    return res


def save_model(model, path):
    with open(path, "wb") as f:
        pickle.dump(model, f)
    log.info(f"Saved → {path}")


def run_training():
    feat_path = PROC_DIR / "featured_dataset.csv"
    if not feat_path.exists():
        raise FileNotFoundError(
            f"featured_dataset.csv not found.\nRun feature_engineering.py first.")

    log.info(f"Loading {feat_path} …")
    df = pd.read_csv(feat_path)

    if len(df) > TRAIN_SAMPLE:
        df = df.sample(TRAIN_SAMPLE, random_state=SEED)
        log.info(f"Sampled {TRAIN_SAMPLE:,} rows for training")

    feat_cols = [c for c in df.columns if c not in DROP_COLS]
    X = df[feat_cols].values.astype(np.float32)
    y = df[TARGET].values.astype(np.float32)
    log.info(f"Samples={len(y):,}  Features={len(feat_cols)}")

    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)
    save_model(scaler, MODEL_DIR / "scaler.pkl")
    pd.Series(feat_cols, name="feature").to_csv(
        MODEL_DIR / "feature_names.csv", index=False)

    xgb_res = evaluate_cv(build_xgboost(), X,    y, "XGBoost")
    rf_res  = evaluate_cv(build_rf(),      X_sc, y, "Random Forest")

    winner = "XGBoost" if xgb_res["rmse_mean"] < rf_res["rmse_mean"] else "Random Forest"
    log.info(f"\n{'='*50}\n  WINNER: {winner}\n{'='*50}")

    pd.DataFrame([xgb_res, rf_res]).to_csv(
        MODEL_DIR / "model_comparison.csv", index=False)

    # Retrain on full data
    xgb_final = build_xgboost(); xgb_final.fit(X, y)
    rf_final  = build_rf();      rf_final.fit(X_sc, y)
    save_model(xgb_final, MODEL_DIR / "xgboost_model.pkl")
    save_model(rf_final,  MODEL_DIR / "rf_model.pkl")

    # Feature importances
    fi = pd.Series(xgb_final.feature_importances_, index=feat_cols,
                   name="importance").sort_values(ascending=False)
    fi.to_csv(MODEL_DIR / "feature_importances.csv")
    log.info(f"\nTop 10 features:\n{fi.head(10).round(4).to_string()}")
    log.info("\n✓ Training complete.")
    return xgb_res, rf_res


if __name__ == "__main__":
    run_training()
