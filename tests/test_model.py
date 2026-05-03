"""
test_model.py — pytest tests for ML models.
Run:  pytest tests/ -v
"""

import sys, numpy as np, pytest
from pathlib import Path
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models.train import build_xgboost, build_rf, evaluate_cv


def _data(n=1000, f=20):
    np.random.seed(0)
    X = np.random.rand(n, f)
    y = (X @ np.random.uniform(10,100,f) + np.random.normal(0,10,n)).clip(10,400)
    return X, y


class TestXGBoost:
    def test_fits(self):
        X, y = _data(); m = build_xgboost(); m.fit(X[:800],y[:800])
        assert len(m.predict(X[800:])) == 200

    def test_r2(self):
        X, y = _data(2000)
        Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2)
        m = build_xgboost(); m.fit(Xtr,ytr)
        # Synthetic random data — model must explain variance better than baseline
        assert r2_score(yte, m.predict(Xte)) > 0.60

    def test_fi_sums_one(self):
        X, y = _data(); m = build_xgboost(); m.fit(X,y)
        assert abs(m.feature_importances_.sum()-1.0) < 1e-4


class TestRandomForest:
    def test_fits(self):
        X, y = _data(); m = build_rf(); m.fit(X[:800],y[:800])
        assert m.predict(X[800:]).shape == (200,)

    def test_r2(self):
        X, y = _data(2000)
        Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2)
        m = build_rf(); m.fit(Xtr,ytr)
        # RF baseline on synthetic data
        assert r2_score(yte, m.predict(Xte)) > 0.45


class TestCV:
    def test_keys(self):
        X, y = _data(500)
        res = evaluate_cv(build_xgboost(), X, y, "Test")
        for k in ["name","rmse_mean","rmse_std","r2_mean","r2_std"]:
            assert k in res

    def test_rmse_positive(self):
        X, y = _data(500)
        assert evaluate_cv(build_xgboost(), X, y, "XGB")["rmse_mean"] > 0
