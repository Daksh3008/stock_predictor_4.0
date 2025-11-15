# src/models/lightgbm_wrapper.py
"""
LightGBM wrapper for regression.

API:
    wrapper = LightGBMWrapper(params=None)
    wrapper.fit(X_train_df, y_train_series)
    preds = wrapper.predict(X_df)
    wrapper.save(path)
    wrapper.load(path)
"""
from typing import Optional, Dict
import os
import joblib
import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
except Exception:
    lgb = None

DEFAULT_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "n_estimators": 200,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "random_state": 42,
    "verbose": -1,
}

class LightGBMWrapper:
    def __init__(self, params: Optional[Dict] = None):
        if lgb is None:
            raise ImportError("lightgbm not installed. Install via `pip install lightgbm`.")
        self.params = params or DEFAULT_PARAMS.copy()
        self.model: Optional[lgb.LGBMRegressor] = None

    def fit(self, X: pd.DataFrame, y: pd.Series, valid_data: Optional[tuple] = None, early_stopping_rounds: int = 50):
        self.model = lgb.LGBMRegressor(**{k: v for k, v in self.params.items() if k != "n_estimators"})
        # use n_estimators via fit param
        fit_kwargs = {"eval_metric": "rmse"}
        if valid_data is not None:
            Xv, yv = valid_data
            fit_kwargs["eval_set"] = [(Xv, yv)]
            fit_kwargs["early_stopping_rounds"] = early_stopping_rounds
        self.model.set_params(n_estimators=self.params.get("n_estimators", 200))
        self.model.fit(X, y, **fit_kwargs)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if self.model is None:
            raise RuntimeError("Model not trained.")
        preds = self.model.predict(X)
        return pd.Series(preds, index=X.index)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.model, path)

    def load(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        self.model = joblib.load(path)
        return self
