# src/ensemble/meta_learner.py
"""
Meta-learner wrappers:
 - RidgeMeta: sklearn Ridge regressor that takes base_preds + scaled raw features
 - LGBMeta: LightGBM meta-learner
"""

import os
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, Any

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
except Exception:
    lgb = None

class RidgeMeta:
    def __init__(self, alpha: float = 1.0):
        self.model = Ridge(alpha=alpha)
        self.scaler = StandardScaler()  # scaler for raw features
        self.fitted = False

    def fit(self, X_raw_features: np.ndarray, base_preds: np.ndarray, y: np.ndarray):
        """
        X_raw_features: (N, F_raw) raw features (not flattened; single row per sample)
        base_preds: (N, K) base model predictions
        """
        # scale raw features
        Xs = self.scaler.fit_transform(X_raw_features)
        Xmeta = np.hstack([base_preds, Xs])
        self.model.fit(Xmeta, y)
        self.fitted = True

    def predict(self, X_raw_features: np.ndarray, base_preds: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X_raw_features)
        Xmeta = np.hstack([base_preds, Xs])
        return self.model.predict(Xmeta)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({"model": self.model, "scaler": self.scaler}, path)

    def load(self, path: str):
        d = joblib.load(path)
        self.model = d["model"]
        self.scaler = d["scaler"]
        self.fitted = True

class LGBMeta:
    def __init__(self, params: dict = None):
        if lgb is None:
            raise ImportError("lightgbm not installed.")
        self.params = params or {"objective": "regression", "verbosity": -1}
        self.model = None
        self.scaler = StandardScaler()

    def fit(self, X_raw_features: np.ndarray, base_preds: np.ndarray, y: np.ndarray):
        Xs = self.scaler.fit_transform(X_raw_features)
        Xmeta = np.hstack([base_preds, Xs])
        dtrain = lgb.Dataset(Xmeta, label=y)
        self.model = lgb.train(self.params, dtrain, num_boost_round=200)

    def predict(self, X_raw_features: np.ndarray, base_preds: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X_raw_features)
        Xmeta = np.hstack([base_preds, Xs])
        return self.model.predict(Xmeta)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({"model": self.model, "scaler": self.scaler}, path)

    def load(self, path: str):
        d = joblib.load(path)
        self.model = d["model"]
        self.scaler = d["scaler"]
