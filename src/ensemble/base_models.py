# src/ensemble/base_models.py
"""
Wrappers for base models used in stacking:
 - LSTMWrapper: loads/trains/predicts using existing LSTMForecast
 - LightGBMWrapper: flattened-window LightGBM regressor
 - HMMWrapper: gaussian HMM on log returns (predict next-step return -> price)
 - GARCHWrapper: GARCH(1,1) forecasting mean & vol using arch package
"""

import os
import numpy as np
import pandas as pd
import joblib
from typing import Tuple, Dict, Any

# torch + model
import torch
from src.models.lstm_model import LSTMForecast

# lightgbm
try:
    import lightgbm as lgb
except Exception:
    lgb = None

# HMM
try:
    from hmmlearn.hmm import GaussianHMM
except Exception:
    GaussianHMM = None

# arch
try:
    from arch import arch_model
except Exception:
    arch_model = None

# util sliding windows (copied minimal behaviour)
def sliding_windows(data: np.ndarray, seq_len: int, pred_horizon: int):
    N = data.shape[0]
    X_list, y_list = [], []
    for start in range(0, N - seq_len - pred_horizon + 1):
        X = data[start:start + seq_len]
        y = data[start + seq_len - 1 + pred_horizon, 0]  # Close assumed at col 0
        X_list.append(X)
        y_list.append(y)
    if len(X_list) == 0:
        return np.empty((0, seq_len, data.shape[1])), np.empty((0,))
    return np.stack(X_list), np.array(y_list)

# ----------------------------------------
class LSTMWrapper:
    """Load trained LSTM checkpoint saved by experiment_runner.run_experiment"""
    def __init__(self, ckpt_path: str, device: str = "cpu"):
        assert os.path.exists(ckpt_path), f"Checkpoint not found: {ckpt_path}"
        self.ckpt_path = ckpt_path
        self.device = device
        ckpt = torch.load(ckpt_path, map_location=device)
        meta = ckpt.get("meta", {})
        model_state = ckpt.get("model_state", ckpt)
        hidden = meta.get("hidden", 128)
        layers = meta.get("layers", 2)
        bidirectional = meta.get("bidirectional", False)
        feature_cols = meta.get("feature_cols", None)
        if feature_cols is None:
            raise RuntimeError("LSTM checkpoint missing feature_cols in meta.")
        self.feature_cols = feature_cols
        self.seq_len = int(meta.get("seq_len", 60))
        self.model = LSTMForecast(
            input_dim=len(feature_cols),
            hidden_dim=hidden,
            num_layers=layers,
            bidirectional=bidirectional
        ).to(self.device)
        # load state
        if isinstance(model_state, dict) and "model_state" in model_state:
            state = model_state["model_state"]
        elif isinstance(model_state, dict) and "model_state_dict" in model_state:
            state = model_state["model_state_dict"]
        else:
            state = model_state
        self.model.load_state_dict(state)
        self.model.eval()

    def predict_one_window(self, X_window: np.ndarray) -> float:
        """
        X_window: shape (seq_len, n_features) already scaled as training scaler expects.
        returns scalar predicted price
        """
        self.model.eval()
        x = torch.tensor(X_window.reshape(1, *X_window.shape), dtype=torch.float32).to(self.device)
        with torch.no_grad():
            out = self.model(x)
            # model returns (pred, attn) or pred
            if isinstance(out, (tuple, list)):
                pred = out[0]
                if isinstance(pred, (tuple, list)):
                    pred = pred[0]
            else:
                pred = out
            return float(pred.squeeze().cpu().numpy())

# ----------------------------------------
class LightGBMWrapper:
    def __init__(self, params: Dict[str, Any] = None):
        if lgb is None:
            raise ImportError("lightgbm not available. Install lightgbm to use LightGBMWrapper.")
        self.params = params or {"objective": "regression", "verbosity": -1, "n_jobs": 1}
        self.model = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        X: (num_samples, seq_len * n_features) flattened
        y: (num_samples,)
        """
        dtrain = lgb.Dataset(X, label=y)
        self.model = lgb.train(self.params, dtrain, num_boost_round=200)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted.")
        return self.model.predict(X)

# ----------------------------------------
class HMMWrapper:
    """
    Fit a GaussianHMM on log returns (1D or multi-d) and predict next-step expected return.
    This is a light approximation — we fit on returns and take expected next return under HMM.
    """
    def __init__(self, n_states: int = 4):
        if GaussianHMM is None:
            raise ImportError("hmmlearn not available. Install hmmlearn to use HMMWrapper.")
        self.n_states = n_states
        self.model = GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=200)

    def fit(self, returns: np.ndarray):
        """
        returns: shape (N, d) where typically d=1 (log returns)
        """
        self.model.fit(returns)

    def predict_next_return(self, returns: np.ndarray) -> float:
        """
        returns: full series shape (N, d)
        We compute the most recent state and use its mean to forecast next-step return (mean of emission).
        """
        if len(returns) < 2:
            return 0.0
        hidden_states = self.model.predict(returns)
        last_state = int(hidden_states[-1])
        means = np.array(self.model.means_)  # shape (n_states, d)
        # expected return = state's mean (for d=1)
        return float(means[last_state].ravel()[0])

# ----------------------------------------
class GARCHWrapper:
    """
    Fit GARCH(1,1) on log returns and forecast 1-step ahead mean & volatility.
    Requires 'arch' package. Returns dict with keys: mean, vol.
    """
    def __init__(self, p=1, q=1, mean="Zero"):
        if arch_model is None:
            raise ImportError("arch not available. Install arch to use GARCHWrapper.")
        self.p = p
        self.q = q
        self.mean = mean
        self.fit_res = None

    def fit(self, returns: np.ndarray):
        """
        returns: 1D array of returns (log returns)
        """
        # arch expects a pandas Series
        series = pd.Series(returns.ravel())
        am = arch_model(series, vol="Garch", p=self.p, q=self.q, mean=self.mean)
        self.fit_res = am.fit(disp="off")

    def forecast_one(self) -> Dict[str, float]:
        """
        Returns one-step ahead forecast: mean & volatility (std)
        """
        if self.fit_res is None:
            return {"mean": 0.0, "vol": 0.0}
        f = self.fit_res.forecast(horizon=1, reindex=False)
        mean = float(f.mean.values[-1, 0])
        var = float(f.variance.values[-1, 0])
        vol = float(np.sqrt(var))
        return {"mean": mean, "vol": vol}
