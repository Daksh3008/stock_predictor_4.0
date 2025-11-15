# src/models/garch_wrapper.py
"""
GARCH wrapper using arch package.

API:
    gw = GARCHWrapper(p=1, q=1)
    gw.fit(price_series)
    pred_price = gw.predict_price()   # 1-step ahead predicted price (float)
    rolling_predict similar to HMMWrapper

Notes:
 - Uses returns (pct change). Fits AR(1)+GARCH(p,q) on returns.
 - Forecast mean return 1-step ahead, convert to predicted price = last_price * (1 + ret_mean)
"""
from typing import Optional
import os
import numpy as np
import pandas as pd
import joblib

try:
    from arch import arch_model
except Exception:
    arch_model = None

class GARCHWrapper:
    def __init__(self, p: int = 1, q: int = 1, vol="Garch", pmean=1):
        if arch_model is None:
            raise ImportError("arch package not installed. Install via `pip install arch`.")
        self.p = p
        self.q = q
        self.vol = vol
        self.pmean = pmean
        self.res = None
        self.last_price = None

    def fit(self, price_series: pd.Series):
        price_series = price_series.dropna()
        if price_series.empty:
            raise ValueError("Empty price_series passed to GARCHWrapper.fit")
        # use simple returns (pct_change)
        ret = price_series.pct_change().dropna() * 100  # scale to percent to help arch
        # Fit AR(pmean) + GARCH(p,q)
        am = arch_model(ret, mean="AR", lags=self.pmean, vol=self.vol, p=self.p, q=self.q, dist="normal")
        self.res = am.fit(disp="off")
        self.last_price = float(price_series.iloc[-1])
        return self

    def predict_return(self) -> float:
        if self.res is None:
            raise RuntimeError("Model not fitted.")
        # forecast 1-step ahead mean return (in percent)
        f = self.res.forecast(horizon=1, reindex=False)
        try:
            mean_pct = f.mean.iloc[-1, 0]
            return float(mean_pct / 100.0)
        except Exception:
            # fallback use last in-sample mean
            return float(self.res.params.get("mu", 0.0) / 100.0)

    def predict_price(self) -> float:
        r = self.predict_return()
        if self.last_price is None:
            raise RuntimeError("No last_price available. Fit with price_series first.")
        return float(self.last_price * (1.0 + r))

    def rolling_predict(self, price_series: pd.Series, start_index: int):
        dates = price_series.index
        results = []
        for i in range(start_index, len(price_series) - 1):
            train = price_series.iloc[: i + 1]
            try:
                self.fit(train)
                pred = self.predict_price()
            except Exception:
                pred = np.nan
            actual_next = price_series.iloc[i + 1]
            results.append({"date": dates[i + 1], "actual_price": float(actual_next), "predicted_price": float(pred)})
        return pd.DataFrame(results).set_index("date")
