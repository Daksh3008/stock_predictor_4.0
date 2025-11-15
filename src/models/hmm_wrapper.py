# src/models/hmm_wrapper.py
"""
HMM wrapper using hmmlearn GaussianHMM.

API:
    model = HMMWrapper(n_components=3)
    model.fit(price_series)              # price_series: pd.Series indexed by date (Close)
    pred_price = model.predict_price()   # 1-step ahead predicted price (float)
    preds = model.rolling_predict(dates, last_window)  # rolling predictions

Implementation notes:
 - Model is trained on log returns.
 - Prediction strategy: infer most probable hidden state for last observation,
   use transition matrix to compute distribution over next states and take
   expected return (weighted by transition probs) -> convert to price.
"""
from typing import Optional, List
import os
import joblib
import numpy as np
import pandas as pd

try:
    from hmmlearn.hmm import GaussianHMM
except Exception as e:
    GaussianHMM = None
    # user will need to install hmmlearn

class HMMWrapper:
    def __init__(self, n_components: int = 3, covariance_type: str = "full", random_state: int = 42):
        if GaussianHMM is None:
            raise ImportError("hmmlearn not installed. Install via `pip install hmmlearn`.")
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.random_state = random_state
        self.model: Optional[GaussianHMM] = None
        self.last_price = None

    def fit(self, price_series: pd.Series):
        """Fit HMM on log returns (index is dates)."""
        price_series = price_series.dropna()
        if price_series.empty:
            raise ValueError("Empty price_series passed to HMMWrapper.fit")
        logret = np.log(price_series / price_series.shift(1)).dropna().values.reshape(-1, 1)
        self.model = GaussianHMM(n_components=self.n_components, covariance_type=self.covariance_type,
                                 random_state=self.random_state, n_iter=200)
        self.model.fit(logret)
        self.last_price = float(price_series.iloc[-1])
        return self

    def predict_return(self) -> float:
        """Return 1-step expected return (not price)."""
        if self.model is None:
            raise RuntimeError("Model not fitted.")
        # compute posteriors for the last observed return
        # use model.transmat_, means_, covars_
        # approximate expected next-step return = sum_s p(next_state=s | last) * mean_s
        # infer state of last obs via predict/posterior
        # We will use the stationary distribution approximation:
        try:
            # stationary distribution (normalized left eigenvector)
            trans = np.array(self.model.transmat_)
            # compute stationary distribution pi satisfying pi = pi T
            w, v = np.linalg.eig(trans.T)
            stat = np.real(v[:, np.argmax(np.isclose(w, 1.0))])
            stat = stat / np.sum(stat)
            means = np.ravel(self.model.means_)  # shape (n_components,)
            exp_ret = float(np.dot(stat, means))
            return exp_ret
        except Exception:
            # fallback: mean of means
            return float(np.mean(np.ravel(self.model.means_)))

    def predict_price(self) -> float:
        """Return predicted price based on expected return and last_price."""
        r = self.predict_return()
        if self.last_price is None:
            raise RuntimeError("No last_price available. Fit with price_series first.")
        return float(self.last_price * np.exp(r))  # using exp(return) to get multiplicative

    def rolling_predict(self, price_series: pd.Series, start_index: int):
        """
        Produce rolling 1-step ahead HMM predictions starting from start_index (int index of df)
        price_series: full pd.Series
        start_index: integer index in price_series to start predictions (train uses data <= start_index)
        Returns: DataFrame with columns [date, actual_price, predicted_price]
        """
        dates = price_series.index
        results = []
        for i in range(start_index, len(price_series) - 1):
            train = price_series.iloc[: i + 1]  # include i
            try:
                self.fit(train)
                pred = self.predict_price()
            except Exception:
                pred = np.nan
            actual_next = price_series.iloc[i + 1]
            results.append({"date": dates[i + 1], "actual_price": float(actual_next), "predicted_price": float(pred)})
        return pd.DataFrame(results).set_index("date")
