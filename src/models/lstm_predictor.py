# src/models/lstm_predictor.py
"""
LSTM rolling prediction helper.
Loads:
 - best.pt (model_state + meta)
 - feature_scaler.joblib
Supports:
 - single-step predict()
 - rolling predictions for backtest using true historical data

Usage in backtest:
    from src.models.lstm_predictor import LSTMPredictor
    model = LSTMPredictor(checkpoint, scaler, feature_cols, seq_len)
    df_pred = model.rolling_predict(df, start_date, end_date)
"""

import torch
import numpy as np
import pandas as pd
import joblib
import os

from src.models.lstm_model import LSTMForecast


class LSTMPredictor:
    def __init__(self, checkpoint_path, scaler_path, feature_cols, seq_len, device="cpu"):
        """
        Args:
            checkpoint_path: path to TRAINED best.pt
            scaler_path: path to StandardScaler (feature_scaler.joblib)
            feature_cols: list of all columns used in training (order matters)
            seq_len: window length used in training
        """
        self.device = torch.device(device)
        self.seq_len = seq_len
        self.feature_cols = feature_cols

        # -------------------------
        # Load scaler
        # -------------------------
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler not found: {scaler_path}")
        self.scaler = joblib.load(scaler_path)

        # -------------------------
        # Load checkpoint
        # -------------------------
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        ckpt = torch.load(checkpoint_path, map_location=self.device)
        meta = ckpt["meta"]

        input_dim = len(self.feature_cols)
        hidden = meta["hidden"]
        layers = meta["layers"]
        pred_horizon = meta["pred_horizon"]  # usually 1

        self.pred_horizon = pred_horizon

        # -------------------------
        # Rebuild the model & load weights
        # -------------------------
        self.model = LSTMForecast(
            input_dim=input_dim,
            hidden_dim=hidden,
            num_layers=layers,
            dropout=0.0,
            bidirectional=False
        ).to(self.device)

        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    # ------------------------------------------------------------------
    # Single-step forward prediction given a window (seq_len rows)
    # ------------------------------------------------------------------
    def _predict_single(self, window_df):
        """
        window_df: dataframe with seq_len rows and feature_cols
        Returns: float (predicted close price)
        """
        X = window_df[self.feature_cols].values.astype(float)

        # scale
        Xs = self.scaler.transform(X)

        # reshape for LSTM: (1, seq_len, features)
        X_tensor = torch.tensor(Xs, dtype=torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            pred, _ = self.model(X_tensor)
            return float(pred.cpu().numpy().ravel()[0])

    # ------------------------------------------------------------------
    # Rolling prediction for backtest
    # ------------------------------------------------------------------
    def rolling_predict(self, df, start_date, end_date=None):
        """
        df: full feature matrix (DataFrame)
        start_date: first date to start predicting
        end_date: final date (if None → predict until the end)

        We use ONLY actual historical past data (no recursive feeding).
        """

        if end_date is None:
            end_date = df.index[-1]

        df = df.copy()
        df = df.sort_index()

        # restrict to available range
        df = df.loc[:end_date]

        # ensure start_date exists
        if start_date not in df.index:
            raise ValueError(f"Start date {start_date} not found in DataFrame index.")

        # -----------------------------
        # Determine start index
        # -----------------------------
        start_idx = df.index.get_loc(start_date)

        if start_idx < self.seq_len:
            raise ValueError(
                f"Not enough history before {start_date} (need {self.seq_len} rows)"
            )

        dates = []
        actuals = []
        preds = []

        # -----------------------------
        # Rolling loop
        # -----------------------------
        for i in range(start_idx, len(df)):
            date = df.index[i]

            # take window [i-seq_len : i)
            window = df.iloc[i - self.seq_len : i]

            pred = self._predict_single(window)
            actual = float(df.iloc[i]["Close"])

            dates.append(date)
            actuals.append(actual)
            preds.append(pred)

        # -----------------------------
        # Build output DataFrame
        # -----------------------------
        out = pd.DataFrame({
            "date": dates,
            "actual_price": actuals,
            "predicted_price": preds
        })
        out["diff_pct"] = 100 * (out["predicted_price"] - out["actual_price"]) / out["actual_price"]

        return out
