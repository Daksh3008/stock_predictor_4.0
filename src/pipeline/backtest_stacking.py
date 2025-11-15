# src/pipeline/backtest_stacking.py
"""
Backtest and stacking orchestration.

Workflow (simple immediate meta approach):
 - load processed feature_matrix.csv
 - create sliding windows as in experiment_runner for LSTM and LightGBM
 - for each date in test range:
     - train base models on history up to previous day
     - predict for target day using last available window
     - collect base predictions + raw features for meta training
     - fit meta immediately (warmup=0) on accumulated rows and predict stacked output for that day
 - store per-model and stacked predictions into Excel with sheets:
     LSTM, LightGBM, HMM, GARCH, Stacked_Ridge, Stacked_LGBM, Weighted, Metrics
"""

import os
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from src.ensemble.base_models import LSTMWrapper, LightGBMWrapper, HMMWrapper, GARCHWrapper, sliding_windows
from src.ensemble.meta_learner import RidgeMeta, LGBMeta
from src.utils.io import save_backtest_excel
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--processed", default="data/processed/feature_matrix.csv")
    p.add_argument("--model_ckpt", default="models/best.pt")
    p.add_argument("--train_end", default="2025-09-30")
    p.add_argument("--start", default="2025-10-01")
    p.add_argument("--seq_len", type=int, default=60)
    p.add_argument("--pred_horizon", type=int, default=1)
    p.add_argument("--backtest_out", default="data/backtest/backtest_data.xlsx")
    p.add_argument("--warmup", type=int, default=0, help="meta warmup rows (0 = immediate)")
    return p.parse_args()

def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))

def main():
    args = parse_args()
    df = pd.read_csv(args.processed, index_col=0, parse_dates=True)
    df = df.ffill().bfill()

    dates = df.index
    train_end = pd.to_datetime(args.train_end)
    start_date = pd.to_datetime(args.start)
    if start_date < train_end + pd.Timedelta(days=1):
        # fine, but we assume start_date is next trading day after train_end
        pass

    # wrappers
    lstm = LSTMWrapper(args.model_ckpt)
    lgb_base = LightGBMWrapper()
    hmm = HMMWrapper(n_states=4) if 'GaussianHMM' in globals() and GaussianHMM is not None else None
    garch = GARCHWrapper() if 'arch_model' in globals() and arch_model is not None else None

    seq_len = int(args.seq_len)
    pred_h = int(args.pred_horizon)

    results = {
        "date": [], "actual": [],
        "pred_LSTM": [], "pred_LightGBM": [], "pred_HMM": [], "pred_GARCH_mean": [], "pred_GARCH_vol": []
    }
    stacked_ridge_preds = []
    stacked_lgb_preds = []
    weighted_preds = []

    # accumulators for meta training
    meta_base_preds = []
    meta_raw_features = []
    meta_targets = []

    # Precompute indexable numeric matrix used by sliding windows: keep Close as first col
    # Ensure LSTMWrapper.feature_cols order matches df
    feature_cols = lstm.feature_cols
    if any(c not in df.columns for c in feature_cols):
        raise RuntimeError("Feature cols for LSTM not present in feature matrix.")
    data_all = df[feature_cols].values  # shape (N, F)

    # Build windowed dataset for LightGBM training convenience (we'll create X flattened)
    X_all, y_all = sliding_windows(data_all, seq_len, pred_h)

    # mapping from window-start index to target date:
    # for start i, target index = i + seq_len -1 + pred_h
    N_windows = X_all.shape[0]

    # find windows indices that correspond to test date range (target date >= start_date)
    target_indices = [i for i in range(N_windows) if df.index[i + seq_len - 1 + pred_h] >= start_date]

    # iterate through test windows in chronological order
    for idx in target_indices:
        target_date = df.index[idx + seq_len - 1 + pred_h]
        # training windows are those with target date <= train_end OR < target_date
        # we train on all data strictly before current prediction day
        train_mask = [i for i in range(N_windows) if (i + seq_len - 1 + pred_h) < target_date]
        if len(train_mask) == 0:
            # nothing to train on (very start) — skip
            continue

        # prepare training arrays for base learners
        X_train_windows = X_all[train_mask]  # (M, seq_len, F)
        y_train_windows = y_all[train_mask]

        # ---------- scaler fit using training windows ----------
        # For LSTM and LightGBM, we fit a StandardScaler on flattened rows (same as training pipeline)
        M, T, F = X_train_windows.shape
        scaler = StandardScaler()
        scaler.fit(X_train_windows.reshape(-1, F))  # match experiment_runner

        # 1) LSTM: use wrapper but expects windows already scaled using scaler
        # For training LSTM we don't retrain here — we use the provided checkpoint for predictions only.
        # Use last available window (the window that ends at target_date - pred_h)
        X_last = X_all[idx]  # shape (seq_len, F)
        X_last_scaled = scaler.transform(X_last)  # transform per-row
        pred_lstm = lstm.predict_one_window(X_last_scaled)

        # 2) LightGBM: train on flattened windows
        X_train_flat = X_train_windows.reshape(M, -1)
        model_lgb = LightGBMWrapper()
        model_lgb.fit(X_train_flat, y_train_windows)
        X_last_flat = X_last.reshape(1, -1)
        pred_lgb = float(model_lgb.predict(X_last_flat)[0])

        # 3) HMM: fit on log returns up to previous day (use Close column from df)
        # prepare returns series up to day before target_date
        close_series = df["Close"].loc[:target_date - pd.Timedelta(days=1)].values
        log_returns = np.diff(np.log(close_series)).reshape(-1, 1)
        pred_hmm = 0.0
        if GaussianHMM is not None:
            try:
                hmm_model = HMMWrapper(n_states=4)
                if len(log_returns) >= 10:
                    hmm_model.fit(log_returns)
                    r = hmm_model.predict_next_return(log_returns)
                    # convert to price estimate using last close
                    last_close = close_series[-1]
                    pred_hmm = float(last_close * np.exp(r))
                else:
                    pred_hmm = float(close_series[-1])
            except Exception:
                pred_hmm = float(close_series[-1])
        else:
            pred_hmm = float(close_series[-1])

        # 4) GARCH: fit on log returns and forecast mean & vol, convert mean to price estimate
        pred_garch_mean = 0.0
        pred_garch_vol = 0.0
        if arch_model is not None:
            try:
                g = GARCHWrapper(p=1, q=1, mean="Zero")
                if len(log_returns) >= 30:
                    g.fit(log_returns.ravel())
                    f = g.forecast_one()
                    pred_garch_vol = float(f["vol"])
                    last_close = close_series[-1]
                    # mean is return; project price
                    pred_garch_mean = float(last_close * np.exp(f["mean"]))
                else:
                    pred_garch_mean = float(close_series[-1])
                    pred_garch_vol = 0.0
            except Exception:
                pred_garch_mean = float(close_series[-1])
                pred_garch_vol = 0.0
        else:
            pred_garch_mean = float(close_series[-1])
            pred_garch_vol = 0.0

        # record actual
        actual_price = float(df["Close"].loc[target_date])

        # append base predictions & build meta rows
        results["date"].append(target_date)
        results["actual"].append(actual_price)
        results["pred_LSTM"].append(pred_lstm)
        results["pred_LightGBM"].append(pred_lgb)
        results["pred_HMM"].append(pred_hmm)
        results["pred_GARCH_mean"].append(pred_garch_mean)
        results["pred_GARCH_vol"].append(pred_garch_vol)

        # meta row: base preds + raw features (use last row raw features at time of prediction)
        base_row = np.array([pred_lstm, pred_lgb, pred_hmm, pred_garch_mean, pred_garch_vol], dtype=float)
        raw_features_row = df.loc[target_date].values.reshape(1, -1)  # single row (1, F_total)
        # reduce raw features to only the numeric feature columns (exclude datetime)
        meta_base_preds.append(base_row)
        meta_raw_features.append(raw_features_row.ravel())
        meta_targets.append(actual_price)

        # fit meta immediately (warmup controlled by args.warmup)
        Xb = np.vstack(meta_base_preds)  # (K, 5)
        Xr = np.vstack(meta_raw_features)  # (K, F_tot)
        y_meta = np.array(meta_targets)

        pred_ridge = None
        pred_lgb_meta = None
        if len(y_meta) > 0 and len(y_meta) > args.warmup:
            # Ridge
            ridge = RidgeMeta(alpha=1.0)
            try:
                ridge.fit(Xr, Xb, y_meta)
                pred_ridge = float(ridge.predict(Xr[-1:].reshape(1, -1), Xb[-1:].reshape(1, -1))[0])
            except Exception:
                pred_ridge = float(base_row.mean())

            # LGB meta
            if lgb is not None:
                try:
                    lgb_meta = LGBMeta()
                    lgb_meta.fit(Xr, Xb, y_meta)
                    pred_lgb_meta = float(lgb_meta.predict(Xr[-1:].reshape(1, -1), Xb[-1:].reshape(1, -1))[0])
                except Exception:
                    pred_lgb_meta = float(base_row.mean())
            else:
                pred_lgb_meta = float(base_row.mean())
        else:
            # fallback: simple average of base preds
            pred_ridge = float(base_row.mean())
            pred_lgb_meta = float(base_row.mean())

        # weighted stack: inverse RMSE weights computed on meta history if available
        weighted = float(np.average(base_row, weights=np.ones_like(base_row)))
        if len(y_meta) > 3:
            # compute simple RMSEs for each base across history
            base_preds_hist = np.vstack(meta_base_preds)  # (K,5)
            try:
                rmses = []
                for j in range(base_preds_hist.shape[1]):
                    rmses.append(rmse(y_meta, base_preds_hist[:, j]))
                inv = np.array([1.0 / (r + 1e-8) for r in rmses])
                w = inv / inv.sum()
                weighted = float(np.dot(w, base_row))
            except Exception:
                weighted = float(base_row.mean())

        stacked_ridge_preds.append(pred_ridge)
        stacked_lgb_preds.append(pred_lgb_meta)
        weighted_preds.append(weighted)

    # collate results into DataFrames and save excel
    df_out = pd.DataFrame({
        "date": results["date"],
        "actual_price": results["actual"],
        "predicted_price": results["pred_LSTM"]
    })
    df_lgb = pd.DataFrame({
        "date": results["date"],
        "actual_price": results["actual"],
        "predicted_price": results["pred_LightGBM"]
    })
    df_hmm = pd.DataFrame({
        "date": results["date"],
        "actual_price": results["actual"],
        "predicted_price": results["pred_HMM"]
    })
    df_garch = pd.DataFrame({
        "date": results["date"],
        "actual_price": results["actual"],
        "predicted_price": results["pred_GARCH_mean"]
    })
    df_stack_ridge = pd.DataFrame({
        "date": results["date"],
        "actual_price": results["actual"],
        "predicted_price": stacked_ridge_preds
    })
    df_stack_lgb = pd.DataFrame({
        "date": results["date"],
        "actual_price": results["actual"],
        "predicted_price": stacked_lgb_preds
    })
    df_weight = pd.DataFrame({
        "date": results["date"],
        "actual_price": results["actual"],
        "predicted_price": weighted_preds
    })

    # compute %difference
    def add_pct(df_):
        df_["pct_diff"] = 100.0 * (df_["predicted_price"] - df_["actual_price"]) / df_["actual_price"]
        return df_

    df_l = [df_out, df_lgb, df_hmm, df_garch, df_stack_ridge, df_stack_lgb, df_weight]
    sheet_names = ["LSTM", "LightGBM", "HMM", "GARCH", "Stacked_Ridge", "Stacked_LGBM", "Stacked_Weighted"]
    sheets = {}
    for name, df_ in zip(sheet_names, df_l):
        sheets[name] = add_pct(df_.copy())

    # Metrics sheet
    metrics = []
    for name in sheet_names:
        d = sheets[name]
        rm = rmse(d["actual_price"].values, d["predicted_price"].values)
        mae = mean_absolute_error(d["actual_price"].values, d["predicted_price"].values)
        metrics.append({"model": name, "rmse": rm, "mae": mae})
    metrics_df = pd.DataFrame(metrics)
    sheets["Metrics"] = metrics_df

    save_backtest_excel(args.backtest_out, sheets)
    print("Backtest complete. See sheets:", ", ".join(sheets.keys()))

if __name__ == "__main__":
    main()
