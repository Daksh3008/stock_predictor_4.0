# src/pipeline/backtest.py
"""
Backtest orchestrator:
 - trains base models (LSTM via existing run_experiment, LightGBM, HMM, GARCH) on training data up to cutoff_date
 - produces rolling predictions from backtest_start (inclusive) to end of feature_matrix
 - saves results to Excel with required sheets

Usage:
    python -m src.pipeline.backtest --cutoff 2025-09-30 --start 2025-10-01 --out data/backtest/backtest_data.xlsx
"""
import os
import argparse
import pandas as pd
import numpy as np
from datetime import datetime
import joblib

from src.utils.io import ensure_dir, save_dataframe
from src.models.lightgbm_wrapper import LightGBMWrapper
from src.models.hmm_wrapper import HMMWrapper
from src.models.garch_wrapper import GARCHWrapper

from src.models.lstm_predictor import LSTMPredictor

lstm = LSTMPredictor(
    checkpoint_path="models/best.pt",
    scaler_path="models/feature_scaler.joblib",
    feature_cols=feature_cols,
    seq_len=SEQ_LEN,
)

lstm_results = lstm.rolling_predict(
    df=feature_df,
    start_date="2025-10-01",
    end_date="2025-11-14"
)



# meta learner
from src.train.meta_learner import method1_time_series_oof, method2_lag_stacking, save_meta_model

def parse_date(s):
    return pd.to_datetime(s).tz_localize(None)

def build_backtest(args):
    proc_csv = os.path.join("data", "processed", "feature_matrix.csv")
    df = pd.read_csv(proc_csv, index_col=0, parse_dates=True)
    df = df.ffill().bfill()

    cutoff = pd.to_datetime(args.cutoff)
    start = pd.to_datetime(args.start)

    # ensure cutoff < start
    if cutoff >= start:
        raise ValueError("cutoff must be before backtest start date")

    # find integer index positions
    dates = df.index
    if start not in dates or cutoff not in dates:
        # allow nearest
        cutoff_idx = np.searchsorted(dates, cutoff) - 1
        start_idx = np.searchsorted(dates, start)
    else:
        cutoff_idx = list(dates).index(cutoff)
        start_idx = list(dates).index(start)

    close = df["Close"]

    # 1) LSTM: call run_experiment to train on data up to cutoff
    results_store = {}
    if args.use_lstm and LSTM_AVAILABLE:
        print("Training LSTM using existing experiment_runner...")
        # prepare a tiny config override: call run_experiment with processed_csv and val_fraction small
        res = run_experiment(processed_csv=proc_csv, seq_len=args.seq_len, pred_horizon=args.pred_horizon,
                             hidden=args.hidden, layers=args.layers, dropout=args.dropout,
                             bidirectional=args.bidirectional, epochs=args.epochs, batch=args.batch,
                             lr=args.lr, save_dir=args.save_dir, val_fraction=args.val_fraction)
        # run_experiment will save a models/best.pt and scaler etc; but for backtest, we need rolling preds
        # We'll load model and perform rolling predictions using saved checkpoint via predict pipeline if available.
        # For simplicity, we will call the predict script in a rolling loop is heavy; instead, we instruct user to reuse LSTM OOF via the saved checkpoint.
        print("LSTM training finished. Please use the saved checkpoint for LSTM rolling predictions (not automated here).")
    else:
        print("Skipping LSTM (not available or disabled).")

    # 2) LightGBM: train on windows up to cutoff_idx and predict rolling forward
    print("Training LightGBM on data up to cutoff...")
    feat_cols = [c for c in df.columns if c != "Close"]
    X_train = df.loc[:cutoff, feat_cols]
    y_train = df.loc[:cutoff, "Close"]
    lgb_wrapper = LightGBMWrapper()
    lgb_wrapper.fit(X_train, y_train)
    # rolling predictions: for each day t from start_idx to end-1, train on data up to t-1 and predict t
    lgb_results = []
    for i in range(start_idx, len(df)):
        train_X = df.iloc[:i][feat_cols]
        train_y = df.iloc[:i]["Close"]
        if len(train_X) < 10:
            lgb_pred = np.nan
        else:
            model = LightGBMWrapper()
            model.fit(train_X, train_y)
            Xpred = df.iloc[i:i+1][feat_cols]
            lgb_pred = float(model.predict(Xpred).iloc[0])
        actual = float(df["Close"].iloc[i])
        lgb_results.append({"date": df.index[i], "actual_price": actual, "predicted_price": lgb_pred})
    lgb_df = pd.DataFrame(lgb_results).set_index("date")
    results_store["LightGBM"] = lgb_df

    # 3) HMM rolling
    print("Running HMM rolling predictions...")
    hmm = HMMWrapper(n_components=3)
    hmm_df = hmm.rolling_predict(close, start_idx)
    results_store["HMM"] = hmm_df

    # 4) GARCH rolling
    print("Running GARCH rolling predictions...")
    garch = GARCHWrapper(p=1, q=1)
    garch_df = garch.rolling_predict(close, start_idx)
    results_store["GARCH"] = garch_df

    # 5) Build stacking inputs: collect base model preds as series aligned to df index
    preds_df = pd.DataFrame(index=df.index)
    for name, res_df in results_store.items():
        s = pd.Series(np.nan, index=df.index, name=name)
        s.loc[res_df.index] = res_df["predicted_price"]
        preds_df[name] = s

    # trim to backtest window
    backtest_idx = df.index[start_idx:]
    y_back = df.loc[backtest_idx, "Close"]

    # method2 (lag stacking) first (priority B)
    print("Training meta learner: method2 (lag-based stacking)")
    meta2_model, meta2_feats = method2_lag_stacking({c: preds_df[c] for c in preds_df.columns}, y_back, lags=[1,2,3])
    # produce stacked predictions
    meta2_X = meta2_feats.loc[backtest_idx]
    stacked2_preds = pd.Series(meta2_model.predict(meta2_X.values), index=backtest_idx, name="predicted_price")
    stacked2_df = pd.DataFrame({"actual_price": y_back, "predicted_price": stacked2_preds})
    results_store["Stacked_Method2"] = stacked2_df

    # method1 (time-series OOF stacking)
    print("Training meta learner: method1 (time-series OOF stacking)")
    meta1_model, meta1_df, oof_series = method1_time_series_oof({c: preds_df[c].reindex(backtest_idx) for c in preds_df.columns}, y_back)
    stacked1_df = pd.DataFrame({"actual_price": y_back, "predicted_price": pd.Series(meta1_model.predict(meta1_df.loc[backtest_idx].values), index=backtest_idx)})
    results_store["Stacked_Method1"] = stacked1_df

    # Save to Excel with requested sheets
    out_path = args.out
    ensure_dir(os.path.dirname(out_path))
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        # write each base model sheet
        for name in ["LSTM", "LightGBM", "HMM", "GARCH"]:
            df_out = results_store.get(name)
            if df_out is None:
                # create empty frame aligned to backtest
                df_out = pd.DataFrame({"actual_price": y_back, "predicted_price": np.nan}, index=backtest_idx)
            df_sheet = df_out.copy()
            df_sheet["%difference"] = (df_sheet["predicted_price"] - df_sheet["actual_price"]) / df_sheet["actual_price"] * 100.0
            df_sheet.reset_index().rename(columns={"index":"date"}).to_excel(writer, sheet_name=name, index=False)
        # stacked sheets
        for idx_name in ["Stacked_Method2", "Stacked_Method1"]:
            df_out = results_store[idx_name]
            df_sheet = df_out.copy()
            df_sheet["%difference"] = (df_sheet["predicted_price"] - df_sheet["actual_price"]) / df_sheet["actual_price"] * 100.0
            df_sheet.reset_index().rename(columns={"index":"date"}).to_excel(writer, sheet_name=idx_name, index=False)

    print(f"Backtest saved to {out_path}")
    return out_path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cutoff", required=True, help="cutoff date (inclusive) for training (YYYY-MM-DD)")
    parser.add_argument("--start", required=True, help="backtest start date (YYYY-MM-DD)")
    parser.add_argument("--out", default="data/backtest/backtest_data.xlsx", help="output excel path")
    parser.add_argument("--seq_len", type=int, default=60)
    parser.add_argument("--pred_horizon", type=int, default=1)
    parser.add_argument("--use_lstm", action="store_true", help="Train LSTM via run_experiment if available")
    # lightgbm/lstm hyperparams (defaults)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--bidirectional", action="store_true")
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--save_dir", default="models")
    args = parser.parse_args()
    build_backtest(args)

if __name__ == "__main__":
    main()
