# src/train/experiment_runner.py
"""
Train runner for LSTM+Attention model.
Saves:
 - models/feature_scaler.joblib  (StandardScaler)
 - models/best.pt                (model_state only + meta)
 - models/feature_correlation_report.txt
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import joblib
from sklearn.preprocessing import StandardScaler
from datetime import datetime

from src.models.lstm_model import LSTMForecast

def sliding_windows(data: np.ndarray, seq_len: int, pred_horizon: int):
    """
    data: (N, F)
    returns X: (num_samples, seq_len, F), y: (num_samples,)
    where for sample i, X uses rows [i : i+seq_len] and y is Close at i+seq_len-1+pred_horizon
    """
    N = data.shape[0]
    X_list, y_list = [], []
    for start in range(0, N - seq_len - pred_horizon + 1):
        X = data[start:start + seq_len]
        y = data[start + seq_len - 1 + pred_horizon, 0]  # assume Close is first column in passed matrix when building y
        X_list.append(X)
        y_list.append(y)
    if len(X_list) == 0:
        return np.empty((0, seq_len, data.shape[1])), np.empty((0,))
    return np.stack(X_list), np.array(y_list)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot != 0 else 0.0
    da = float(np.mean(np.sign(np.diff(y_true)) == np.sign(np.diff(y_pred)))) if len(y_true) > 1 else 0.0
    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2, "directional_accuracy": da}


def run_experiment(
    processed_csv='data/processed/feature_matrix.csv',
    feature_cols=None,
    seq_len=60,
    pred_horizon=1,
    hidden=128,
    layers=2,
    dropout=0.2,
    bidirectional=False,
    epochs=20,
    batch=64,
    lr=1e-3,
    save_dir='models',
    val_fraction=0.2,
    device='cpu'
):
    os.makedirs(save_dir, exist_ok=True)

    df = pd.read_csv(processed_csv, index_col=0, parse_dates=True)
    df = df.ffill().bfill()

    # default feature columns: all except Close (we keep Close as target index 0)
    if feature_cols is None:
        # keep Close as first column for convenience when building y in sliding_windows
        cols = df.columns.tolist()
        if "Close" in cols:
            cols = ["Close"] + [c for c in cols if c != "Close"]
        feature_cols = cols
    else:
        # ensure "Close" is included first
        if "Close" in df.columns and feature_cols[0] != "Close":
            feature_cols = ["Close"] + [c for c in feature_cols if c != "Close"]

    data = df[feature_cols].values  # shape (N, F)
    N = data.shape[0]

    # Build sliding windows
    X_all, y_all = sliding_windows(data, seq_len, pred_horizon)
    if X_all.shape[0] == 0:
        raise RuntimeError("Not enough rows for given seq_len/pred_horizon combination.")

    # Train/val split (time-based)
    split_idx = int(X_all.shape[0] * (1.0 - val_fraction))
    X_train, X_val = X_all[:split_idx], X_all[split_idx:]
    y_train, y_val = y_all[:split_idx], y_all[split_idx:]

    # Fit scaler on training (flatten features)
    nsamples, T, F = X_train.shape
    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, F))
    # Save scaler
    scaler_path = os.path.join(save_dir, "feature_scaler.joblib")
    joblib.dump(scaler, scaler_path)

    # Transform datasets
    X_train_s = scaler.transform(X_train.reshape(-1, F)).reshape(nsamples, T, F)
    X_val_s = scaler.transform(X_val.reshape(-1, F)).reshape(X_val.shape[0], T, F)

    # Torch tensors
    Xtr = torch.tensor(X_train_s, dtype=torch.float32)
    ytr = torch.tensor(y_train, dtype=torch.float32)
    Xvl = torch.tensor(X_val_s, dtype=torch.float32)
    yvl = torch.tensor(y_val, dtype=torch.float32)

    train_ds = torch.utils.data.TensorDataset(Xtr, ytr)
    val_ds = torch.utils.data.TensorDataset(Xvl, yvl)

    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False, drop_last=False)

    device = torch.device(device)
    model = LSTMForecast(
        input_dim=F,
        hidden_dim=hidden,
        num_layers=layers,
        dropout=dropout,
        bidirectional=bidirectional
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_path = os.path.join(save_dir, "best.pt")
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            out, _ = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        # validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                out, _ = model(xb)
                loss = loss_fn(out, yb)
                val_losses.append(loss.item())

        train_loss = float(np.mean(train_losses)) if train_losses else 0.0
        val_loss = float(np.mean(val_losses)) if val_losses else 0.0
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(f"Epoch {epoch:03d} | Train MSE={train_loss:.6f} Val MSE={val_loss:.6f}")

        # save best
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model_state": model.state_dict(), "meta": {"feature_cols": feature_cols, "seq_len": seq_len, "pred_horizon": pred_horizon, "hidden": hidden, "layers": layers}}, best_path)

    # final evaluation on val set (aggregate)
    model.load_state_dict(torch.load(best_path, map_location=device)["model_state"])
    model.eval()
    with torch.no_grad():
        preds = []
        trues = []
        for xb, yb in val_loader:
            xb = xb.to(device)
            out, _ = model(xb)
            preds.append(out.cpu().numpy())
            trues.append(yb.cpu().numpy())
        preds = np.concatenate(preds).ravel()
        trues = np.concatenate(trues).ravel()

    metrics = compute_metrics(trues, preds)

    # Save correlation report (simple)
    corr = pd.DataFrame(df[feature_cols]).corr()["Close"].sort_values(ascending=False)
    report_path = os.path.join(save_dir, "feature_correlation_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Feature correlations with Close (descending):\n")
        f.write(corr.to_string())

    # Save training metadata
    meta_path = os.path.join(save_dir, "training_history.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "history": history, "saved_at": datetime.utcnow().isoformat()}, f, indent=2)

    return {"checkpoint": best_path, "metrics": metrics, "report": report_path, "scaler": scaler_path}
