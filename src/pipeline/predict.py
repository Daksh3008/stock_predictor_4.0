# src/pipeline/predict.py
"""
Load trained LSTM+Attention, scaler, predict for latest window,
and print a plain-English, client-friendly narrative that includes:
 - predicted price & 95% CI
 - macro context (brent, usd_inr)
 - micro/technical context (RSI, MAs)
 - news summary (from data/external/news_summary.txt)
 - short explanation in simple English
"""

import os
import sys
import joblib
import json
import numpy as np
import pandas as pd
import torch
from datetime import datetime, timedelta
from src.models.lstm_model import LSTMForecast

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_DIR = os.path.join(ROOT, "models")
DATA_DIR = os.path.join(ROOT, "data")
PROC_DIR = os.path.join(DATA_DIR, "processed")
EXTERNAL_DIR = os.path.join(DATA_DIR, "external")

MODEL_PATH = os.path.join(MODEL_DIR, "best.pt")
SCALER_PATH = os.path.join(MODEL_DIR, "feature_scaler.joblib")
FEATURE_MATRIX = os.path.join(PROC_DIR, "feature_matrix.csv")
NEWS_SUMMARY_TXT = os.path.join(EXTERNAL_DIR, "news_summary.txt")

SEQ_LEN_DEFAULT = 60


def load_model_and_meta(model_path=MODEL_PATH, device="cpu"):
    if not os.path.exists(model_path):
        raise FileNotFoundError("Model checkpoint not found. Train first.")
    ckpt = torch.load(model_path, map_location=device)
    meta = ckpt.get("meta", {})
    model_state = ckpt.get("model_state", ckpt)
    feature_cols = meta.get("feature_cols", None)
    seq_len = meta.get("seq_len", SEQ_LEN_DEFAULT)
    # instantiate model
    hidden = meta.get("hidden", 128)
    layers = meta.get("layers", 2)
    bidirectional = meta.get("bidirectional", False)

    dummy_input_dim = None
    if feature_cols:
        dummy_input_dim = len(feature_cols)
    else:
        # fallback: load the feature matrix to infer dims
        df = pd.read_csv(FEATURE_MATRIX, index_col=0, parse_dates=True)
        dummy_input_dim = df.shape[1]
        feature_cols = df.columns.tolist()

    model = LSTMForecast(
        input_dim=dummy_input_dim,
        hidden_dim=hidden,
        num_layers=layers,
        bidirectional=bidirectional,
    )

    # support checkpoints that either contain pure state_dict or wrapped dict
    try:
        model.load_state_dict(model_state)
    except Exception as e:
        # try common wrapper keys
        if isinstance(model_state, dict) and "model_state_dict" in model_state:
            model.load_state_dict(model_state["model_state_dict"])
        elif isinstance(model_state, dict) and "state_dict" in model_state:
            model.load_state_dict(model_state["state_dict"])
        else:
            raise

    model.eval()
    return model, feature_cols, seq_len


def load_scaler(path=SCALER_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError("Scaler file not found. Retrain or ensure models/feature_scaler.joblib exists.")
    return joblib.load(path)


def load_news_summary(days_back: int = 60, max_headlines: int = 8):
    """
    Returns:
      - readable news summary (str)
      - list of top filtered headlines (List[str])
    """
    csv_path = os.path.join(EXTERNAL_DIR, "news_sentiment.csv")
    json_path = os.path.join(EXTERNAL_DIR, "recent_headlines.json")

    if not os.path.exists(csv_path) or not os.path.exists(json_path):
        return "No news found.", []

    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    try:
        headlines = json.load(open(json_path, "r", encoding="utf-8"))
    except Exception:
        headlines = []

    # Filter last `days_back`
    cutoff = datetime.now() - timedelta(days=days_back)
    recent = df[df.index >= cutoff]

    if recent.empty:
        return "No news found.", []

    # average sentiment
    avg_sent = recent["news_compound"].mean()
    tone = (
        "strongly positive" if avg_sent > 0.35 else
        "positive" if avg_sent > 0.15 else
        "neutral" if avg_sent > -0.15 else
        "negative" if avg_sent > -0.35 else
        "strongly negative"
    )

    # pick top headlines by vader score (if available) or by presence
    df_h = pd.DataFrame(headlines)
    if not df_h.empty and "datetime" in df_h.columns:
        df_h["date"] = pd.to_datetime(df_h["datetime"], errors="coerce")
        df_h = df_h.sort_values("date", ascending=False)
    # ensure vader column usage if present
    if "vader" in df_h.columns:
        df_h = df_h.sort_values("vader", ascending=False)

    # keep only headlines within cutoff
    if "date" in df_h.columns:
        df_h = df_h[df_h["date"] >= cutoff]

    top_news = df_h.head(max_headlines)["headline"].tolist() if not df_h.empty else []

    summary = (
        f"Over the last {days_back} days, overall sentiment for Deepak Nitrite has been {tone} "
        f"(avg score {avg_sent:.2f}). Here are major headlines that shaped investor perception recently:"
    )

    return summary, top_news


def format_currency(x):
    return f"₹{x:,.2f}"


def simple_explain_macro(brent, usd_inr):
    lines = []
    if not pd.isna(brent):
        lines.append(f"Crude oil recently closed near ${brent:.2f}/bbl — higher crude usually raises input costs for chemical firms.")
    if not pd.isna(usd_inr):
        currency_desc = "rupee weak" if usd_inr > 82 else "rupee strong" if usd_inr < 75 else "a relatively stable currency"
        lines.append(f"USD/INR at {usd_inr:.2f} means {currency_desc} — currency movements affect import costs.")
    return " ".join(lines)


def simple_explain_technical(df):
    s = []
    # RSI
    if "ind_rsi_14" in df.columns:
        rsi = df["ind_rsi_14"].iloc[-1]
        if pd.notna(rsi):
            if rsi > 70:
                s.append(f"RSI ({rsi:.1f}) indicates the stock is overbought — short-term pullback risk.")
            elif rsi < 30:
                s.append(f"RSI ({rsi:.1f}) indicates oversold conditions — possible short-term recovery.")
            else:
                s.append(f"RSI ({rsi:.1f}) indicates neutral momentum.")
    # moving averages
    for ma in ["ind_ma10", "ind_ma50", "ind_ma200"]:
        if ma in df.columns:
            try:
                s.append(f"{ma.upper()} = {df[ma].iloc[-1]:.2f}")
            except Exception:
                pass
    return " ".join(s)


def main():
    print("=" * 80)
    print("🔮 Predicting Deepak Nitrite price (LSTM + Attention)")
    print("=" * 80)

    # load model + scaler + data
    model, feature_cols, seq_len = load_model_and_meta(MODEL_PATH)
    scaler = load_scaler(SCALER_PATH)

    df = pd.read_csv(FEATURE_MATRIX, index_col=0, parse_dates=True)
    df = df.ffill().bfill()

    # ensure feature_cols present
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        print("❌ Feature mismatch: missing columns:", missing)
        sys.exit(1)

    # Extract macro & technical values early and safely
    brent = df["brent_close"].iloc[-1] if "brent_close" in df.columns else np.nan
    usd_inr = df["usd_inr"].iloc[-1] if "usd_inr" in df.columns else np.nan
    rsi = df["ind_rsi_14"].iloc[-1] if "ind_rsi_14" in df.columns else np.nan

    # prepare last window
    seq_len = int(seq_len)
    X_raw = df[feature_cols].values[-seq_len:, :]  # (seq_len, F)
    # scale using scaler (scaler expects 2D flattened)
    F = X_raw.shape[1]
    X_scaled = scaler.transform(X_raw.reshape(-1, F)).reshape(1, seq_len, F)

    x_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    with torch.no_grad():
        # model expected to return (pred, optional_attn)
        out = model(x_tensor)
        if isinstance(out, tuple) or isinstance(out, list):
            pred, _ = out[0], out[1] if len(out) > 1 else (out[0], None)
            # in case pred is tensor inside tuple/list
            if isinstance(pred, (tuple, list)):
                pred = pred[0]
        else:
            pred = out
    try:
        pred = float(pred.item())
    except Exception:
        pred = float(pred)

    # compute simple historical std-based CI
    recent_std = df["Close"].pct_change().rolling(window=seq_len).std().dropna()
    if len(recent_std) > 0 and pd.notna(recent_std.iloc[-1]):
        std_price = recent_std.iloc[-1] * df["Close"].iloc[-1]
    else:
        std_price = (df["Close"].pct_change().std() or 0.0) * df["Close"].iloc[-1]
    lower = pred - 1.96 * (std_price if not np.isnan(std_price) else 1.0)
    upper = pred + 1.96 * (std_price if not np.isnan(std_price) else 1.0)

    # Correlation summary (top features)
    # guard if DataFrame too small
    try:
        corr = df.corr()["Close"].drop("Close").abs().sort_values(ascending=False).head(8)
    except Exception:
        corr = pd.Series(dtype=float)
    corr_df = corr.reset_index().rename(columns={"index": "feature", "Close": "abs_corr"}) if not corr.empty else pd.DataFrame(columns=["feature", "abs_corr"])

    # Load news summary ONCE (unpack tuple)
    news_summary, top_headlines = load_news_summary()

    macro_txt = simple_explain_macro(brent, usd_inr)
    tech_txt = simple_explain_technical(df)

    # --- Plain English Output ---
    print()
    print("🧾 Executive Market Overview")
    print("-" * 60)
    print(f"Our model estimates Deepak Nitrite’s share price around {format_currency(pred)}")
    print(f"95% confidence range: {format_currency(lower)} — {format_currency(upper)}")
    print()
    print("🌍 Macro Context")
    print("-" * 60)
    print(macro_txt if macro_txt else "No macro signals available.")
    print()
    print("📈 Technical / Micro Context")
    print("-" * 60)
    print(tech_txt if tech_txt else "No technical indicators available.")
    print()

    print("\n News Summary (Last 60 days)")
    print("---------------------------------------------------------------------------")
    print(news_summary)

    if len(top_headlines):
        print("\nMajor recent news:")
        for i, h in enumerate(top_headlines, 1):
            print(f" {i}. {h}")
    else:
        print("No company-specific news found recently.")

    print()
    print("🔎 Top correlated features with price (past data)")
    for _, row in corr_df.iterrows():
        # handle missing abs_corr key name if necessary
        val = row.get("abs_corr", None) if "abs_corr" in row else row.get("Close", None)
        print(f" • {row['feature']} → correlation (abs) = {val:.2f}" if val is not None else f" • {row['feature']}")

    print()
    # short actionable sentence in plain english
    explanation = []
    ns_lower = news_summary.lower() if isinstance(news_summary, str) else ""
    if any(k in ns_lower for k in ("blast", "fire", "accident", "explosion", "closure")):
        explanation.append("Recent news contains company-specific incidents that could materially affect operations — monitor closely.")
    if "oversold" in tech_txt.lower():
        explanation.append("Technical indicators show possible short-term recovery.")
    if len(explanation) == 0:
        explanation = ["No strong immediate signals from news or technicals — monitor macro and earnings updates."]

    # Build final plain-English points (pe)
    pe = []

    # crude oil effect
    if not pd.isna(brent) and "brent_close" in df.columns:
        try:
            recent_brent_avg = df["brent_close"].tail(60).mean()
            if pd.notna(recent_brent_avg) and brent > recent_brent_avg:
                pe.append("Crude oil prices have been rising recently, which typically increases input costs for chemical companies like Deepak Nitrite.")
            else:
                pe.append("Crude oil prices have been easing or stable, which may provide margin relief for Deepak Nitrite.")
        except Exception:
            pass

    # USD/INR effect
    if not pd.isna(usd_inr) and "usd_inr" in df.columns:
        try:
            recent_fx_avg = df["usd_inr"].tail(60).mean()
            if pd.notna(recent_fx_avg) and usd_inr > recent_fx_avg:
                pe.append("The rupee has weakened against the dollar recently, increasing import costs for raw materials.")
            else:
                pe.append("A stronger or stable rupee lowers input costs and can improve profitability.")
        except Exception:
            pass

    # News sentiment effect
    if "positive" in ns_lower:
        pe.append("Recent news sentiment has been supportive, with several positive developments reported.")
    elif "negative" in ns_lower:
        pe.append("Recent news flow has been negative, indicating caution among investors.")
    else:
        pe.append("Recent news sentiment has been fairly neutral.")

    # Technicals
    if pd.notna(rsi):
        if rsi > 70:
            pe.append("RSI indicates the stock may be overbought in the short term.")
        elif rsi < 30:
            pe.append("RSI indicates the stock may be oversold and could see a bounce.")
        else:
            pe.append("Momentum indicators show a neutral positioning.")
    else:
        pe.append("Technical momentum data is unavailable.")

    # Print all plain-English points
    print("Overall Summary:")
    for p in pe:
        print("• " + p)

    print("=" * 80)


if __name__ == "__main__":
    main()
