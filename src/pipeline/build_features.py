"""
src/pipeline/build_features.py

Fetch raw data (stock, macro, news, corporate events),
compute technical indicators, merge everything, and save the processed feature matrix.

Usage:
    python -m src.pipeline.build_features
"""
import os
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
from src.data_fetchers.corporate_events import (
    fetch_bse_announcements,
    fetch_nse_announcements,
    aggregate_daily_events,
)
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.data_fetchers.news_sentiment import fetch_and_score_news

# ---------------------------
# Paths
# ---------------------------
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROC_DIR = os.path.join(DATA_DIR, "processed")
EXTERNAL_DIR = os.path.join(DATA_DIR, "external")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(EXTERNAL_DIR, exist_ok=True)

def fetch_stock(symbol="DEEPAKNTR.NS", start="2000-01-01", end=None):
    print("📥 Fetching stock data...")
    end = end or datetime.today().strftime("%Y-%m-%d")
    df = yf.download(symbol, start=start, end=end, progress=False)
    if df.empty:
        raise ValueError(f"No stock data fetched for {symbol}. Check internet or ticker")
    # flatten columns (if multiindex)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].capitalize() for c in df.columns]
    else:
        df.columns = [str(c).capitalize() for c in df.columns]
    df.to_csv(os.path.join(RAW_DIR, "stock_deepak.csv"))
    print(f"✅ Saved stock data: {len(df)} rows, columns={list(df.columns)}")
    return df

def fetch_macro():
    print("🌍 Fetching macro data (Brent, USD/INR)...")
    def flatten(df):
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        else:
            df.columns = [str(c) for c in df.columns]
        return df
    brent = flatten(yf.download("BZ=F", start="2000-01-01", progress=False))
    if "Close" not in brent.columns:
        brent.rename(columns={brent.columns[0]: "Close"}, inplace=True)
    brent = brent[["Close"]].rename(columns={"Close": "brent_close"})
    fx = flatten(yf.download("USDINR=X", start="2000-01-01", progress=False))
    if "Close" not in fx.columns:
        fx.rename(columns={fx.columns[0]: "Close"}, inplace=True)
    fx = fx[["Close"]].rename(columns={"Close": "usd_inr"})
    macro = brent.join(fx, how="outer").ffill().bfill()
    macro.to_csv(os.path.join(RAW_DIR, "macro.csv"))
    print(f"✅ Saved macro data: {len(macro)} rows, columns={list(macro.columns)}")
    return macro

def compute_indicators(df):
    print("🧮 Computing technical indicators...")
    # normalize column names
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(c[0]).capitalize() for c in df.columns]
    else:
        df.columns = [str(c).strip().capitalize() for c in df.columns]

    # quick rename fallbacks
    rename_map = {"Adj close": "Close", "Adjclose": "Close", "Adj_close": "Close"}
    df.rename(columns=rename_map, inplace=True)

    for c in ["Open", "High", "Low", "Close", "Volume"]:
        if c not in df.columns and c.lower() in df.columns:
            df[c] = df[c.lower()]
    required = ["Open", "High", "Low", "Close", "Volume"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"❌ Required column '{c}' missing after normalization. Columns: {list(df.columns)}")

    # ensure 1D
    for c in required:
        if getattr(df[c].values, "ndim", 1) > 1:
            df[c] = df[c].values.squeeze()

    df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))
    df["pct_change"] = df["Close"].pct_change()

    try:
        import ta
        df["ind_rsi_14"] = ta.momentum.rsi(df["Close"], window=14, fillna=True)
        for win in [10, 50, 200]:
            df[f"ind_ma{win}"] = df["Close"].rolling(window=win, min_periods=1).mean()
        df["ind_ema20"] = df["Close"].ewm(span=20, adjust=False).mean()
        bb = ta.volatility.BollingerBands(close=df["Close"], window=20, window_dev=2)
        df["ind_bb_h"] = bb.bollinger_hband()
        df["ind_bb_l"] = bb.bollinger_lband()
        df["ind_mom_10"] = ta.momentum.roc(df["Close"], window=10, fillna=True)
        macd = ta.trend.MACD(df["Close"])
        df["ind_macd"] = macd.macd()
        df["ind_macd_sig"] = macd.macd_signal()
    except Exception as e:
        # fallback simple implementations
        df["ind_rsi_14"] = _rsi_fallback(df["Close"], 14)
        df["ind_ma10"] = df["Close"].rolling(10, min_periods=1).mean()
        df["ind_ma50"] = df["Close"].rolling(50, min_periods=1).mean()
        df["ind_ma200"] = df["Close"].rolling(200, min_periods=1).mean()
        df["ind_ema20"] = df["Close"].ewm(span=20, adjust=False).mean()
        ma20 = df["Close"].rolling(20, min_periods=1).mean()
        std20 = df["Close"].rolling(20, min_periods=1).std()
        df["ind_bb_h"] = ma20 + 2 * std20
        df["ind_bb_l"] = ma20 - 2 * std20
        df["ind_mom_10"] = df["Close"].pct_change(10)
        fast = df["Close"].ewm(span=12, adjust=False).mean()
        slow = df["Close"].ewm(span=26, adjust=False).mean()
        df["ind_macd"] = fast - slow
        df["ind_macd_sig"] = df["ind_macd"].ewm(span=9, adjust=False).mean()

    valid_cols = [c for c in ["Close", "log_return"] if c in df.columns]
    if not valid_cols:
        raise RuntimeError("❌ Neither 'Close' nor 'log_return' found after processing!")
    df.dropna(subset=valid_cols, inplace=True)
    print(f"✅ Indicators computed. Rows={len(df)}, Features={len(df.columns)}")
    return df

def _rsi_fallback(series, period=14):
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ma_up = up.rolling(window=period, min_periods=1).mean()
    ma_down = down.rolling(window=period, min_periods=1).mean()
    rs = ma_up / ma_down.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(0)

def merge_all():
    print("🔗 Merging all datasets...")
    stock = fetch_stock()
    stock = compute_indicators(stock)

    macro = fetch_macro()

    try:
        events_bse = fetch_bse_announcements()
        events_nse = fetch_nse_announcements()
    except Exception:
        events_bse, events_nse = None, None

    events_daily = aggregate_daily_events()
    if events_daily is None or len(events_daily) == 0:
        events_daily = pd.DataFrame(index=stock.index)

    # fetch news (call inside merge_all so imports don't execute at module import)
    daily_news_df, news_summary, raw_headlines = fetch_and_score_news(
        ticker="DEEPAKNTR.NS",
        query="Deepak Nitrite",
        days_back=30,
        max_headlines=300,
        use_finbert=False,
        verbose=True
    )

    # align indexes
    stock.index = pd.to_datetime(stock.index)
    macro.index = pd.to_datetime(macro.index)
    try:
        events_daily.index = pd.to_datetime(events_daily.index)
    except Exception:
        events_daily = pd.DataFrame(index=stock.index)

    # prepare news DataFrame aligned to stock
    if daily_news_df is None or daily_news_df.empty:
        news = pd.DataFrame(index=stock.index, data={"news_compound": 0.0})
    else:
        daily_news_df.index = pd.to_datetime(daily_news_df.index)
        news = daily_news_df[["news_compound"]].reindex(stock.index, method="ffill").fillna(0.0)

    # join (make sure macro has same index level)
    macro = macro.reindex(stock.index, method="ffill").fillna(method="bfill")
    try:
        df = stock.join(macro, how="left").join(events_daily, how="left").join(news, how="left")
    except Exception:
        # safe fallback: merge column-wise
        df = stock.copy()
        for c in macro.columns:
            df[c] = macro.reindex(stock.index)[c].values
        df["news_compound"] = news["news_compound"].values

    df = df.ffill().bfill()

    if "Close" not in df.columns:
        raise RuntimeError("Merged feature matrix missing 'Close' column; aborting.")

    out_path = os.path.join(PROC_DIR, "feature_matrix.csv")
    df.to_csv(out_path)
    print(f"✅ Final feature matrix saved: {len(df)} rows → {out_path}")
    # save short news summary for reporting
    try:
        with open(os.path.join(EXTERNAL_DIR, "news_summary.txt"), "w", encoding="utf-8") as f:
            f.write(news_summary or "")
    except Exception:
        pass

def main():
    print("=" * 80)
    print("🏗️  Building Deepak Nitrite feature matrix...")
    print("=" * 80)
    merge_all()
    print("✅ All features built successfully!")

if __name__ == "__main__":
    main()
