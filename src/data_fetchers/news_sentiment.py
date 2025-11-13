"""
src/data_fetchers/news_sentiment.py

Lightweight, robust news headline fetcher and sentiment scorer.
Defaults to VADER-only mode (FinBERT disabled by default to avoid HF network/timeouts).
Returns: (daily_df, summary_text, raw_headlines)
"""
from typing import List, Tuple, Dict, Optional
import os
import re
import time
import json
from datetime import datetime, timedelta
import requests
import pandas as pd
import numpy as np
import feedparser
from urllib.parse import quote_plus
from bs4 import BeautifulSoup

# ---------------------------
# Paths
# ---------------------------
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXTERNAL_DIR = os.path.join(ROOT, "data", "external")
os.makedirs(EXTERNAL_DIR, exist_ok=True)
SENTIMENT_CSV = os.path.join(EXTERNAL_DIR, "news_sentiment.csv")
HEADLINES_JSON = os.path.join(EXTERNAL_DIR, "recent_headlines.json")

from rapidfuzz import fuzz

KEYWORDS_STRICT = [
    "deepak nitrite", "deepak nitrate", "deepak nitrite", "deepak nitrite limited",
    "deepak nitrite share", "deepak nitrite stock", "deepak nitrite ltd",
    "deepak nitrite shares", "deepak nitrite stock price", "deepak fertilisers",
    "deepakntr", "deepak group", "brent crude", "crude", "oil", "currency", "rupee"
]

KEYWORDS_CONTEXT = [
    "profit", "loss", "revenue", "increase", "decrease", "drop", "rise",
    "results", "quarter", "expansion", "blasts", "malfunction",
    "problems", "q1", "q2", "q3", "q4", "share", "stock",
    "price", "market", "cap", "capitalisation", "plant", "fire",
    "shutdown", "capacity", "board", "dividend", "announcement", "nse", "bse" 
]

def headline_matches_company(text: str) -> bool:
    """ Return True only if headline is about Deepak Nitrite """

    t = text.lower()

    #strict keywords
    for kw in KEYWORDS_STRICT:
        if kw in t:
            return True
    
    # Fuzzy similarity
    if fuzz.partial_ratio(t, "deepak nitrite") >=75:
        return True
    
    # Context keywords + partial match
    for kw in KEYWORDS_CONTEXT:
        if kw in t and ("deepak" in t or "nitrite" in t or fuzz.partial_ratio(t, "deepak") > 60):
            return True
    
    return False





# ---------------------------
# Sentiment tools
# ---------------------------
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except Exception:
    VADER_AVAILABLE = False

# By default DO NOT try to load transformers/FinBERT (avoids HF timeouts).
# To enable later, set THIS flag to True and ensure you have network + transformers installed.
ENABLE_FINBERT = False
TRANSFORMERS_AVAILABLE = False
_finbert_pipeline = None
if ENABLE_FINBERT:
    try:
        from transformers import pipeline
        TRANSFORMERS_AVAILABLE = True
        FINBERT_MODEL_NAME = "yiyanghkust/finbert-tone"
        try:
            _finbert_pipeline = pipeline("sentiment-analysis", model=FINBERT_MODEL_NAME)
        except Exception:
            _finbert_pipeline = None
    except Exception:
        TRANSFORMERS_AVAILABLE = False
        _finbert_pipeline = None

_vader = SentimentIntensityAnalyzer() if VADER_AVAILABLE else None

# ---------------------------
# Helpers
# ---------------------------
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

def _safe_request(url: str, timeout: int = 10) -> Optional[str]:
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout)
        if r.status_code == 200:
            return r.text
        return None
    except Exception:
        return None

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text.strip())

# ---------------------------
# Fetchers
# ---------------------------
def fetch_yahoo_headlines(ticker: str, limit: int = 50) -> List[Dict]:
    results = []
    url = f"https://finance.yahoo.com/quote/{ticker}/news?p={ticker}"
    html = _safe_request(url)
    if not html:
        return results
    soup = BeautifulSoup(html, "lxml")
    items = soup.select("h3 a")
    seen = set()
    for a in items:
        if len(results) >= limit:
            break
        headline = a.get_text(strip=True)
        href = a.get("href")
        if not headline or not href:
            continue
        if headline.lower() in seen:
            continue
        seen.add(headline.lower())
        if href.startswith("/"):
            href = "https://finance.yahoo.com" + href
        # Yahoo sometimes doesn't include exact datetime; use now as fallback
        dt = datetime.utcnow()
        parent = a.find_parent("li")
        if parent:
            time_tag = parent.find("time")
            if time_tag and time_tag.has_attr("datetime"):
                try:
                    dt = pd.to_datetime(time_tag["datetime"], utc=True).tz_convert(None)
                except Exception:
                    dt = datetime.utcnow()
        results.append({"headline": headline, "datetime": dt, "url": href})
    return results

def fetch_google_news_rss(query: str, limit: int = 50) -> pd.DataFrame:
    safe_q = quote_plus(query + " when:30d")
    rss_url = f"https://news.google.com/rss/search?q={safe_q}&hl=en&gl=IN&ceid=IN:en"
    try:
        feed = feedparser.parse(rss_url)
    except Exception:
        return pd.DataFrame(columns=["headline", "datetime", "url"])
    records = []
    for entry in getattr(feed, "entries", [])[:limit]:
        title = entry.get("title", "").strip()
        link = entry.get("link", "")
        published = entry.get("published", entry.get("updated", None))
        try:
            dt = pd.to_datetime(published, errors="coerce", utc=True)
            if pd.isna(dt):
                dt = datetime.utcnow()
            else:
                dt = dt.tz_convert(None)
        except Exception:
            dt = datetime.utcnow()
        if title:
            records.append({"headline": title, "datetime": dt, "url": link})
    df = pd.DataFrame(records)
    return df

def fetch_moneycontrol_headlines(company_slug: str, limit: int = 50) -> List[Dict]:
    results = []
    url = f"https://www.moneycontrol.com/news/tags/{company_slug}.html"
    html = _safe_request(url)
    if not html:
        return results
    soup = BeautifulSoup(html, "lxml")
    cards = soup.select("div.article") or soup.select("li")
    for c in cards[:limit]:
        a = c.find("a")
        if not a:
            continue
        headline = a.get_text(strip=True)
        href = a.get("href") or ""
        dt = datetime.utcnow()
        results.append({"headline": headline, "datetime": dt, "url": href})
    return results

# ---------------------------
# Scorers
# ---------------------------
def score_vader(text: str) -> float:
    if not VADER_AVAILABLE or _vader is None:
        return np.nan
    return float(_vader.polarity_scores(text).get("compound", 0.0))

def score_finbert(text: str) -> Dict[str, float]:
    if _finbert_pipeline is None:
        return {"positive": np.nan, "neutral": np.nan, "negative": np.nan}
    try:
        out = _finbert_pipeline(text[:512])
        if isinstance(out, list) and len(out) > 0:
            lab = out[0].get("label", "").lower()
            score = float(out[0].get("score", 0.0))
            if lab == "positive":
                return {"positive": score, "neutral": 0.0, "negative": 1 - score}
            elif lab == "negative":
                return {"positive": 0.0, "neutral": 0.0, "negative": score}
            else:
                return {"positive": 0.0, "neutral": score, "negative": 1 - score}
    except Exception:
        pass
    return {"positive": np.nan, "neutral": np.nan, "negative": np.nan}

# ---------------------------
# Aggregation + save
# ---------------------------
def compute_daily_aggregates(records: List[Dict]) -> pd.DataFrame:
    if len(records) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["datetime"]).dt.date
    agg = df.groupby("date").agg(
        count=("headline", "count"),
        vader_mean=("vader", "mean"),
        fin_pos_mean=("finbert_pos", "mean"),
        fin_neu_mean=("finbert_neu", "mean"),
        fin_neg_mean=("finbert_neg", "mean"),
    ).reset_index()
    def compound_row(row):
        if not np.isnan(row["fin_pos_mean"]) and not np.isnan(row["fin_neg_mean"]):
            return float(row["fin_pos_mean"] - row["fin_neg_mean"])
        elif not np.isnan(row["vader_mean"]):
            return float(row["vader_mean"])
        else:
            return 0.0
    agg["news_compound"] = agg.apply(compound_row, axis=1)
    agg["date"] = pd.to_datetime(agg["date"])
    agg = agg.set_index("date").sort_index()
    return agg

def save_headlines_json(records: List[Dict], path: str = HEADLINES_JSON):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(records, f, default=str, ensure_ascii=False, indent=2)
    except Exception:
        pass

def save_daily_csv(df: pd.DataFrame, path: str = SENTIMENT_CSV):
    if df is None or df.empty:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        existing = pd.read_csv(path, index_col=0, parse_dates=True)
        merged = pd.concat([existing, df[~df.index.isin(existing.index)]])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    else:
        merged = df
    merged.to_csv(path)
    print(f"✅ Saved news sentiment daily aggregates → {path}")

# ---------------------------
# Main
# ---------------------------
def fetch_and_score_news(
    ticker: str = "DEEPAKNTR.NS",
    query: Optional[str] = None,
    days_back: int = 30,
    max_headlines: int = 200,
    use_finbert: bool = False,
    verbose: bool = False,
) -> Tuple[pd.DataFrame, str, List[Dict]]:
    query = query or ticker
    records: List[Dict] = []

    if verbose:
        print("🔎 Fetching from Yahoo Finance...")
    records.extend(fetch_yahoo_headlines(ticker, limit=max_headlines))

    if len(records) < 5 and verbose:
        print("🔎 Trying Google RSS fallback...")
    if len(records) < 5:
        rss_df = fetch_google_news_rss(query, limit=max_headlines)
        if not rss_df.empty:
            records.extend(rss_df.to_dict("records"))

    if len(records) < 5 and verbose:
        print("🔎 Trying Moneycontrol fallback...")
    if len(records) < 5:
        records.extend(fetch_moneycontrol_headlines("deepak-nitrite", limit=max_headlines - len(records)))

    if verbose:
        print(f"🔍 Total raw records before cleaning: {len(records)}")

    # clean + dedupe
    seen = set()
    clean_records = []
    for r in records:
        if not r or "headline" not in r or not r["headline"]:
            continue
        h = clean_text(r["headline"])
        if not h:
            continue
        if h.lower() in seen:
            continue
        seen.add(h.lower())
        dt = r.get("datetime", datetime.utcnow())
        try:
            dt = pd.to_datetime(dt, errors="coerce", utc=True)
            if pd.isna(dt):
                dt = datetime.utcnow()
            else:
                dt = dt.tz_convert(None)
        except Exception:
            dt = datetime.utcnow()
        
        # Company relevance filter
        if not headline_matches_company(h):
            continue

        clean_records.append({
            "headline": h,
            "datetime": dt,
            "url": r.get("url", "")
        })


    if verbose:
        print(f"🧹 Cleaned & unique records: {len(clean_records)}")
    if len(clean_records) == 0:
        return pd.DataFrame(), "No news found.", []

    cutoff_utc = datetime.utcnow() - timedelta(days=days_back)

    # filter by cutoff (make naive comparison)
    def to_naive(dt):
        try:
            t = pd.to_datetime(dt, errors="coerce", utc=True)
            if pd.isna(t):
                return None
            return t.tz_convert(None)
        except Exception:
            return None

    clean_records = [r for r in clean_records if to_naive(r["datetime"]) and to_naive(r["datetime"]) >= cutoff_utc]

    if len(clean_records) == 0:
        return pd.DataFrame(), "No news found in requested window.", []

    # score
    scored = []
    for r in clean_records:
        text = r["headline"]
        vader = score_vader(text) if VADER_AVAILABLE else np.nan
        fin = {"positive": np.nan, "neutral": np.nan, "negative": np.nan}
        if use_finbert and TRANSFORMERS_AVAILABLE and _finbert_pipeline is not None:
            fin = score_finbert(text)
        scored.append({
            "headline": text,
            "datetime": r["datetime"],
            "url": r.get("url", ""),
            "vader": vader,
            "finbert_pos": fin.get("positive", np.nan),
            "finbert_neu": fin.get("neutral", np.nan),
            "finbert_neg": fin.get("negative", np.nan),
        })
        time.sleep(0.005)

    save_headlines_json(scored, HEADLINES_JSON)
    daily = compute_daily_aggregates(scored)
    if daily is None or daily.empty:
        return pd.DataFrame(), "No scored news available.", scored
    save_daily_csv(daily, SENTIMENT_CSV)

    # summary
    last_month = daily.tail(days_back)
    avg_compound = last_month["news_compound"].mean() if not last_month.empty else 0.0
    recent = last_month.tail(7)["news_compound"].mean() if len(last_month) >= 7 else avg_compound
    if avg_compound > 0.2:
        tone = "mostly positive"
    elif avg_compound < -0.2:
        tone = "mostly negative"
    else:
        tone = "mixed or neutral"

    df_scored = pd.DataFrame(scored)
    df_scored["vader_fallback"] = df_scored["vader"].fillna(0.0)
    pos_h = df_scored.sort_values("vader_fallback", ascending=False).head(2)["headline"].tolist()
    neg_h = df_scored.sort_values("vader_fallback", ascending=True).head(2)["headline"].tolist()

    summary_text = (
        f"Over the past {days_back} days, news about {query} was {tone} on average "
        f"(avg score {avg_compound:.2f}). Recent week avg {recent:.2f}. "
        f"Examples — positive: {', '.join(pos_h)}; negative: {', '.join(neg_h)}."
    )

    return daily, summary_text, scored
