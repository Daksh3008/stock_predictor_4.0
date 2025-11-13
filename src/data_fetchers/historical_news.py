# src/data_fetchers/historical_news.py
"""
Historical news fetcher (Wayback + Moneycontrol + Yahoo + ET)
Collects archived article pages for Deepak Nitrite between 2000 and now,
extracts publish datetime, deduplicates, scores (VADER + optional FinBERT),
and writes:
  - data/external/historical_headlines.csv (per-headline)
  - data/external/historical_news_daily.csv (daily aggregates)

Usage:
    python -m src.data_fetchers.historical_news
"""
from typing import List, Dict, Optional, Tuple
import os
import re
import time
import json
import math
import requests
import feedparser
from datetime import datetime, timedelta
from urllib.parse import quote_plus, urlparse
from bs4 import BeautifulSoup

import pandas as pd
import numpy as np

# Sentiment tools (VADER required)
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _VADER = SentimentIntensityAnalyzer()
    VADER_AVAILABLE = True
except Exception:
    _VADER = None
    VADER_AVAILABLE = False

# Transformers (FinBERT) optional - lazy load
try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except Exception:
    TRANSFORMERS_AVAILABLE = False

# Paths
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXTERNAL_DIR = os.path.join(ROOT, "data", "external")
os.makedirs(EXTERNAL_DIR, exist_ok=True)
HEADLINES_OUT = os.path.join(EXTERNAL_DIR, "historical_headlines.csv")
DAILY_OUT = os.path.join(EXTERNAL_DIR, "historical_news_daily.csv")

# Wayback CDX base
WAYBACK_CDX = "https://web.archive.org/cdx/search/cdx"

# User agent & polite settings
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; HistoricalNewsFetcher/1.0; +https://example.com)"}
REQUEST_PAUSE = 0.12  # seconds between requests (tune down if blocked)
MAX_SNAPS_PER_SOURCE = 1000  # cap to avoid blowing up runtime

# Candidate site patterns to collect snapshots from
SITE_PATTERNS = {
    "moneycontrol_company": "https://www.moneycontrol.com/company-article/deepaknitrite/*",
    "moneycontrol_news": "https://www.moneycontrol.com/news/tags/deepak-nitrite/*",
    "yahoo_news": "https://finance.yahoo.com/quote/DEEPAKNTR.NS/news*",
    "economictimes": "https://economictimes.indiatimes.com/topic/deepak-nitrite*",
    "bse_ann": "https://www.bseindia.com/stock-share-price/deepak-nitrite-ltd/*",
}

# Helpers --------------------------------------------------------------------

def _safe_get(url: str, timeout: int = 10) -> Optional[str]:
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout)
        if r.status_code == 200:
            return r.text
        return None
    except Exception:
        return None

def _call_wayback_cdx(url_pattern: str, from_year: int = 2000, to_year: Optional[int] = None, limit: int = 1000) -> List[str]:
    """
    Query Wayback CDX for snapshots matching url_pattern.
    Returns list of snapshot URLs (web.archive.org/web/<timestamp>/<original>).
    """
    to_year = to_year or datetime.utcnow().year
    # CDX query param: url=pattern&output=json&filter=statuscode:200&from=2000&to=2025
    params = {
        "url": url_pattern,
        "output": "json",
        "filter": "statuscode:200",
        "from": str(from_year),
        "to": str(to_year),
        "collapse": "urlkey",
    }
    try:
        resp = requests.get(WAYBACK_CDX, params=params, headers=HEADERS, timeout=20)
        if resp.status_code != 200:
            return []
        data = resp.json()
        # first line is header; subsequent lines contain (urlkey, timestamp, original, mime, statuscode, digest, length)
        urls = []
        for row in data[1:limit+1]:
            ts = row[1]
            original = row[2]
            snap = f"https://web.archive.org/web/{ts}/{original}"
            urls.append(snap)
        return urls
    except Exception:
        # fallback: simple manual URL composition for a few recent years (best-effort)
        return []

def _extract_datetime_from_meta(soup: BeautifulSoup) -> Optional[datetime]:
    """Try common meta tags, <time>, and JSON-LD to extract publish datetime (returns naive UTC datetime)."""
    # meta property article:published_time
    try:
        meta = soup.find("meta", {"property": "article:published_time"})
        if meta and meta.get("content"):
            return _normalize_dt(meta["content"])
    except Exception:
        pass

    # meta name variations
    for key in ("pubdate", "publishdate", "timestamp", "date", "sailthru.date", "article_date_original"):
        try:
            m = soup.find("meta", {"name": key})
            if m and m.get("content"):
                return _normalize_dt(m["content"])
        except Exception:
            pass

    # <time datetime="...">
    try:
        t = soup.find("time")
        if t:
            if t.get("datetime"):
                return _normalize_dt(t["datetime"])
            text = t.get_text(strip=True)
            if text:
                dt = _try_parse_date_string(text)
                if dt:
                    return dt
    except Exception:
        pass

    # JSON-LD
    try:
        for script in soup.find_all("script", {"type": "application/ld+json"}):
            try:
                j = json.loads(script.string or "{}")
                dt = _extract_date_from_jsonld(j)
                if dt:
                    return dt
            except Exception:
                continue
    except Exception:
        pass

    # meta property alternatives
    for prop in ("article:modified_time", "og:updated_time", "og:published_time"):
        try:
            m = soup.find("meta", {"property": prop})
            if m and m.get("content"):
                return _normalize_dt(m["content"])
        except Exception:
            pass

    return None

def _extract_date_from_jsonld(j: dict) -> Optional[datetime]:
    if isinstance(j, list):
        for item in j:
            dt = _extract_date_from_jsonld(item)
            if dt:
                return dt
        return None
    if not isinstance(j, dict):
        return None
    for field in ("datePublished", "datecreated", "dateCreated", "uploadDate"):
        if field in j:
            try:
                return _normalize_dt(j[field])
            except Exception:
                pass
    if "mainEntityOfPage" in j and isinstance(j["mainEntityOfPage"], dict):
        for f in ("datePublished",):
            if f in j["mainEntityOfPage"]:
                try:
                    return _normalize_dt(j["mainEntityOfPage"][f])
                except Exception:
                    pass
    return None

def _try_parse_date_string(s: str) -> Optional[datetime]:
    # try pandas parser (robust), then few regex-based heuristics
    try:
        dt = pd.to_datetime(s, errors="coerce", utc=True)
        if not pd.isna(dt):
            return dt.to_pydatetime().replace(tzinfo=None)
    except Exception:
        pass
    # find yyyy-mm-dd or dd MON yyyy patterns
    m = re.search(r"(20|19)\d{2}[-/]\d{1,2}[-/]\d{1,2}", s)
    if m:
        try:
            return _normalize_dt(m.group(0))
        except Exception:
            pass
    # month name patterns
    m2 = re.search(r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+(20|19)\d{2}", s, flags=re.I)
    if m2:
        try:
            return _normalize_dt(m2.group(0))
        except Exception:
            pass
    return None

def _normalize_dt(x) -> Optional[datetime]:
    """
    Normalize many datetime formats into naive UTC datetime.
    Accepts: ISO strings, pandas Timestamp, datetime, numeric timestamp.
    """
    if x is None:
        return None
    if isinstance(x, datetime):
        # make naive (UTC assumption)
        return x.replace(tzinfo=None)
    try:
        # pandas parsing handles many variants, returns timezone-aware sometimes
        ts = pd.to_datetime(x, errors="coerce", utc=True)
        if pd.isna(ts):
            return None
        return ts.to_pydatetime().replace(tzinfo=None)
    except Exception:
        return None

# Scraping & enrichment -----------------------------------------------------

def fetch_and_extract_headline_from_page(url: str) -> Tuple[Optional[str], Optional[datetime]]:
    """
    Fetch given article page and try to extract (headline, publish_dt).
    Return tuple. Headline is cleaned text.
    """
    html = _safe_get(url, timeout=12)
    if not html:
        return None, None
    soup = BeautifulSoup(html, "lxml")
    # candidate headline selectors
    cand = None
    for sel in ["h1", "meta[property='og:title']", "meta[name='twitter:title']"]:
        try:
            if sel.startswith("meta"):
                m = soup.select_one(sel)
                if m and m.get("content"):
                    cand = m.get("content").strip()
                    break
            else:
                h = soup.select_one(sel)
                if h:
                    cand = h.get_text(strip=True)
                    break
        except Exception:
            continue
    # fallback: title tag
    if not cand:
        try:
            cand = soup.title.string.strip()
        except Exception:
            cand = None
    # extract publish datetime
    pub_dt = _extract_datetime_from_meta(soup)
    # final clean
    if isinstance(cand, str):
        cand = re.sub(r"\s+", " ", cand).strip()
    return cand, pub_dt

def enrich_records_with_article_dates(records: List[Dict], pause: float = REQUEST_PAUSE) -> List[Dict]:
    """
    Given records with 'url', try to fetch article pages and fill/replace 'datetime' where possible.
    Updates records in-place and returns list.
    """
    enriched = []
    total = len(records)
    for i, r in enumerate(records, 1):
        url = r.get("url") or ""
        # if datetime already present and not NaT, keep it
        dt_existing = r.get("datetime")
        if dt_existing and not pd.isna(pd.to_datetime(dt_existing, errors="coerce")):
            enriched.append(r)
            continue
        if url and url.startswith("http"):
            try:
                headline, pub_dt = fetch_and_extract_headline_from_page(url)
                if headline:
                    r["headline"] = headline
                if pub_dt:
                    r["datetime"] = pub_dt
                else:
                    # try parse date from URL path
                    m = re.search(r"/(20|19)\d{2}/\d{1,2}/\d{1,2}/", url)
                    if m:
                        try:
                            s = m.group(0).strip("/")
                            r["datetime"] = _normalize_dt(s)
                        except Exception:
                            r["datetime"] = None
            except Exception:
                pass
            time.sleep(pause)
        enriched.append(r)
        if i % 100 == 0:
            print(f"   enriched {i}/{total}")
    return enriched

# Dedup / filtering ---------------------------------------------------------

def dedupe_and_filter(records: List[Dict]) -> List[Dict]:
    """
    Deduplicate by normalized headline text and URL. Filter to keep only Deepak-related items.
    """
    seen = set()
    out = []
    for r in records:
        h = r.get("headline") or ""
        u = r.get("url") or ""
        key = (h.strip().lower(), u.split("?")[0])
        if not h:
            continue
        # basic Deepak filter (company name variants) - loosen to keep relevant items
        if "deepak" not in h.lower() and "deepakntr" not in u.lower() and "deepak nitrite" not in h.lower():
            # allow if url contains deepak or company slug
            if "deepak" not in u.lower():
                continue
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out

# Scoring -------------------------------------------------------------------

# lazy load finbert pipeline if requested
_finbert = None
def _load_finbert():
    global _finbert
    if _finbert is not None or not TRANSFORMERS_AVAILABLE:
        return
    try:
        _finbert = pipeline("sentiment-analysis", model="yiyanghkust/finbert-tone", tokenizer="yiyanghkust/finbert-tone")
    except Exception:
        _finbert = None

def score_vader(text: str) -> float:
    if not VADER_AVAILABLE:
        return float("nan")
    try:
        return float(_VADER.polarity_scores(text)["compound"])
    except Exception:
        return float("nan")

def score_finbert(text: str) -> Tuple[float, float, float]:
    """
    Returns (pos, neu, neg) probabilities if finbert available, else nans.
    """
    if not TRANSFORMERS_AVAILABLE:
        return (math.nan, math.nan, math.nan)
    _load_finbert()
    if _finbert is None:
        return (math.nan, math.nan, math.nan)
    try:
        out = _finbert(text[:512])
        if isinstance(out, list) and len(out) > 0:
            lab = out[0].get("label", "").lower()
            score = float(out[0].get("score", 0.0))
            if lab == "positive":
                return (score, 0.0, 1 - score)
            if lab == "neutral":
                return (0.0, score, 1 - score)
            if lab == "negative":
                return (0.0, 0.0, score)
    except Exception:
        pass
    return (math.nan, math.nan, math.nan)

def compute_daily_aggregates(records: List[Dict]) -> pd.DataFrame:
    """
    Build daily aggregate DataFrame with columns:
      count, vader_mean, fin_pos_mean, fin_neu_mean, fin_neg_mean, news_compound
    news_compound: finbert (pos-neg) if available else vader.
    """
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    # coerce datetimes
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.dropna(subset=["datetime"])
    if df.empty:
        return pd.DataFrame()
    df["date"] = df["datetime"].dt.date
    agg = df.groupby("date").agg(
        count=("headline", "count"),
        vader_mean=("vader", "mean"),
        fin_pos_mean=("fin_pos", "mean"),
        fin_neu_mean=("fin_neu", "mean"),
        fin_neg_mean=("fin_neg", "mean"),
    ).reset_index()
    # compound score
    def compound_row(row):
        if not math.isnan(row["fin_pos_mean"]) and not math.isnan(row["fin_neg_mean"]):
            return float(row["fin_pos_mean"] - row["fin_neg_mean"])
        if not math.isnan(row["vader_mean"]):
            return float(row["vader_mean"])
        return 0.0
    agg["news_compound"] = agg.apply(compound_row, axis=1)
    agg["date"] = pd.to_datetime(agg["date"])
    agg = agg.set_index("date").sort_index()
    return agg

# Source-specific crawlers --------------------------------------------------

def fetch_moneycontrol_wayback(max_snaps: int = 600) -> List[Dict]:
    """
    Query Wayback for Moneycontrol company pages and extract headlines from snapshots.
    Returns list of raw records (headline/url/datetime_placeholder/source).
    """
    recs = []
    patterns = [
        "https://www.moneycontrol.com/company-article/deepaknitrite/*",
        "https://www.moneycontrol.com/india/news/companies/deepak-nitrite/*",
        "https://www.moneycontrol.com/news/tags/deepak-nitrite/*"
    ]
    for p in patterns:
        snaps = _call_wayback_cdx(p, limit=min(max_snaps, MAX_SNAPS_PER_SOURCE))
        print(f"Found {len(snaps)} snapshots for pattern {p}")
        for snap in snaps:
            html = _safe_get(snap, timeout=8)
            if not html:
                continue
            soup = BeautifulSoup(html, "lxml")
            # collect candidate links
            for a in soup.select("a[href]"):
                href = a.get("href")
                if not href:
                    continue
                href = href.strip()
                # normalize to absolute Wayback snapshot if relative
                if href.startswith("/web/"):
                    href = "https://web.archive.org" + href
                # we want moneycontrol article pages or snapshots pointing to original article (contains deepak)
                if "deepak" in href.lower() or "deepakntr" in href.lower():
                    title = a.get_text(strip=True) or None
                    recs.append({"headline": title, "url": href, "datetime": None, "source": "moneycontrol_wayback"})
            time.sleep(REQUEST_PAUSE)
    return recs

def fetch_yahoo_wayback(max_snaps: int = 400) -> List[Dict]:
    recs = []
    pattern = "https://finance.yahoo.com/quote/DEEPAKNTR.NS/news*"
    snaps = _call_wayback_cdx(pattern, limit=min(max_snaps, MAX_SNAPS_PER_SOURCE))
    print(f"Found {len(snaps)} Yahoo snapshots")
    for snap in snaps:
        html = _safe_get(snap, timeout=8)
        if not html:
            continue
        soup = BeautifulSoup(html, "lxml")
        for a in soup.select("a[href]"):
            href = a.get("href")
            if not href:
                continue
            if href.startswith("/"):
                href = "https://finance.yahoo.com" + href
            title = a.get_text(strip=True) or None
            if title and "deepak" in title.lower() or "deepakntr" in href.lower():
                recs.append({"headline": title, "url": href, "datetime": None, "source": "yahoo_wayback"})
        time.sleep(REQUEST_PAUSE)
    return recs

def fetch_et_wayback(max_snaps: int = 300) -> List[Dict]:
    recs = []
    pattern = "https://economictimes.indiatimes.com/topic/deepak-nitrite*"
    snaps = _call_wayback_cdx(pattern, limit=min(max_snaps, MAX_SNAPS_PER_SOURCE))
    print(f"Found {len(snaps)} ET snapshots")
    for snap in snaps:
        html = _safe_get(snap, timeout=8)
        if not html:
            continue
        soup = BeautifulSoup(html, "lxml")
        for a in soup.select("a[href]"):
            href = a.get("href")
            if not href:
                continue
            if href.startswith("/"):
                href = "https://economictimes.indiatimes.com" + href
            title = a.get_text(strip=True) or None
            if title and "deepak" in title.lower():
                recs.append({"headline": title, "url": href, "datetime": None, "source": "et_wayback"})
        time.sleep(REQUEST_PAUSE)
    return recs

def fetch_bse_announcements_live() -> List[Dict]:
    """
    Try to fetch BSE corporate announcements listings for Deepak Nitrite (non-archive).
    """
    recs = []
    try:
        url = "https://www.bseindia.com/stock-share-price/deepak-nitrite-ltd/deepakntr/506401/corp-announcements/"
        html = _safe_get(url, timeout=12)
        if not html:
            return recs
        soup = BeautifulSoup(html, "lxml")
        # BSE uses table rows; try to extract announcement rows
        for tr in soup.select("table tr"):
            tds = tr.select("td")
            if len(tds) >= 2:
                date_txt = tds[0].get_text(strip=True)
                title = tds[1].get_text(strip=True)
                link = None
                a = tds[1].find("a")
                if a and a.get("href"):
                    link = a.get("href")
                    if link.startswith("/"):
                        link = "https://www.bseindia.com" + link
                recs.append({"headline": title, "url": link, "datetime": _try_parse_date_string(date_txt), "source": "bse_ann"})
    except Exception:
        pass
    return recs

# Main pipeline --------------------------------------------------------------

def run_full_historical_fetch():
    print("=" * 80)
    print("Historical News Fetcher — Moneycontrol + BSE + NSE + Wayback")
    print("=" * 80)

    all_recs = []

    # 1) Moneycontrol via Wayback
    try:
        mc = fetch_moneycontrol_wayback(max_snaps=800)
        print(f"Moneycontrol cand: {len(mc)}")
        all_recs.extend(mc)
    except Exception as e:
        print("Moneycontrol step failed:", e)

    # 2) Yahoo via Wayback
    try:
        y = fetch_yahoo_wayback(max_snaps=300)
        print(f"Yahoo cand: {len(y)}")
        all_recs.extend(y)
    except Exception as e:
        print("Yahoo wayback step failed:", e)

    # 3) EconomicTimes via Wayback
    try:
        et = fetch_et_wayback(max_snaps=300)
        print(f"ET cand: {len(et)}")
        all_recs.extend(et)
    except Exception as e:
        print("ET wayback step failed:", e)

    # 4) BSE announcements (live)
    try:
        bse = fetch_bse_announcements_live()
        print(f"BSE ann cand: {len(bse)}")
        all_recs.extend(bse)
    except Exception:
        pass

    print(f"→ Total raw candidates before cleaning: {len(all_recs)}")

    # Dedupe & filter to keep Deepak-specific items
    cleaned = dedupe_and_filter(all_recs)
    print(f"→ After dedupe/filter: {len(cleaned)}")

    # Enrich with article-level dates by fetching pages
    enriched = enrich_records_with_article_dates(cleaned, pause=REQUEST_PAUSE)
    print(f"→ After enrichment: {len(enriched)}")

    # Final dedupe after enrichment (headlines may have been updated)
    enriched = dedupe_and_filter(enriched)

    # Score each headline
    scored = []
    for r in enriched:
        headline = r.get("headline") or ""
        url = r.get("url") or ""
        source = r.get("source") or "unknown"
        dt = r.get("datetime")
        vader = score_vader(headline) if VADER_AVAILABLE else float("nan")
        fin_pos, fin_neu, fin_neg = score_finbert(headline) if TRANSFORMERS_AVAILABLE else (math.nan, math.nan, math.nan)
        scored.append({
            "headline": headline,
            "url": url,
            "source": source,
            "datetime": dt,
            "vader": vader,
            "fin_pos": fin_pos,
            "fin_neu": fin_neu,
            "fin_neg": fin_neg,
        })

    # Save raw headlines (CSV)
    df_raw = pd.DataFrame(scored)
    if not df_raw.empty:
        # normalize datetime column to ISO
        df_raw["datetime"] = pd.to_datetime(df_raw["datetime"], errors="coerce")
        df_raw = df_raw.sort_values("datetime", na_position="last")
        df_raw.to_csv(HEADLINES_OUT, index=False)
        print(f"Saved full headlines -> {HEADLINES_OUT}")
    else:
        print("No scored headlines to save.")

    # Compute daily aggregates
    daily = compute_daily_aggregates(scored)
    if not daily.empty:
        daily.to_csv(DAILY_OUT)
        print(f"Saved daily aggregate -> {DAILY_OUT}")
    else:
        print("No daily aggregates to save.")

    # Print quick summary
    print("-" * 80)
    print(f"Total headlines saved: {len(df_raw)}")
    if not daily.empty:
        print(f"Daily aggregate rows: {len(daily)} from {daily.index.min()} to {daily.index.max()}")
    print("-" * 80)

# CLI entrypoint -------------------------------------------------------------

if __name__ == "__main__":
    run_full_historical_fetch()
