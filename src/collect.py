"""Data collection: Binance prices, FRED macro series, GDELT news + FinBERT sentiment.

Every collector writes to ``data/raw`` and is safe to re-run. Only public,
read-only endpoints are used; no Binance key is needed or read.
"""
from __future__ import annotations

import io
import logging
import os
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
from dotenv import load_dotenv

from . import config

log = logging.getLogger(__name__)
HEADERS = {"User-Agent": "gold-direction-research/1.0"}


# --------------------------------------------------------------------------- prices
INTERVAL_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "1d": 86_400_000}


def fetch_binance_klines(symbol: str = config.SYMBOL, interval: str = "1d", start: str | None = None,
                         limit: int | None = None) -> pd.DataFrame:
    """Download closed klines for ``symbol`` from Binance's public endpoint.

    Either pages forward from ``start`` to now, or (``limit`` given, no ``start``)
    returns the most recent ``limit`` candles. The still-open candle is dropped
    so every row is a closed bar. Index: bar open time (UTC, tz-naive).
    """
    step = INTERVAL_MS[interval]
    rows: list[list] = []
    if start is None:
        r = requests.get(config.BINANCE_KLINES_URL,
                         params={"symbol": symbol, "interval": interval, "limit": min(limit or 500, 1000)},
                         headers=HEADERS, timeout=30)
        r.raise_for_status()
        rows = r.json()
    else:
        start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
        while True:
            r = requests.get(config.BINANCE_KLINES_URL,
                             params={"symbol": symbol, "interval": interval, "startTime": start_ms, "limit": 1000},
                             headers=HEADERS, timeout=30)
            r.raise_for_status()
            batch = r.json()
            if not batch:
                break
            rows.extend(batch)
            start_ms = batch[-1][0] + step
            if len(batch) < 1000:
                break
            time.sleep(0.25)

    cols = ["open_time", "open", "high", "low", "close", "volume", "close_time",
            "quote_volume", "trades", "taker_base", "taker_quote", "ignore"]
    df = pd.DataFrame(rows, columns=cols)
    df["date"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.tz_localize(None)
    num = ["open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_base"]
    df[num] = df[num].astype(float)
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    df = df[df["close_time"] < now_ms]  # closed candles only
    return df.set_index("date")[num].sort_index()


def fetch_binance_daily(symbol: str = config.SYMBOL, start: str = config.PRICE_START) -> pd.DataFrame:
    """Daily klines (index = UTC date) for the daily research pipeline."""
    return fetch_binance_klines(symbol, "1d", start)


def collect_prices() -> pd.DataFrame:
    """Fetch PAXG/USDT daily prices and save them to data/raw/prices.csv."""
    df = fetch_binance_daily()
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.DATA_RAW / "prices.csv")
    log.info("prices: %d rows %s -> %s", len(df), df.index.min().date(), df.index.max().date())
    return df


# --------------------------------------------------------------------------- macro
def _fred_api(series_id: str, key: str, start: str) -> pd.Series:
    r = requests.get(
        "https://api.stlouisfed.org/fred/series/observations",
        params={"series_id": series_id, "api_key": key, "file_type": "json", "observation_start": start},
        headers=HEADERS,
        timeout=30,
    )
    r.raise_for_status()
    obs = pd.DataFrame(r.json()["observations"])
    s = pd.to_numeric(obs["value"].replace(".", None), errors="coerce")
    s.index = pd.to_datetime(obs["date"])
    return s


def _fred_csv(series_id: str, start: str) -> pd.Series:
    """Keyless fallback: FRED's public 'download CSV' link for a series."""
    r = requests.get(
        "https://fred.stlouisfed.org/graph/fredgraph.csv",
        params={"id": series_id, "cosd": start},
        headers=HEADERS,
        timeout=60,
    )
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df.columns = ["date", "value"]
    s = pd.to_numeric(df["value"], errors="coerce")
    s.index = pd.to_datetime(df["date"])
    return s


def collect_macro(start: str = config.PRICE_START) -> pd.DataFrame | None:
    """Download the FRED series in ``config.FRED_SERIES`` to data/raw/macro.csv.

    Uses the FRED API when ``FRED_API_KEY`` is set (from the environment or
    ``.env``). Without a key it falls back to FRED's public CSV download link;
    if that also fails, returns None and the pipeline runs without macro data.
    """
    load_dotenv(config.ROOT / ".env")
    key = os.getenv("FRED_API_KEY", "").strip()
    if not key:
        log.warning("FRED_API_KEY not set: using FRED's keyless CSV download instead. "
                    "Set the key in .env to use the official API (see README).")
    out: dict[str, pd.Series] = {}
    for sid, name in config.FRED_SERIES.items():
        try:
            out[name] = _fred_api(sid, key, start) if key else _fred_csv(sid, start)
        except Exception as exc:  # network or API error: skip this series
            log.warning("FRED %s failed: %s", sid, exc)
    if not out:
        log.warning("No macro data collected; macro features will be skipped.")
        return None
    df = pd.DataFrame(out).sort_index()
    df.index.name = "date"
    df.to_csv(config.DATA_RAW / "macro.csv")
    log.info("macro: %d rows, %d series", len(df), df.shape[1])
    return df


# --------------------------------------------------------------------------- news
def _gdelt_window(start: datetime, end: datetime, max_retries: int = 6) -> list[dict]:
    """Fetch up to 250 article records from GDELT between two datetimes."""
    params = {
        "query": config.GDELT_QUERY,
        "mode": "artlist",
        "format": "json",
        "maxrecords": 250,
        "sort": "datedesc",
        "startdatetime": start.strftime("%Y%m%d%H%M%S"),
        "enddatetime": end.strftime("%Y%m%d%H%M%S"),
    }
    wait = 6.0
    for _ in range(max_retries):
        try:
            r = requests.get(config.GDELT_URL, params=params, headers=HEADERS, timeout=60)
            if r.status_code == 200 and r.text.strip().startswith("{"):
                return r.json().get("articles", [])
            if r.status_code == 200:  # empty body = no results
                return []
        except requests.RequestException as exc:
            log.debug("GDELT error: %s", exc)
        time.sleep(wait)
        wait = min(wait * 2, 120)
    raise RuntimeError(f"GDELT kept failing for window starting {start:%Y-%m-%d}")


def collect_news_headlines(start: str, end: str | None = None, step_days: int = 3,
                           max_consecutive_failures: int = 5) -> pd.DataFrame:
    """Collect gold headlines from GDELT in ``step_days`` windows (one request per 6 s).

    Progress is cached in data/raw/news_headlines.csv so the job can resume.
    Stops early (keeping what it has) after repeated failures.
    """
    path = config.DATA_RAW / "news_headlines.csv"
    have = pd.read_csv(path, parse_dates=["seendate"]) if path.exists() else pd.DataFrame()
    cursor = pd.Timestamp(start)
    if not have.empty:
        cursor = max(cursor, have["window_start"].pipe(pd.to_datetime).max() + timedelta(days=step_days))
    stop = pd.Timestamp(end) if end else pd.Timestamp.utcnow().tz_localize(None).normalize()
    fails = 0
    frames = [have] if not have.empty else []
    while cursor < stop:
        w_end = min(cursor + timedelta(days=step_days), stop)
        try:
            arts = _gdelt_window(cursor.to_pydatetime(), w_end.to_pydatetime())
            fails = 0
        except RuntimeError as exc:
            log.warning("%s", exc)
            fails += 1
            if fails >= max_consecutive_failures:
                log.warning("Too many GDELT failures; stopping with partial history.")
                break
            cursor = w_end
            continue
        if arts:
            df = pd.DataFrame(arts)[["seendate", "title", "domain", "url"]]
            df["seendate"] = pd.to_datetime(df["seendate"], format="%Y%m%dT%H%M%SZ")
            df["window_start"] = cursor
            frames.append(df)
            pd.concat(frames).drop_duplicates("url").to_csv(path, index=False)
        log.info("GDELT %s: %d articles", cursor.date(), len(arts))
        cursor = w_end
        time.sleep(6)
    if not frames:
        return pd.DataFrame(columns=["seendate", "title", "domain", "url", "window_start"])
    out = pd.concat(frames).drop_duplicates("url")
    out.to_csv(path, index=False)
    return out


def score_sentiment(titles: list[str], batch_size: int = 32) -> pd.DataFrame:
    """Score headlines with FinBERT. Returns P(positive), P(negative), P(neutral) and score=pos-neg."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(config.FINBERT_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(config.FINBERT_MODEL).eval()
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    probs = []
    with torch.no_grad():
        for i in range(0, len(titles), batch_size):
            enc = tok(titles[i:i + batch_size], padding=True, truncation=True, max_length=64, return_tensors="pt")
            probs.append(torch.softmax(model(**enc).logits, dim=-1).numpy())
            if i % (batch_size * 50) == 0:
                log.info("FinBERT %d/%d", i, len(titles))
    import numpy as np
    p = pd.DataFrame(np.vstack(probs), columns=labels)
    p["score"] = p["positive"] - p["negative"]
    return p


def _gdelt_timeline(mode: str, start: str, end: str, max_retries: int = 10) -> list[dict]:
    """One GDELT DOC timeline request (daily bins over the whole span), with backoff."""
    params = {"query": config.GDELT_TIMELINE_QUERY, "mode": mode, "format": "json",
              "startdatetime": pd.Timestamp(start).strftime("%Y%m%d%H%M%S"),
              "enddatetime": pd.Timestamp(end).strftime("%Y%m%d%H%M%S")}
    wait = 10.0
    for _ in range(max_retries):
        r = requests.get(config.GDELT_URL, params=params, headers=HEADERS, timeout=120)
        if r.status_code == 200 and r.text.strip().startswith("{"):
            return r.json()["timeline"][0]["data"]
        log.info("GDELT %s: HTTP %s, retrying in %.0fs", mode, r.status_code, wait)
        time.sleep(wait)
        wait = min(wait * 1.5, 60)
    raise RuntimeError(f"GDELT timeline {mode} failed")


def parse_gdelt_timelines(tone: list[dict], vol: list[dict]) -> pd.DataFrame:
    """Merge GDELT timelinetone/timelinevolraw records into a daily frame.

    Columns: ``sent`` (average GDELT tone of matching articles), ``count``
    (number of matching articles) and ``all_articles`` (all monitored articles that day).
    """
    t = pd.DataFrame(tone)
    v = pd.DataFrame(vol)
    out = pd.DataFrame({
        "sent": t["value"].astype(float).to_numpy(),
    }, index=pd.to_datetime(t["date"], format="%Y%m%dT%H%M%SZ"))
    v.index = pd.to_datetime(v["date"], format="%Y%m%dT%H%M%SZ")
    out["count"] = v["value"].astype(float)
    out["all_articles"] = v["norm"].astype(float)
    out.index.name = "date"
    return out[out["all_articles"] > 0]  # drop empty (incomplete) days


def collect_news_timeline(start: str, end: str | None = None) -> pd.DataFrame | None:
    """Daily GDELT tone + volume for gold-price coverage -> data/raw/news_gdelt_daily.csv."""
    end = end or str(pd.Timestamp.utcnow().date())
    try:
        tone = _gdelt_timeline("timelinetone", start, end)
        time.sleep(10)
        vol = _gdelt_timeline("timelinevolraw", start, end)
    except Exception as exc:
        log.warning("GDELT timeline failed (%s); news features will be skipped.", exc)
        return None
    df = parse_gdelt_timelines(tone, vol)
    df.to_csv(config.DATA_RAW / "news_gdelt_daily.csv")
    log.info("news timeline: %d days", len(df))
    return df


def collect_news(start: str) -> pd.DataFrame | None:
    """Headlines -> FinBERT scores -> data/raw/news_scored.csv. Returns None on failure.

    Slow: GDELT allows ~1 request per 5 s and throttled us to ~1 per 4 min in practice,
    so this is optional (``run_all.py --finbert-news``). See DECISIONS.md.
    """
    try:
        heads = collect_news_headlines(start)
    except Exception as exc:
        log.warning("News collection failed: %s", exc)
        return None
    if heads.empty:
        log.warning("No headlines collected; news features will be skipped.")
        return None
    scored_path = config.DATA_RAW / "news_scored.csv"
    if scored_path.exists():
        old = pd.read_csv(scored_path, parse_dates=["seendate"])
        todo = heads[~heads["url"].isin(old["url"])]
    else:
        old, todo = pd.DataFrame(), heads
    if not todo.empty:
        try:
            s = score_sentiment(todo["title"].fillna("").astype(str).tolist())
        except Exception as exc:
            log.warning("FinBERT scoring failed (%s); news features will be skipped.", exc)
            return None
        todo = todo.reset_index(drop=True).join(s)
    out = pd.concat([old, todo]).drop_duplicates("url")
    out.to_csv(scored_path, index=False)
    return out


def main() -> None:
    """Run all collectors."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    prices = collect_prices()
    collect_macro()
    collect_news_timeline(str(prices.index.min().date()))


if __name__ == "__main__":
    main()
