"""Feature engineering.

Row ``t`` of every feature frame uses only information available at the close
of day ``t`` (Binance daily candles close at 24:00 UTC). The label for row ``t``
is whether the close of day ``t+1`` is above the close of day ``t``.

Timing rules
------------
* Price features: rolling/ewm windows ending at ``t``; no centred windows, no
  backward fills.
* Macro features: FRED values are forward-filled onto calendar days and then
  shifted by one day, so row ``t`` sees at most the value dated ``t-1``. This is
  stricter than needed (U.S. markets close before 24:00 UTC) and protects
  against FRED publishing some series with a delay.
* News features: headlines are bucketed by the UTC date GDELT first saw them,
  which is before the day-``t`` close.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

YIELD_LIKE = {"real_yield_10y", "yield_10y", "breakeven_10y", "vix"}


# --------------------------------------------------------------------------- price
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's RSI using an exponential average of gains and losses."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    """Average true range (Wilder smoothing)."""
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def price_features(px: pd.DataFrame) -> pd.DataFrame:
    """Strategy/technical features from daily OHLCV. Index must be sorted by date."""
    c, h, l, v = px["close"], px["high"], px["low"], px["volume"]
    logret = np.log(c).diff()
    f = pd.DataFrame(index=px.index)

    for k in (1, 2, 5, 10, 20):
        f[f"ret_{k}"] = np.log(c / c.shift(k))

    sma = {n: c.rolling(n, min_periods=n).mean() for n in (5, 10, 20, 50)}
    ema = {n: c.ewm(span=n, adjust=False, min_periods=n).mean() for n in (12, 26)}
    f["sma5_20_ratio"] = sma[5] / sma[20] - 1
    f["sma10_50_ratio"] = sma[10] / sma[50] - 1
    f["sma5_above_20"] = (sma[5] > sma[20]).astype(float).where(sma[20].notna())
    f["close_sma20"] = c / sma[20] - 1
    f["close_sma50"] = c / sma[50] - 1
    f["ema12_26_ratio"] = ema[12] / ema[26] - 1

    f["rsi_14"] = rsi(c, 14)

    macd = ema[12] - ema[26]
    signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    f["macd"] = macd / c
    f["macd_hist"] = (macd - signal) / c

    std20 = c.rolling(20, min_periods=20).std()
    upper, lower = sma[20] + 2 * std20, sma[20] - 2 * std20
    f["bb_pctb"] = (c - lower) / (upper - lower)
    f["bb_width"] = (upper - lower) / sma[20]

    f["atr_14_pct"] = atr(h, l, c, 14) / c
    f["vol_10"] = logret.rolling(10, min_periods=10).std()
    f["vol_20"] = logret.rolling(20, min_periods=20).std()
    f["hl_range"] = (h - l) / c

    logv = np.log(v.replace(0, np.nan))
    f["volume_chg_1"] = logv.diff()
    f["volume_rel_20"] = logv - logv.rolling(20, min_periods=20).mean()
    return f


# --------------------------------------------------------------------------- macro
def macro_features(macro: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily and 5-day changes of each FRED series, lagged one day onto ``index``.

    Yields/VIX use differences (points); price-like series use log changes.
    """
    full = pd.date_range(min(macro.index.min(), index.min()), index.max(), freq="D")
    m = macro.reindex(full).ffill().shift(1)  # row t <- last value dated <= t-1
    f = pd.DataFrame(index=full)
    for col in m.columns:
        if col in YIELD_LIKE:
            f[f"{col}_chg1"] = m[col].diff(1)
            f[f"{col}_chg5"] = m[col].diff(5)
        else:
            lv = np.log(m[col])
            f[f"{col}_chg1"] = lv.diff(1)
            f[f"{col}_chg5"] = lv.diff(5)
    return f.reindex(index)


# --------------------------------------------------------------------------- news
def daily_from_headlines(scored: pd.DataFrame) -> pd.DataFrame:
    """Aggregate FinBERT-scored headlines (``seendate``, ``score``) to daily ``sent``/``count``."""
    n = scored.dropna(subset=["score"]).copy()
    n["date"] = pd.to_datetime(n["seendate"]).dt.normalize()
    return n.groupby("date").agg(sent=("score", "mean"), count=("score", "size"))


def news_features(daily_news: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily sentiment, article count and 7-day rolling versions, lagged one day.

    ``daily_news`` is indexed by UTC date with ``sent`` (mean sentiment of that
    day's articles) and ``count`` columns. Days with no articles get count 0 and
    neutral sentiment 0. Everything is shifted one day so row ``t`` only sees
    news from day ``t-1`` or earlier (GDELT ingests with a ~15 min delay, so
    the very last articles before the 24:00 UTC close may not be known yet).
    """
    full = pd.date_range(min(daily_news.index.min(), index.min()), index.max(), freq="D")
    daily = daily_news[["sent", "count"]].reindex(full)
    daily["count"] = daily["count"].fillna(0)
    daily["sent"] = daily["sent"].fillna(0.0)
    daily = daily.shift(1)
    f = pd.DataFrame(index=full)
    f["news_sent"] = daily["sent"]
    f["news_count"] = np.log1p(daily["count"])
    daily = daily.rename(columns={"sent": "news_sent", "count": "news_count"})
    # count-weighted 7-day sentiment, so empty days do not dilute it
    wsum = (daily["news_sent"] * daily["news_count"]).rolling(7, min_periods=1).sum()
    csum = daily["news_count"].rolling(7, min_periods=1).sum()
    f["news_sent_7"] = (wsum / csum.replace(0, np.nan)).fillna(0.0)
    f["news_count_7"] = np.log1p(csum)
    f["news_sent_chg"] = f["news_sent_7"] - f["news_sent_7"].shift(7)
    # volume relative to its own 30-day norm (raw counts drift with GDELT coverage)
    f["news_count_rel30"] = f["news_count"] - f["news_count"].rolling(30, min_periods=10).mean()
    return f.reindex(index)


# --------------------------------------------------------------------------- dataset
def make_target(close: pd.Series) -> pd.DataFrame:
    """Label (1 if next close > today's close) and next-day simple return."""
    nxt = close.shift(-1)
    out = pd.DataFrame(index=close.index)
    out["next_ret"] = nxt / close - 1
    out["target"] = (nxt > close).astype(float).where(nxt.notna())
    return out


def build_features(px: pd.DataFrame, macro: pd.DataFrame | None = None,
                   news: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """All feature columns for every price row (no target, no row filtering)."""
    df, sets = _assemble(px, macro, news)
    return df[list(dict.fromkeys(c for cols in sets.values() for c in cols))], sets


def build_dataset(px: pd.DataFrame, macro: pd.DataFrame | None = None,
                  news: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Join all features with the target.

    Returns the dataset (rows with a known target only) and a dict mapping
    feature-set name -> column list: ``price``, ``price_macro``, ``price_macro_news``.
    Sets whose data is missing are left out of the dict.
    """
    df, sets = _assemble(px, macro, news)
    return df[df["target"].notna()], sets


def _assemble(px: pd.DataFrame, macro: pd.DataFrame | None,
              news: pd.DataFrame | None) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    px = px.sort_index()
    pf = price_features(px)
    parts = [pf]
    sets: dict[str, list[str]] = {"price": list(pf.columns)}
    if macro is not None and not macro.empty:
        mf = macro_features(macro, px.index)
        parts.append(mf)
        sets["price_macro"] = sets["price"] + list(mf.columns)
        if news is not None and not news.empty:
            nf = news_features(news, px.index)
            parts.append(nf)
            sets["price_macro_news"] = sets["price_macro"] + list(nf.columns)
    df = pd.concat(parts + [make_target(px["close"]), px[["close"]]], axis=1)
    return df, sets


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    """Load prices, macro and daily news from data/raw (falling back to data/sample).

    News: FinBERT-scored headlines (news_scored.csv) are used when present,
    otherwise GDELT's daily tone timeline (news_gdelt_daily.csv). Both are
    returned as a daily frame with ``sent`` and ``count``.
    """
    def _path(name: str):
        for folder in (config.DATA_RAW, config.DATA_SAMPLE):
            if (folder / name).exists():
                return folder / name
        return None

    def _read(name: str) -> pd.DataFrame | None:
        p = _path(name)
        return pd.read_csv(p, index_col=0, parse_dates=True) if p else None

    px = _read("prices.csv")
    if px is None:
        raise FileNotFoundError("No prices.csv in data/raw or data/sample: run `python run_all.py --collect`.")
    news = None
    scored = _path("news_scored.csv")
    if scored is not None:
        news = daily_from_headlines(pd.read_csv(scored, parse_dates=["seendate"]))
        news.attrs["source"] = "finbert_headlines"
    else:
        news = _read("news_gdelt_daily.csv")
        if news is not None:
            news.attrs["source"] = "gdelt_tone"
    return px, _read("macro.csv"), news
