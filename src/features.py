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
def news_features(news: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily mean FinBERT score, headline count and 7-day rolling versions.

    ``news`` needs ``seendate`` (UTC timestamp) and ``score`` columns. Days with no
    headlines get count 0 and a neutral sentiment of 0.
    """
    n = news.dropna(subset=["score"]).copy()
    n["date"] = pd.to_datetime(n["seendate"]).dt.normalize()
    daily = n.groupby("date").agg(news_sent=("score", "mean"), news_count=("score", "size"))
    full = pd.date_range(min(daily.index.min(), index.min()), index.max(), freq="D")
    daily = daily.reindex(full)
    daily["news_count"] = daily["news_count"].fillna(0)
    daily["news_sent"] = daily["news_sent"].fillna(0.0)
    f = pd.DataFrame(index=full)
    f["news_sent"] = daily["news_sent"]
    f["news_count"] = np.log1p(daily["news_count"])
    # count-weighted 7-day sentiment, so empty days do not dilute it
    wsum = (daily["news_sent"] * daily["news_count"]).rolling(7, min_periods=1).sum()
    csum = daily["news_count"].rolling(7, min_periods=1).sum()
    f["news_sent_7"] = (wsum / csum.replace(0, np.nan)).fillna(0.0)
    f["news_count_7"] = np.log1p(csum)
    f["news_sent_chg"] = f["news_sent_7"] - f["news_sent_7"].shift(7)
    return f.reindex(index)


# --------------------------------------------------------------------------- dataset
def make_target(close: pd.Series) -> pd.DataFrame:
    """Label (1 if next close > today's close) and next-day simple return."""
    nxt = close.shift(-1)
    out = pd.DataFrame(index=close.index)
    out["next_ret"] = nxt / close - 1
    out["target"] = (nxt > close).astype(float).where(nxt.notna())
    return out


def build_dataset(px: pd.DataFrame, macro: pd.DataFrame | None = None,
                  news: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Join all features with the target.

    Returns the dataset (rows with a known target only) and a dict mapping
    feature-set name -> column list: ``price``, ``price_macro``, ``price_macro_news``.
    Sets whose data is missing are left out of the dict.
    """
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
    df = df[df["target"].notna()]
    return df, sets


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    """Load raw CSVs from data/raw, falling back to data/sample for prices."""
    def _read(name: str) -> pd.DataFrame | None:
        for folder in (config.DATA_RAW, config.DATA_SAMPLE):
            p = folder / name
            if p.exists():
                return pd.read_csv(p, index_col=0, parse_dates=True) if name != "news_scored.csv" \
                    else pd.read_csv(p, parse_dates=["seendate"])
        return None

    px = _read("prices.csv")
    if px is None:
        raise FileNotFoundError("No prices.csv in data/raw or data/sample: run `python run_all.py --collect`.")
    return px, _read("macro.csv"), _read("news_scored.csv")
