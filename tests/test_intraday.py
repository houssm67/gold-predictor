"""Tests for the 15-minute signal code: no look-ahead, signal mapping, scheduler timing."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from src import intraday as I
from src.live_app import seconds_to_next_refresh


@pytest.fixture
def bars() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    idx = pd.date_range("2026-01-01", periods=600, freq="15min")
    close = 3700 * np.exp(np.cumsum(rng.normal(0, 0.0007, len(idx))))
    close = np.round(close, 2)
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + rng.uniform(0, 1, len(idx))
    low = np.minimum(open_, close) - rng.uniform(0, 1, len(idx))
    vol = rng.uniform(1, 50, len(idx))
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol,
                         "taker_base": vol * rng.uniform(0.2, 0.8, len(idx))}, index=idx)


@pytest.mark.parametrize("cut", [150, 300, 599])
def test_intraday_features_no_lookahead(bars, cut):
    """Features of bar t are identical whether or not later bars exist."""
    t = bars.index[cut]
    full = I.intraday_features(bars)
    trunc = I.intraday_features(bars.loc[:t])
    pd.testing.assert_series_equal(full.loc[t], trunc.loc[t], check_names=False)


def test_intraday_label_and_flat_bars(bars):
    b = bars.copy()
    b.iloc[200, b.columns.get_loc("close")] = b["close"].iloc[199]  # unchanged next close
    df, _ = I.build_intraday_dataset(b)
    t = b.index[199]
    assert np.isnan(df.loc[t, "target"]) and df.loc[t, "flat_next"] == 1.0
    t2 = b.index[300]
    assert df.loc[t2, "target"] == float(b["close"].iloc[301] > b["close"].iloc[300])


def test_to_signal_thresholds():
    s = I.to_signal(np.array([0.30, 0.44, 0.45, 0.50, 0.58, 0.59]), lo=0.44, hi=0.58)
    assert s.tolist() == ["SELL", "SELL", "HOLD", "HOLD", "BUY", "BUY"]


def test_signal_quality_counts():
    sig = np.array(["BUY", "BUY", "SELL", "HOLD", "SELL"])
    r = pd.Series([0.001, -0.001, -0.002, 0.0, 0.0])
    q = I.signal_quality(sig, r, fee=0.001)
    assert q["BUY"]["count"] == 2 and q["BUY"]["hit_rate"] == 0.5
    assert q["SELL"]["count"] == 2 and q["SELL"]["hit_rate"] == 1.0  # flat bar ignored
    assert q["round_trip_fee_bps"] == pytest.approx(20)


@pytest.mark.parametrize("now,expected", [
    ("2026-12-09T13:59:59", 9.0),     # just before the bar closes
    ("2026-12-09T14:00:03", 5.0),     # inside the settling delay
    ("2026-12-09T14:00:09", 899.0),   # just after a refresh: wait for the next bar
    ("2026-12-09T23:52:00", 488.0),   # crosses midnight
])
def test_scheduler_timing(now, expected):
    t = datetime.fromisoformat(now).replace(tzinfo=timezone.utc)
    assert seconds_to_next_refresh(t) == pytest.approx(expected)
