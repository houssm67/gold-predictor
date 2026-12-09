"""Tests for feature code, focused on look-ahead leakage."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import features as F


@pytest.fixture
def px() -> pd.DataFrame:
    """Synthetic random-walk OHLCV over 300 calendar days."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2022-01-01", periods=300, freq="D")
    close = 1800 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
    open_ = close * (1 + rng.normal(0, 0.002, len(idx)))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, len(idx)))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, len(idx)))
    vol = rng.uniform(100, 1000, len(idx))
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


@pytest.fixture
def macro() -> pd.DataFrame:
    """Business-day macro series with gaps, like FRED."""
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2021-12-01", "2022-10-31")
    df = pd.DataFrame({
        "usd_broad": 120 + np.cumsum(rng.normal(0, 0.2, len(idx))),
        "real_yield_10y": 1 + np.cumsum(rng.normal(0, 0.03, len(idx))),
    }, index=idx)
    df.iloc[::17, 0] = np.nan
    return df


@pytest.fixture
def headlines() -> pd.DataFrame:
    """Scored headlines with timestamps spread over the period."""
    rng = np.random.default_rng(2)
    ts = pd.to_datetime("2022-01-01") + pd.to_timedelta(rng.uniform(0, 300 * 86400, 2000), unit="s")
    return pd.DataFrame({"seendate": ts, "score": rng.uniform(-1, 1, len(ts))})


def _build(px, macro, headlines):
    df, sets = F.build_dataset(px, macro, F.daily_from_headlines(headlines))
    return df[sets["price_macro_news"]]


news = headlines  # fixture alias used by the leakage tests below


def _feats(px, macro, headlines):
    f, _ = F.build_features(px, macro, F.daily_from_headlines(headlines))
    return f


@pytest.mark.parametrize("cut", [60, 120, 200, 280])
def test_no_lookahead_truncation(px, macro, news, cut):
    """Features at day t must be identical whether or not any data after t exists.

    Features are built on the full history and again on history cut at the end
    of day t (prices, macro and news all cut), and row t must match exactly.
    """
    t = px.index[cut]
    full = _feats(px, macro, news)
    trunc = _feats(px.loc[:t], macro.loc[:t], news[news["seendate"] < t + pd.Timedelta(days=1)])
    assert trunc.index[-1] == t
    pd.testing.assert_series_equal(full.loc[t], trunc.loc[t], check_names=False)


@pytest.mark.parametrize("cut", [100, 200])
def test_future_perturbation_does_not_change_past(px, macro, news, cut):
    """Scrambling every value after day t must leave features at <= t unchanged."""
    t = px.index[cut]
    base = _build(px, macro, news)
    px2, macro2, news2 = px.copy(), macro.copy(), news.copy()
    after = px2.index > t
    px2.loc[after, :] = px2.loc[after, :].values[::-1] * 1.5
    macro2.loc[macro2.index > t - pd.Timedelta(days=1), :] *= -3
    news2.loc[news2["seendate"] >= t + pd.Timedelta(days=1), "score"] = 1.0
    pert = _build(px2, macro2, news2)
    pd.testing.assert_frame_equal(base.loc[:t], pert.loc[:t])


def test_macro_is_lagged_one_day(macro):
    """Row t of macro features may only reflect FRED values dated t-1 or earlier."""
    idx = pd.date_range("2022-02-01", "2022-03-31", freq="D")
    base = F.macro_features(macro, idx)
    m2 = macro.copy()
    day = pd.Timestamp("2022-03-01")  # a Tuesday with data
    m2.loc[day, "real_yield_10y"] += 5.0
    shocked = F.macro_features(m2, idx)
    assert base.loc[day, "real_yield_10y_chg1"] == shocked.loc[day, "real_yield_10y_chg1"]
    assert shocked.loc[day + pd.Timedelta(days=1), "real_yield_10y_chg1"] != \
        base.loc[day + pd.Timedelta(days=1), "real_yield_10y_chg1"]


def test_news_is_lagged_one_day(headlines):
    """Row t of news features may only reflect articles from day t-1 or earlier."""
    idx = pd.date_range("2022-02-01", "2022-03-31", freq="D")
    daily = F.daily_from_headlines(headlines)
    base = F.news_features(daily, idx)
    d2 = daily.copy()
    day = pd.Timestamp("2022-03-01")
    d2.loc[day, "sent"] = 0.99
    shocked = F.news_features(d2, idx)
    assert base.loc[day, "news_sent"] == shocked.loc[day, "news_sent"]
    assert shocked.loc[day + pd.Timedelta(days=1), "news_sent"] == pytest.approx(0.99)


def test_leakage_check_catches_a_leaky_feature(px, monkeypatch):
    """Sanity check of the check itself: a feature using t+1 data must fail it."""
    orig = F.price_features

    def leaky(p):
        f = orig(p)
        f["peek"] = p["close"].shift(-1)  # deliberately uses tomorrow's close
        return f

    monkeypatch.setattr(F, "price_features", leaky)
    t = px.index[150]
    full, _ = F.build_features(px)
    trunc, _ = F.build_features(px.loc[:t])
    with pytest.raises(AssertionError):
        pd.testing.assert_series_equal(full.loc[t], trunc.loc[t], check_names=False)


def test_target_is_next_day_direction(px):
    tgt = F.make_target(px["close"])
    c = px["close"]
    for i in (5, 50, 150):
        assert tgt["target"].iloc[i] == float(c.iloc[i + 1] > c.iloc[i])
        assert tgt["next_ret"].iloc[i] == pytest.approx(c.iloc[i + 1] / c.iloc[i] - 1)
    assert np.isnan(tgt["target"].iloc[-1])


def test_features_do_not_contain_target(px, macro, news):
    """No feature column should be (almost) perfectly correlated with the label."""
    df, sets = F.build_dataset(px, macro, F.daily_from_headlines(news))
    corr = df[sets["price_macro_news"]].corrwith(df["next_ret"]).abs()
    assert corr.max() < 0.5


def test_rsi_bounds(px):
    r = F.rsi(px["close"]).dropna()
    assert ((r >= 0) & (r <= 100)).all()


def test_feature_sets_without_optional_data(px):
    df, sets = F.build_dataset(px)
    assert list(sets) == ["price"]
    assert "target" in df and df["target"].isin([0, 1]).all()
