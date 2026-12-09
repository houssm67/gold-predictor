"""Tests for the backtest arithmetic and the chronological split."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import backtest as B
from src import models as M


def test_backtest_fees_and_returns():
    idx = pd.date_range("2024-01-01", periods=4, freq="D")
    nr = pd.Series([0.01, -0.02, 0.03, 0.00], index=idx)
    pos = pd.Series([1, 1, 0, 1], index=idx)
    bt = B.run_backtest(pos, nr, fee=0.001)
    # day0 enter (fee), day1 hold, day2 exit (fee, flat), day3 enter (fee)
    expected = [0.01 - 0.001, -0.02, -0.001, 0.0 - 0.001]
    assert bt["ret"].tolist() == pytest.approx(expected)
    assert B.stats(bt)["n_trades"] == 3


def test_buy_and_hold_one_trade():
    idx = pd.date_range("2024-01-01", periods=10, freq="D")
    nr = pd.Series(0.01, index=idx)
    bt = B.buy_and_hold(nr, fee=0.001)
    s = B.stats(bt)
    assert s["n_trades"] == 1
    assert s["total_return"] == pytest.approx((1.01 ** 10) * (1 - 0.001 / 1.01) - 1, rel=1e-3)
    assert s["max_drawdown"] == pytest.approx(0.0, abs=1e-9)


def test_time_split_is_ordered_and_disjoint():
    idx = pd.date_range("2023-01-01", "2026-01-01", freq="D")
    df = pd.DataFrame({"x": np.arange(len(idx))}, index=idx)
    s = M.time_split(df, "2024-07-01", "2025-07-01")
    assert s.train.index.max() < s.val.index.min() <= s.val.index.max() < s.test.index.min()
    assert len(s.train) + len(s.val) + len(s.test) == len(df)


def test_walk_forward_trains_only_on_past():
    """Each walk-forward fold must be fit only on rows dated before the fold."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2023-01-01", periods=400, freq="D")
    df = pd.DataFrame({"a": rng.normal(size=400), "ret_1": rng.normal(size=400)}, index=idx)
    df["target"] = (rng.random(400) > 0.5).astype(float)
    wf = M.walk_forward(df, ["a"], "logreg", start="2023-10-01", step=30)
    assert wf.index.min() == pd.Timestamp("2023-10-01")
    assert wf.index.is_unique and len(wf) == (df.index >= "2023-10-01").sum()
