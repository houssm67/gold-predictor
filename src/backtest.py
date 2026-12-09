"""Long-or-flat backtest with proportional trading fees.

Signal at the close of day t (prediction for t+1) sets the position held from
close t to close t+1, so the strategy earns ``position_t * next_ret_t``. A fee
of ``fee`` is charged on every change of position (entry or exit).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

PERIODS_PER_YEAR = 365  # PAXG trades every day


def run_backtest(position: pd.Series, next_ret: pd.Series, fee: float = config.FEE) -> pd.DataFrame:
    """Daily strategy returns and equity curve.

    ``position`` is 0/1 indexed by signal date; the first day counts as a trade
    if the position is 1 (we start flat).
    """
    pos = position.astype(float)
    trades = pos.diff().abs().fillna(pos.iloc[0])
    ret = pos * next_ret - fee * trades
    return pd.DataFrame({"position": pos, "trade": trades, "ret": ret, "equity": (1 + ret).cumprod()})


def stats(bt: pd.DataFrame) -> dict[str, float]:
    """Total return, annualised Sharpe (rf=0), max drawdown, number of trades, exposure."""
    r = bt["ret"]
    eq = bt["equity"]
    sd = r.std()
    return {
        "total_return": eq.iloc[-1] - 1,
        "sharpe": (r.mean() / sd * np.sqrt(PERIODS_PER_YEAR)) if sd > 0 else np.nan,
        "max_drawdown": (eq / eq.cummax() - 1).min(),
        "n_trades": int(bt["trade"].sum()),
        "exposure": bt["position"].mean(),
    }


def buy_and_hold(next_ret: pd.Series, fee: float = config.FEE) -> pd.DataFrame:
    """Hold from the first day to the end, paying one entry fee."""
    return run_backtest(pd.Series(1.0, index=next_ret.index), next_ret, fee)
