"""15-minute signal model for PAXG/USDT.

Same rules as the daily study: causal features only, chronological split,
tuning on validation only, walk-forward check, fees in the backtest.

Label: 1 if the next 15-minute bar closes above this bar's close, 0 if below.
Bars where the next close is unchanged (~18% of bars) are neither up nor down;
they are left out of training and of the accuracy metrics, but they stay in the
backtest (holding through them costs nothing, and fees are still paid).

The model turns P(up) into a BUY / SELL / HOLD signal using thresholds set on
the validation period (top and bottom 20% of predicted probabilities).
"""
from __future__ import annotations

import json
import logging
import pickle
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import backtest as B
from . import collect, config
from . import features as F
from . import models as M

log = logging.getLogger(__name__)

INTERVAL = "15m"
BARS_PER_DAY = 96
PERIODS_PER_YEAR = 365 * BARS_PER_DAY
HISTORY_START = "2023-01-01"
VAL_START = "2025-07-01"
TEST_START = "2026-01-01"
SIGNAL_QUANTILE = 0.20  # BUY = top 20% of P(up) on validation, SELL = bottom 20%
LIVE_BARS = 1000  # bars fetched for live features (warm-up for EMAs/RSI)

RAW_PATH = config.DATA_RAW / "prices_15m.csv.gz"  # gzip CSV: Parquet's DLL is blocked by Windows app control


def read_15m() -> pd.DataFrame:
    """Load the cached 15-minute bars."""
    return pd.read_csv(RAW_PATH, index_col=0, parse_dates=True)
MODEL_DIR = config.ROOT / "models"
MODEL_PATH = MODEL_DIR / "intraday_model.pkl"
META_PATH = MODEL_DIR / "intraday_meta.json"


# --------------------------------------------------------------------------- data
def collect_15m(start: str = HISTORY_START) -> pd.DataFrame:
    """Download 15-minute klines (resuming from the cached file) to data/raw."""
    old = read_15m() if RAW_PATH.exists() else None
    if old is not None and "taker_base" in old:
        new = collect.fetch_binance_klines(interval=INTERVAL, start=str(old.index.max()))
        df = pd.concat([old, new]).loc[lambda d: ~d.index.duplicated(keep="last")].sort_index()
    else:
        df = collect.fetch_binance_klines(interval=INTERVAL, start=start)
    df.to_csv(RAW_PATH, compression="gzip")
    log.info("15m bars: %d (%s -> %s)", len(df), df.index.min(), df.index.max())
    return df


# --------------------------------------------------------------------------- features
def intraday_features(px: pd.DataFrame) -> pd.DataFrame:
    """Technical features on 15-minute bars plus order flow and time of day.

    Reuses the daily strategy features (windows are counted in bars), and adds
    1-hour/1-day returns and volatility, taker-buy share and calendar features.
    Row t uses bars up to and including t only.
    """
    f = F.price_features(px)
    c = px["close"]
    logret = np.log(c).diff()
    f["ret_4"] = np.log(c / c.shift(4))                    # 1 hour
    f["ret_96"] = np.log(c / c.shift(BARS_PER_DAY))        # 1 day
    f["vol_96"] = logret.rolling(BARS_PER_DAY, min_periods=BARS_PER_DAY).std()
    f["vol_ratio"] = f["vol_10"] / f["vol_96"]
    taker = (px["taker_base"] / px["volume"].replace(0, np.nan)).fillna(0.5)
    f["taker_buy_share"] = taker
    f["taker_buy_share_4"] = taker.rolling(4, min_periods=4).mean()
    f["flat_bar"] = (logret == 0).astype(float)
    f["flat_share_16"] = f["flat_bar"].rolling(16, min_periods=16).mean()
    minutes = px.index.hour * 60 + px.index.minute
    f["tod_sin"] = np.sin(2 * np.pi * minutes / 1440)
    f["tod_cos"] = np.cos(2 * np.pi * minutes / 1440)
    f["weekend"] = (px.index.dayofweek >= 5).astype(float)
    return f


def build_intraday_dataset(px: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Features + next-bar label. Drops warm-up rows and the last (unlabelled) bar."""
    feats = intraday_features(px)
    cols = list(feats.columns)
    nxt = px["close"].shift(-1)
    df = feats.copy()
    df["close"] = px["close"]
    df["next_ret"] = nxt / px["close"] - 1
    df["target"] = np.where(nxt > px["close"], 1.0, np.where(nxt < px["close"], 0.0, np.nan))
    df.loc[nxt.isna(), "target"] = np.nan
    df["flat_next"] = (nxt == px["close"]).astype(float)
    df = df[df[cols].notna().all(axis=1) & df["next_ret"].notna()]
    return df, cols


# --------------------------------------------------------------------------- signals
def to_signal(p: np.ndarray | float, lo: float, hi: float) -> np.ndarray:
    """Map P(up) to 'BUY' (p >= hi), 'SELL' (p <= lo) or 'HOLD'."""
    p = np.atleast_1d(p)
    return np.where(p >= hi, "BUY", np.where(p <= lo, "SELL", "HOLD"))


def signal_quality(sig: np.ndarray, next_ret: pd.Series, fee: float = config.FEE) -> dict:
    """How often BUY/SELL signals were right, and their average next-bar move vs. the fee."""
    out = {}
    r = next_ret.to_numpy()
    for s, sign in (("BUY", 1), ("SELL", -1)):
        m = sig == s
        moved = m & (r != 0)
        out[s] = {
            "count": int(m.sum()),
            "hit_rate": float((np.sign(r[moved]) == sign).mean()) if moved.any() else float("nan"),
            "avg_move_bps": float(r[m].mean() * 1e4 * sign) if m.any() else float("nan"),
        }
    out["HOLD"] = {"count": int((sig == "HOLD").sum())}
    out["round_trip_fee_bps"] = 2 * fee * 1e4
    return out


def _bt_stats(bt: pd.DataFrame) -> dict:
    s = B.stats(bt)
    r = bt["ret"]
    s["sharpe"] = float(r.mean() / r.std() * np.sqrt(PERIODS_PER_YEAR)) if r.std() > 0 else float("nan")
    return {k: float(v) for k, v in s.items()}


# --------------------------------------------------------------------------- training
def train_and_evaluate(px: pd.DataFrame, wf_step_days: int = 30) -> dict:
    """Fit, evaluate and save the live model. Returns the metadata dict."""
    df, cols = build_intraday_dataset(px)
    tr = df[df.index < VAL_START]
    va = df[(df.index >= VAL_START) & (df.index < TEST_START)]
    te = df[df.index >= TEST_START]
    lab = lambda d: d[d["target"].notna()]  # noqa: E731
    log.info("15m rows train/val/test = %d/%d/%d", len(tr), len(va), len(te))

    grids = {"logreg": [{"C": 0.001}, {"C": 0.01}, {"C": 0.1}],
             "xgboost": [{"max_depth": 2}, {"max_depth": 4}]}
    results = {}
    best_name, best_params, best_auc = None, None, -np.inf
    for name, grid in grids.items():
        for params in grid:
            m = M.make_model(name, params)
            if name == "xgboost":
                m.set_params(model__n_estimators=300, model__tree_method="hist")
            m.fit(lab(tr)[cols], lab(tr)["target"])
            auc = roc_auc_score(lab(va)["target"], m.predict_proba(lab(va)[cols])[:, 1])
            results[f"{name} {json.dumps(params)}"] = {"val_auc": float(auc)}
            log.info("%s %s val AUC %.4f", name, params, auc)
            if auc > best_auc:
                best_name, best_params, best_auc = name, params, auc

    def fit(d: pd.DataFrame):
        m = M.make_model(best_name, best_params)
        if best_name == "xgboost":
            m.set_params(model__n_estimators=300, model__tree_method="hist")
        return m.fit(lab(d)[cols], lab(d)["target"])

    # thresholds from validation predictions of the train-only model
    p_val = fit(tr).predict_proba(va[cols])[:, 1]
    lo, hi = np.quantile(p_val, [SIGNAL_QUANTILE, 1 - SIGNAL_QUANTILE])

    # one-shot test: refit on train+val, score test once
    trval = pd.concat([tr, va])
    p_te = fit(trval).predict_proba(te[cols])[:, 1]
    yl = te["target"].notna().to_numpy()
    y = te["target"].to_numpy()[yl].astype(int)
    pt = p_te[yl]
    test_metrics = M.metrics(y, (pt > 0.5).astype(int), pt)
    sig_te = to_signal(p_te, lo, hi)
    test_quality = signal_quality(sig_te, te["next_ret"])

    # backtests on test: long when BUY, flat otherwise (spot, no shorting)
    pos = pd.Series((sig_te == "BUY").astype(float), index=te.index)
    bt_fee = B.run_backtest(pos, te["next_ret"], fee=config.FEE)
    bt_gross = B.run_backtest(pos, te["next_ret"], fee=0.0)
    bh = B.buy_and_hold(te["next_ret"])
    backtest = {"buy_and_hold": _bt_stats(bh), "signals_with_fees": _bt_stats(bt_fee),
                "signals_no_fees": _bt_stats(bt_gross)}
    equity = pd.DataFrame({"buy_and_hold": bh["equity"], "signals_with_fees": bt_fee["equity"],
                           "signals_no_fees": bt_gross["equity"]})
    equity.resample("1D").last().to_csv(config.REPORTS / "intraday_equity_test.csv")

    # walk-forward (expanding, monthly refits) over val + test, same thresholds rule
    wf = []
    starts = pd.date_range(VAL_START, df.index.max(), freq=f"{wf_step_days}D")
    for s0, s1 in zip(starts, list(starts[1:]) + [df.index.max() + pd.Timedelta(minutes=15)]):
        train, fold = df[df.index < s0], df[(df.index >= s0) & (df.index < s1)]
        if fold.empty:
            continue
        m = M.make_model(best_name, best_params)
        if best_name == "xgboost":
            m.set_params(model__n_estimators=300, model__tree_method="hist")
        m.fit(lab(train)[cols], lab(train)["target"])
        wf.append(pd.DataFrame({"proba": m.predict_proba(fold[cols])[:, 1], "target": fold["target"],
                                "next_ret": fold["next_ret"]}, index=fold.index))
    wf = pd.concat(wf)
    wl = wf[wf["target"].notna()]
    wf_metrics = M.metrics(wl["target"].astype(int).to_numpy(), (wl["proba"] > 0.5).astype(int).to_numpy(),
                           wl["proba"].to_numpy())

    # baselines on test (moved bars only)
    tl = te[te["target"].notna()]
    prev_up = (tl["ret_1"] > 0).astype(int).to_numpy()
    baselines = {
        "always_up_accuracy": float(tl["target"].mean()),
        "prev_bar_direction_accuracy": float((prev_up == tl["target"].astype(int).to_numpy()).mean()),
        "opposite_prev_bar_accuracy": float((1 - prev_up == tl["target"].astype(int).to_numpy()).mean()),
    }

    # final live model: refit on all labelled history
    final = fit(df)
    MODEL_DIR.mkdir(exist_ok=True)
    with open(MODEL_PATH, "wb") as fh:
        pickle.dump(final, fh)
    n_test = int(yl.sum())
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_until": str(df.index.max()),
        "interval": INTERVAL, "symbol": config.SYMBOL, "features": cols,
        "model": best_name, "params": best_params, "grid_results": results,
        "thresholds": {"sell_below": float(lo), "buy_above": float(hi)},
        "periods": {"train": [str(tr.index.min()), str(tr.index.max())],
                    "val": [str(va.index.min()), str(va.index.max())],
                    "test": [str(te.index.min()), str(te.index.max())]},
        "test": {**{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in test_metrics.items()},
                 "coin_flip_band": [0.5 - 1.96 * np.sqrt(0.25 / n_test), 0.5 + 1.96 * np.sqrt(0.25 / n_test)]},
        "test_baselines": baselines,
        "test_signal_quality": test_quality,
        "walk_forward": {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in wf_metrics.items()},
        "walk_forward_signal_quality": signal_quality(to_signal(wf["proba"].to_numpy(), lo, hi), wf["next_ret"]),
        "test_backtest": backtest,
        "flat_next_bar_share": float(df["flat_next"].mean()),
        "median_abs_move_bps": float(df["next_ret"].abs().median() * 1e4),
    }
    META_PATH.write_text(json.dumps(meta, indent=2, default=float))
    return meta


# --------------------------------------------------------------------------- live
def load_model():
    """Load the saved live model and its metadata."""
    with open(MODEL_PATH, "rb") as fh:
        model = pickle.load(fh)
    return model, json.loads(META_PATH.read_text())


def live_signal(model, meta: dict, px: pd.DataFrame | None = None) -> dict:
    """Signal for the latest *closed* 15-minute bar, from fresh Binance data."""
    if px is None:
        px = collect.fetch_binance_klines(interval=INTERVAL, limit=LIVE_BARS)
    feats = intraday_features(px)[meta["features"]]
    row = feats.iloc[[-1]]
    p = float(model.predict_proba(row)[:, 1][0])
    th = meta["thresholds"]
    bar_open = px.index[-1]
    return {
        "bar_open": str(bar_open),
        "bar_close": str(bar_open + pd.Timedelta(minutes=15)),
        "next_bar_close": str(bar_open + pd.Timedelta(minutes=30)),
        "close": float(px["close"].iloc[-1]),
        "p_up": p,
        "signal": str(to_signal(p, th["sell_below"], th["buy_above"])[0]),
        "features_complete": bool(row.notna().all(axis=1).iloc[0]),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    px = collect_15m() if not RAW_PATH.exists() else read_15m()
    meta = train_and_evaluate(px)
    print(json.dumps({k: meta[k] for k in ("model", "params", "thresholds", "test", "test_baselines",
                                            "test_signal_quality", "walk_forward", "test_backtest")},
                     indent=2, default=float))


if __name__ == "__main__":
    main()
