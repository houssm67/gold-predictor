"""Live 15-minute signal dashboard (local web app).

Run:  python dashboard.py   then open http://127.0.0.1:8050

Every 15 minutes, a few seconds after the Binance bar closes, the server pulls
the latest closed PAXG/USDT 15-minute bars (public endpoint, no key), scores the
newest bar with the saved model, logs the signal to data/live/signals.csv and
fills in the outcome of earlier signals once the following bar has closed.

Signals are model outputs for research, not financial advice. The server never
places orders.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

from . import collect, config
from . import intraday as I
from .news_live import NewsFeed

log = logging.getLogger("live")
LIVE_DIR = config.ROOT / "data" / "live"
SIGNALS_PATH = LIVE_DIR / "signals.csv"
STATIC = config.ROOT / "app"
BAR = timedelta(minutes=15)
DELAY_AFTER_CLOSE = timedelta(seconds=8)  # give Binance a moment to finalise the bar
CHART_BARS = 96  # 24 hours


class Engine:
    """Holds the model, the latest bars and the signal log. Thread-safe."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        if not I.MODEL_PATH.exists():
            log.info("No saved model: training it first (a few minutes)...")
            px = I.collect_15m() if not I.RAW_PATH.exists() else I.read_15m()
            I.train_and_evaluate(px)
        self.model, self.meta = I.load_model()
        self.data_until = pd.Timestamp(self.meta["data_until"])
        self.bars: pd.DataFrame | None = None
        self.log = self._load_log()
        self.last_refresh: datetime | None = None
        self.last_error: str | None = None

    # ------------------------------------------------------------------ log
    @staticmethod
    def _load_log() -> pd.DataFrame:
        if SIGNALS_PATH.exists():
            return pd.read_csv(SIGNALS_PATH, parse_dates=["bar_open"]).set_index("bar_open")
        return pd.DataFrame(columns=["close", "p_up", "signal", "next_close", "outcome", "correct",
                                     "out_of_sample"]).rename_axis("bar_open")

    def _save_log(self) -> None:
        LIVE_DIR.mkdir(parents=True, exist_ok=True)
        self.log.to_csv(SIGNALS_PATH)

    # ------------------------------------------------------------------ refresh
    def refresh(self) -> None:
        """Fetch bars, score any new closed bars, resolve outcomes, save the log."""
        try:
            px = collect.fetch_binance_klines(interval=I.INTERVAL, limit=I.LIVE_BARS)
        except Exception as exc:  # network trouble: keep the last state
            self.last_error = f"Binance fetch failed: {exc}"
            log.warning(self.last_error)
            return
        feats = I.intraday_features(px)[self.meta["features"]]
        ok = feats.notna().all(axis=1)
        recent = feats[ok].iloc[-CHART_BARS:]
        p = self.model.predict_proba(recent)[:, 1]
        th = self.meta["thresholds"]
        sig = I.to_signal(p, th["sell_below"], th["buy_above"])
        with self.lock:
            # score each bar once; never rewrite a signal already logged
            for t, pu, s in zip(recent.index, p, sig):
                if t not in self.log.index:
                    self.log.loc[t, ["close", "p_up", "signal", "out_of_sample"]] = [
                        float(px.at[t, "close"]), float(pu), str(s), bool(t > self.data_until)]
            # outcomes: next bar's close vs this bar's close
            nxt = px["close"].shift(-1)
            for t in self.log.index[self.log["next_close"].isna()]:
                if t in nxt.index and not np.isnan(nxt.at[t]):
                    c0, c1 = float(self.log.at[t, "close"]), float(nxt.at[t])
                    out = "up" if c1 > c0 else "down" if c1 < c0 else "flat"
                    s = self.log.at[t, "signal"]
                    correct = (np.nan if s == "HOLD" or out == "flat"
                               else float((s == "BUY") == (out == "up")))
                    self.log.loc[t, ["next_close", "outcome", "correct"]] = [c1, out, correct]
            self.log = self.log.sort_index()
            self.bars = px
            self.last_refresh = datetime.now(timezone.utc)
            self.last_error = None
            self._save_log()
        log.info("refreshed: last bar %s signal %s", recent.index[-1], sig[-1])

    # ------------------------------------------------------------------ state
    def state(self) -> dict:
        """Everything the page needs, as JSON-ready python objects."""
        with self.lock:
            if self.bars is None or self.log.empty:
                return {"ready": False, "error": self.last_error}
            bars = self.bars.iloc[-CHART_BARS:]
            lg = self.log.copy()
        last_t = lg.index.max()
        last = lg.loc[last_t]
        oos = lg[lg["out_of_sample"].astype(bool)]
        decided = oos[oos["correct"].notna()]

        def rate(s: str) -> dict:
            d = decided[decided["signal"] == s]
            return {"n": int(len(d)), "hit_rate": float(d["correct"].mean()) if len(d) else None}

        th = self.meta["thresholds"]
        hist = lg.iloc[-40:][::-1].reset_index()
        history = [{
            "bar_open": t.isoformat(), "close": float(r["close"]), "p_up": float(r["p_up"]),
            "signal": r["signal"], "outcome": None if pd.isna(r["outcome"]) else r["outcome"],
            "correct": None if pd.isna(r["correct"]) else bool(r["correct"]),
            "out_of_sample": bool(r["out_of_sample"]),
        } for t, r in zip(hist["bar_open"], hist.to_dict("records"))]
        sig_by_t = lg["signal"].to_dict()
        candles = [{"t": t.isoformat(), "o": float(r.open), "h": float(r.high), "l": float(r.low),
                    "c": float(r.close), "sig": sig_by_t.get(t)} for t, r in bars.iterrows()]
        now = datetime.now(timezone.utc)
        next_close = (pd.Timestamp(last_t).tz_localize("UTC") + 2 * BAR).to_pydatetime()
        m = self.meta
        return {
            "ready": True,
            "now": now.isoformat(),
            "symbol": "PAXG/USDT",
            "current": {
                "bar_open": last_t.isoformat(),
                "bar_close": (last_t + BAR).isoformat(),
                "valid_until": next_close.isoformat(),
                "close": float(last["close"]),
                "p_up": float(last["p_up"]),
                "signal": last["signal"],
            },
            "thresholds": th,
            "change_24h": float(bars["close"].iloc[-1] / bars["close"].iloc[0] - 1),
            "candles": candles,
            "history": history,
            "live_record": {"since": (self.data_until + BAR).isoformat(), "decided": int(len(decided)),
                            "BUY": rate("BUY"), "SELL": rate("SELL"),
                            "overall_hit_rate": float(decided["correct"].mean()) if len(decided) else None},
            "model": {
                "name": m["model"], "trained_at": m["trained_at"], "data_until": m["data_until"],
                "test_period": m["periods"]["test"], "test_accuracy": m["test"]["accuracy"],
                "test_auc": m["test"]["roc_auc"], "coin_flip_band": m["test"]["coin_flip_band"],
                "n_test": m["test"]["n"], "walk_forward_accuracy": m["walk_forward"]["accuracy"],
                "signal_quality": m["test_signal_quality"], "backtest": m["test_backtest"],
                "median_abs_move_bps": m["median_abs_move_bps"],
            },
            "last_refresh": self.last_refresh.isoformat() if self.last_refresh else None,
            "error": self.last_error,
        }


def seconds_to_next_refresh(now: datetime | None = None) -> float:
    """Seconds until the next 15-minute boundary plus a short settling delay."""
    now = now or datetime.now(timezone.utc)
    floor = now.replace(minute=now.minute - now.minute % 15, second=0, microsecond=0)
    target = floor + BAR + DELAY_AFTER_CLOSE
    if floor + DELAY_AFTER_CLOSE > now:
        target = floor + DELAY_AFTER_CLOSE
    return (target - now).total_seconds()


ENGINE: Engine | None = None
NEWS: NewsFeed | None = None
NEWS_EVERY_S = 300  # headlines every 5 minutes (the feed also enforces its own back-off)


async def _scheduler() -> None:
    while True:
        await asyncio.sleep(seconds_to_next_refresh())
        await asyncio.to_thread(ENGINE.refresh)


async def _news_loop() -> None:
    while True:
        await asyncio.to_thread(NEWS.refresh)
        await asyncio.sleep(NEWS_EVERY_S)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global ENGINE, NEWS
    NEWS = NewsFeed()
    ENGINE = await asyncio.to_thread(Engine)
    await asyncio.to_thread(ENGINE.refresh)
    tasks = [asyncio.create_task(_scheduler()), asyncio.create_task(_news_loop())]
    yield
    for t in tasks:
        t.cancel()


app = FastAPI(title="PAXG 15-minute signal", lifespan=lifespan)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/state")
def api_state() -> JSONResponse:
    return JSONResponse({**ENGINE.state(), "news": NEWS.state()})


@app.get("/api/ticker")
def api_ticker() -> JSONResponse:
    """Fallback live price (the page normally streams it straight from Binance)."""
    try:
        r = requests.get("https://api.binance.com/api/v3/ticker/price",
                         params={"symbol": config.SYMBOL}, timeout=10)
        r.raise_for_status()
        return JSONResponse({"price": float(r.json()["price"]),
                             "time": datetime.now(timezone.utc).isoformat()})
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)


@app.post("/api/refresh")
async def api_refresh() -> JSONResponse:
    await asyncio.to_thread(ENGINE.refresh)
    await asyncio.to_thread(NEWS.refresh)
    return JSONResponse({**ENGINE.state(), "news": NEWS.state()})
