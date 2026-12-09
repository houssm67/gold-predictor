# Gold next-day direction (PAXG/USDT)

A small, honest research project. It asks one question: can daily price/strategy signals, macro data and news sentiment predict whether gold (PAXG/USDT on Binance) closes **up or down tomorrow**?

> ⚠️ **Research project only. Not financial advice.** Nothing here is a recommendation to buy or sell anything. The code never places orders and needs no exchange key.

## Results at a glance

**No. Every model is indistinguishable from a coin flip, and no strategy beats buy-and-hold.**

| | Test (2025-07 → 2026-12, 525 days) | Walk-forward (2024-07 → 2026-12, 890 days) |
|---|---|---|
| Best model accuracy / ROC-AUC | 51.6% / 0.50 (price+macro+news, XGBoost) | 50.1% / 0.50 (price+macro+news, logreg) |
| "Always up" baseline accuracy | 50.1% | 51.0% |
| Coin-flip 95% band | 45.7% – 54.3% | 46.7% – 53.3% |
| Buy & hold return / Sharpe | +11.4% / 0.41 | +61.1% / 0.94 |
| Best model strategy return / Sharpe | −0.0% / 0.08 | −3.7% / −0.05 |

The leakage tests pass, and no result came near the 60% accuracy that would suggest leakage. Details, every model × feature set combination and the limitations are in **[REPORT.md](REPORT.md)**. Every judgment call is in **[DECISIONS.md](DECISIONS.md)**.

![equity](reports/equity_walkforward.png)

## Live 15-minute dashboard

```powershell
python dashboard.py
```

This opens <http://127.0.0.1:8050>. Every 15 minutes (8 s after each Binance bar closes) it pulls the latest PAXG/USDT bars from Binance's public API and shows:

- a **BUY / SELL / HOLD** signal for the next bar, with the model's probability that it closes up;
- the **live price, updated every second** from Binance's WebSocket stream (falls back to polling every 5 s if the stream is blocked);
- a 24-hour candle chart with past signals marked; the current, still-forming bar is drawn dashed and moves live;
- **gold news from the last 24 hours** (Google News RSS, refreshed every 5 minutes), each headline tagged positive / neutral / negative by FinBERT. For context only: news is not an input to the signal;
- recent signals with ✓/✗ once the next bar has closed;
- a live track record (only bars the model never saw);
- **edge vs. cost**: the measured gain per signal next to Binance's fee.

Click **Enable alerts** for a browser notification and a beep on each new BUY or SELL. Add `--retrain` to download the latest 15-minute bars and retrain before starting (about 4 minutes).

> **Read before using the signals.** On 2026 test data the signals were right about 52% of the time, which is statistically above chance. But the average gain per signal (≈0.2 bp) is about **100× smaller than the 0.1% + 0.1% Binance fee**. Trading every signal would have lost nearly everything; see REPORT.md §10. Treat it as a research display, not a trading system.

![dashboard](reports/dashboard.jpg)

## Install

Python 3.10+ (developed on 3.14).

```powershell
cd gold-predictor
python -m pip install -r requirements.txt
```

`torch` and `transformers` are only needed for the optional FinBERT news path.

## Run

```powershell
python run_all.py
```

This reproduces everything from the cached data in `data/raw/`: features, models, walk-forward, backtest, and the plots and tables in `reports/`. It takes about 1 minute.

To download fresh data first (Binance, FRED, GDELT):

```powershell
python run_all.py --collect
```

This takes about 10 minutes, mostly waiting out GDELT's rate limit.

Tests:

```powershell
python -m pytest
```

### Optional: FRED API key

Without a key, macro data comes from FRED's public CSV download, which works fine. To use the official API instead, get a free key at <https://fred.stlouisfed.org/docs/api/api_key.html>, then:

```powershell
Copy-Item .env.example .env
notepad .env   # set FRED_API_KEY=...
```

`.env` is git-ignored. Never put a Binance key with trading permissions in it; none is needed.

### Optional: FinBERT headline sentiment

```powershell
python run_all.py --collect --finbert-news
```

This crawls gold headlines from GDELT and scores them with `ProsusAI/finbert`. GDELT's rate limit makes this take **days** for the full history (progress is saved and resumes). When `data/raw/news_scored.csv` exists, it replaces the GDELT-tone news features.

## Layout

```
run_all.py            one command for the whole daily pipeline
dashboard.py          live 15-minute signal dashboard (FastAPI + app/index.html)
src/intraday.py       15-minute features, model, signals, evaluation
src/live_app.py       live engine: refresh every 15 min, signal log, JSON API
src/news_live.py      live gold headlines (Google News RSS) + FinBERT tags
models/               saved 15-minute model + metrics (intraday_meta.json)
src/config.py         paths, symbols, FRED series, split dates, fee
src/collect.py        Binance klines, FRED, GDELT timeline/headlines, FinBERT
src/features.py       causal features (price, macro lagged 1d, news lagged 1d) + label
src/models.py         time split, baselines, LR / RF / XGBoost, walk-forward
src/backtest.py       long-or-flat backtest with 0.1% fees
tests/                leakage tests (incl. a test that the leakage test works), backtest and split tests
data/raw/             cached raw data (public market/macro/news aggregates)
reports/              tables (CSV), plots (PNG), run_log.txt, summary.json
```
