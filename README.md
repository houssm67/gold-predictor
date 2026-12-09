# Gold signal lab: PAXG/USDT direction research + live dashboard

Can price signals, macro data and news sentiment predict gold's next move? This project answers that **honestly**, then puts the answer on a live trading-style dashboard.

![Live dashboard demo](docs/media/demo.gif)

**▶ [Watch the 50-second demo (MP4)](docs/media/demo.mp4)** · **[Full report](REPORT.md)** · **[Every decision, explained](DECISIONS.md)**

> ⚠️ **Research project only. Not financial advice.** The code never places orders and needs no exchange key.

## Two results

| | Next **day** | Next **15 minutes** |
|---|---|---|
| Data | 2,294 daily bars + 6 FRED macro series + news tone | 138k bars of 15-minute data, with order flow |
| Best out-of-sample accuracy | 51.6% (coin flip lands anywhere in 45.7–54.3%) | **51.1% on 32,221 bars** (coin flip: 49.5–50.5%) |
| Verdict | **No signal.** Every model is a coin flip. | **A real edge…** that is ~120× smaller than Binance's fees |
| Strategy vs buy-and-hold | Loses after fees | +10% before fees, **−99.9% after 0.1% fees** |

The lesson: a statistically real edge can still be untradeable. Leakage tests prove that no feature at time *t* sees *t+1* (one test even checks that the leakage test catches a deliberately leaky feature).

## The live dashboard

```powershell
python dashboard.py
```

This opens <http://127.0.0.1:8050>.

![Dashboard](docs/media/dashboard-full.png)

| | |
|---|---|
| ![Signal, live price, edge vs cost](docs/media/top-cards.png) | **Signal every 15 minutes.** BUY / SELL / HOLD for the next bar with the model's P(up), the **live price streamed every second** from Binance, and the measured edge next to the fee, always on screen. |
| ![Chart](docs/media/chart.png) | **24-hour candles** with every past signal marked. The bar still forming is drawn dashed and moves live. |
| ![News](docs/media/news.png) | **Gold news** from the last 24 h (Google News, refreshed every 5 min), each headline tagged positive / neutral / negative by **FinBERT**. Context only: news is not a model input. |
| ![History](docs/media/signal-history.png) | **Every signal is checked**: ✓ or ✗ as soon as the next bar closes. Bars inside the training data are tagged *in-sample*. |
| ![Track record](docs/media/track-record.png) | **Track record**: a live hit rate on data the model never saw, plus the 2026 test results and the backtest with and without fees. |

It refreshes itself 8 s after every 15-minute bar closes. **Enable alerts** gives a browser notification and a beep on each BUY or SELL. Add `--retrain` to download the latest bars and retrain first (about 4 minutes).

## Daily study at a glance

| | Test (2025-07 → 2026-12, 525 days) | Walk-forward (2024-07 → 2026-12, 890 days) |
|---|---|---|
| Best model accuracy / ROC-AUC | 51.6% / 0.50 (price+macro+news, XGBoost) | 50.1% / 0.50 (price+macro+news, logreg) |
| "Always up" baseline accuracy | 50.1% | 51.0% |
| Coin-flip 95% band | 45.7% – 54.3% | 46.7% – 53.3% |
| Buy & hold return / Sharpe | +11.4% / 0.41 | +61.1% / 0.94 |
| Best model strategy return / Sharpe | −0.0% / 0.08 | −3.7% / −0.05 |

![equity](reports/equity_walkforward.png)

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
app/index.html        dashboard page (vanilla JS + SVG chart, no CDN)
docs/media/           screenshots, demo GIF/MP4, LinkedIn video
src/config.py         paths, symbols, FRED series, split dates, fee
src/collect.py        Binance klines, FRED, GDELT timeline/headlines, FinBERT
src/features.py       causal features (price, macro lagged 1d, news lagged 1d) + label
src/models.py         time split, baselines, LR / RF / XGBoost, walk-forward
src/backtest.py       long-or-flat backtest with 0.1% fees
tests/                leakage tests (incl. a test that the leakage test works), backtest and split tests
data/raw/             cached raw data (public market/macro/news aggregates)
reports/              tables (CSV), plots (PNG), run_log.txt, summary.json
```
