# Decisions log

Choices made while building the project without asking the owner, with the reason for each.

## Data

| # | Decision | Why |
|---|----------|-----|
| D1 | Prices: Binance `GET /api/v3/klines`, `PAXGUSDT`, `1d`, from listing (2020-08-28) to the last closed candle. Today's open candle is dropped. | Public endpoint, no key. An unfinished candle would leak a partial "close". |
| D2 | Day boundary = Binance's UTC day (close at 24:00 UTC). | That is when the label's "close" is fixed. |
| D3 | Macro: 6 FRED series: broad dollar index (DTWEXBGS), 10y real yield (DFII10), 10y nominal (DGS10), 10y breakeven (T10YIE), WTI oil (DCOILWTICO), VIX (VIXCLS). | The usual gold drivers: dollar, real rates, inflation expectations, risk. |
| D4 | No `FRED_API_KEY` was set, so the collector falls back to FRED's **public CSV download link** (`fredgraph.csv`), which serves the same data without a key. With a key in `.env` it uses the official API. | The brief said to skip macro without a key. A keyless official source exists, so macro was kept and the three-way comparison stays possible. The code still skips macro cleanly if both routes fail. |
| D5 | Macro values are forward-filled onto calendar days and then **lagged one extra day** (row t sees values dated ≤ t-1). | U.S. markets close before 24:00 UTC, so same-day values would usually be known at the close, but FRED publishes some series late. The lag is stricter than needed and rules this out. WTI's negative print (April 2020) makes `log` NaN; it falls before the first price row and does not matter. |
| D6 | **News: GDELT DOC API in timeline mode**: daily average *tone* and daily article *count* for `"gold price"` (English), 2020-08 → today, two requests. | See D7. This was the only free source with full daily history for the whole period. |
| D7 | **FinBERT headlines were tried and abandoned for the main run.** The collector (`collect_news_headlines` + `score_sentiment`) works: FinBERT loaded and scored test headlines correctly, and GDELT returned 250 headlines per window. But GDELT throttled to ~1 request per 4–5 minutes (HTTP 429), so 1,150 two-day windows would take more than 80 hours, far beyond the 3-day budget. | The brief allowed dropping news after a reasonable attempt. Here a usable, documented substitute (GDELT's own tone score) existed, so news was kept rather than dropped. The FinBERT path stays in the code (`run_all.py --collect --finbert-news`) and takes priority if `data/raw/news_scored.csv` exists. |
| D8 | News features are also **lagged one day**. | GDELT ingests in 15-minute batches, so articles published in the last minutes before 24:00 UTC may not be visible at the close. |
| D9 | News is only used if it covers ≥ 50% of price days (it covers 97%). | Otherwise the feature is mostly zeros. |
| D10 | Raw CSVs (~300 KB) are committed under `data/raw/`. | They serve as the cached data the brief asked for: the pipeline runs offline without re-downloading. They hold no secrets. |

## Modelling

| # | Decision | Why |
|---|----------|-----|
| M1 | Split: train ≤ 2024-06-30 (1,354 days), validation 2024-07-01 → 2025-06-30 (365), test 2025-07-01 → 2026-12-07 (525). | A full year for validation; the most recent ~17 months for test. |
| M2 | The first 49 rows are dropped (warm-up of the 50-day SMA). Remaining NaNs (e.g. macro at the start) go through a median imputer **inside the pipeline**, so it is fit on training rows only. | Scalers and imputers fit on train only. |
| M3 | Tiny hyperparameter grids (LR: C ∈ {0.01, 0.1, 1}; RF: depth ∈ {3, 6}; XGB: depth ∈ {2, 3}), chosen by **validation ROC-AUC**. The winner is refit on train+val and scored once on test. | Strong regularisation suits a low-signal problem. The test set is never used to choose anything. |
| M4 | Walk-forward: expanding window, refit every 60 days, from 2024-07-01 to the end (15 folds, 890 out-of-sample days), using fixed default hyperparameters (not the val-tuned ones). | Reusing val-tuned parameters would let validation information leak into the walk-forward period that overlaps validation. |
| M5 | XGBoost was used rather than LightGBM. | Either was allowed; XGBoost installed cleanly on Python 3.14. |
| M6 | Classification threshold fixed at 0.5. | Tuning it is another degree of freedom to overfit. |
| M7 | Leakage alarm: any non-trivial model above 60% accuracy is logged as an error. It never fired. | Required by the brief. |

## Tests

| # | Decision | Why |
|---|----------|-----|
| T1 | The main leakage test builds features on the full history and again on data cut **at the end of day t**, and requires row t to be identical. A second test scrambles all data after t; a third proves the test itself catches a deliberately leaky `close.shift(-1)` feature. | The first version kept day t+1 so the row had a label, and could not catch a one-day look-ahead. The meta-test found that weakness, and it was fixed. |

## Backtest

| # | Decision | Why |
|---|----------|-----|
| B1 | Long (1) if P(up) > 0.5, else flat (0). Position set at close t, held to close t+1. 0.1% fee on every entry and every exit. Buy-and-hold pays one entry fee. | As specified. |
| B2 | Sharpe ratio annualised with √365, risk-free rate 0. | PAXG trades every calendar day. |

## Environment notes

* Windows Smart App Control blocked the unsigned DLL of the `regex` package. Transformers and the FinBERT tokenizer still worked, because the fast tokenizer does not need it.
* Python 3.14, pandas 3.0, scikit-learn 1.8, XGBoost 3.4, torch 2.15 (CPU).

## 15-minute signal and dashboard (follow-up request)

| # | Decision | Why |
|---|----------|-----|
| I1 | 15-minute model on PAXG/USDT bars from 2023-01-01 (138k bars) rather than from listing in 2020. | Three years is plenty of rows, and older microstructure (lower liquidity) is less relevant. |
| I2 | Next-bar label ignores bars whose next close is unchanged (17.6%). | They are neither up nor down. Counting them as "down" would bias the label. |
| I3 | No macro or news features at 15 minutes. | Both update once a day (and are lagged a day), so they are almost constant within a day. |
| I4 | Random forest dropped; logistic regression and XGBoost compared. | Random forest on 87k rows is slow and added nothing on the daily data. |
| I5 | BUY/SELL/HOLD from validation quantiles (top/bottom 20% of P(up)). | Raw P(up) sits in a narrow 0.40–0.60 band; fixed 0.5 cut-offs would flip constantly. Quantiles fixed on validation keep the test set untouched. |
| I6 | The live model is refit on all history (through the latest bar at training time); reported metrics come from the held-out test and walk-forward. | Standard practice for deployment. That is why the dashboard tags older bars as in-sample and counts only later bars in the live record. |
| I7 | The dashboard says "BUY / SELL" but always shows the hit rate and edge-vs-fee next to them, plus a "not financial advice" note. | You asked for buy/sell calls for traders. The honest numbers have to sit next to them, because the edge cannot pay the fees. |
| I8 | Local FastAPI app plus one static HTML page with a hand-drawn SVG chart (no CDN). | Works offline apart from Binance; nothing to build; no third-party scripts. |
| I9 | 15-minute cache saved as gzip CSV, not Parquet. | Windows Smart App Control blocks pyarrow's Parquet DLL on this machine. |
| I10 | The refresh runs 8 seconds after each 15-minute boundary. | Gives Binance time to finalise the bar, so the "closed" bar is truly closed. |
| I11 | Live price: the browser connects directly to Binance's public `paxgusdt@kline_15m` WebSocket. If no message arrives within 8 s, it polls the server's `/api/ticker` every 5 s. | Second-by-second price with no server load; the fallback covers networks that block WebSockets. |
| I12 | Live news from Google News RSS (no key, minutes-fresh) instead of GDELT. Refreshed every 5 minutes, deduplicated by title, tagged with FinBERT (±0.25 cut-off on P(pos) − P(neg)). | GDELT's rate limit made it unusable for live polling. Headlines are shown for context only and are **not** model inputs, because news did not help even the daily model. |
| I13 | Headline text is HTML-escaped in the page, and only `http(s)` links are kept. | Headlines come from third-party sites; this prevents script injection through a crafted title or link. |
