# Predicting next-day direction of gold (PAXG/USDT): report

**Short answer: none of the models predicts tomorrow's direction better than a coin flip, and none of the trading strategies beats buy-and-hold.** The pipeline itself is careful and leak-free. The result is negative, and this report states it plainly.

## 1. Problem

* **Asset:** PAXG/USDT on Binance, a token backed 1:1 by one troy ounce of gold, traded 24/7.
* **Target:** `1` if close(t+1) > close(t), else `0`. Daily candles close at 24:00 UTC.
* **Constraint:** every feature in row t must be known at the close of day t.

## 2. Data

| Source | What | Period | Notes |
|---|---|---|---|
| Binance public klines | Daily OHLCV, PAXG/USDT | 2020-08-28 → 2026-12-08 (2,294 days) | No key needed |
| FRED (keyless CSV; API if `FRED_API_KEY` is set) | Dollar index, 10y real yield, 10y yield, 10y breakeven, WTI, VIX | 2020-01 → 2026-12 | Business days, forward-filled, lagged 1 day |
| GDELT DOC API (timeline mode) | Daily mean tone and article count for `"gold price"` news | 2020-08 → 2026-12 (97% of days have articles; ~76k articles) | Lagged 1 day |

The planned news source was FinBERT on individual headlines. The FinBERT code works, but GDELT throttled headline downloads to about one request every 4 minutes, so a full history would have taken more than 80 hours. GDELT's own tone score was used instead (DECISIONS.md D6–D7).

Class balance: up-days are **48.4% of train**, 52.3% of validation and 50.1% of test. Training mostly covers a sideways/down stretch for gold (2021–2022), while validation and test are a strong rally.

## 3. Method

**Features (40 in total)**

* *Price/strategy (22):* log returns over 1/2/5/10/20 days; SMA 5/20 and 10/50 ratios plus a crossover flag; price vs SMA20/50; EMA 12/26 ratio; RSI(14); MACD and histogram (scaled by price); Bollinger %b and width; ATR(14)/price; 10- and 20-day realised volatility; high–low range; 1-day volume change and volume vs its 20-day mean.
* *Macro (12):* 1-day and 5-day changes of the 6 FRED series (differences for yields and VIX, log changes for the dollar and oil).
* *News (6):* daily tone, log article count, 7-day count-weighted tone, 7-day count, week-on-week tone change, count vs its 30-day mean.

**Split:** train ≤ 2024-06-30 (1,354 rows) · validation 2024-07 → 2025-06 (365) · test 2025-07 → 2026-12 (525). The data is never shuffled. Imputer and scaler sit inside the sklearn pipeline, so they are fit on train only.

**Models:** logistic regression, random forest and XGBoost, each with a 2–3-point grid chosen by validation ROC-AUC, then refit on train+val and scored **once** on test. The baselines are *always up* and *repeat the previous day's direction*.

**Walk-forward:** expanding window refit every 60 days, from 2024-07-01 to the end: 15 folds, 890 out-of-sample days, fixed default hyperparameters.

**Leakage controls:** see section 6.

## 4. Results

**How to read these numbers.** With 525 test days, a pure coin flip gives an accuracy between **45.7% and 54.3%** 95% of the time (±1.96·√(0.25/525)). For the 890 walk-forward days the band is **46.7%–53.3%**. Every model below falls inside these bands.

### 4.1 Holdout test (2025-07-01 → 2026-12-07, n = 525)

| Feature set | Model | Params (chosen on val) | Accuracy | Bal. acc. | F1 | ROC-AUC | TN | FP | FN | TP |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| – | always up | – | 0.501 | 0.500 | 0.668 | – | 0 | 262 | 0 | 263 |
| – | previous-day direction | – | 0.472 | 0.472 | 0.474 | 0.472 | 123 | 139 | 138 | 125 |
| price | logreg | C=0.01 | 0.488 | 0.488 | 0.503 | 0.470 | 120 | 142 | 127 | 136 |
| price | random forest | depth=3 | 0.490 | 0.490 | 0.490 | 0.476 | 128 | 134 | 134 | 129 |
| price | XGBoost | depth=2 | 0.501 | 0.501 | 0.502 | 0.484 | 131 | 131 | 131 | 132 |
| price+macro | logreg | C=0.01 | 0.505 | 0.505 | 0.520 | 0.485 | 124 | 138 | 122 | 141 |
| price+macro | random forest | depth=3 | 0.490 | 0.490 | 0.481 | 0.488 | 133 | 129 | 139 | 124 |
| price+macro | XGBoost | depth=2 | 0.497 | 0.497 | 0.490 | 0.498 | 134 | 128 | 136 | 127 |
| price+macro+news | logreg | C=0.01 | 0.514 | 0.514 | 0.483 | 0.515 | 151 | 111 | 144 | 119 |
| price+macro+news | random forest | depth=3 | 0.507 | 0.507 | 0.483 | 0.492 | 145 | 117 | 142 | 121 |
| price+macro+news | XGBoost | depth=3 | 0.516 | 0.516 | 0.490 | 0.501 | 149 | 113 | 141 | 122 |

Validation-period scores are in `reports/results_holdout.csv` (validation AUCs 0.486–0.520). Confusion matrices: `reports/confusion_matrices_test.png`.

### 4.2 Walk-forward (2024-07-01 → 2026-12-07, n = 890, 15 folds)

| Feature set | Model | Accuracy | Bal. acc. | F1 | ROC-AUC | Fold acc. mean ± sd |
|---|---|---:|---:|---:|---:|---:|
| price | logreg | 0.471 | 0.474 | 0.395 | 0.467 | 0.472 ± 0.062 |
| price | random forest | 0.472 | 0.475 | 0.391 | 0.473 | 0.471 ± 0.076 |
| price | XGBoost | 0.494 | 0.496 | 0.457 | 0.486 | 0.494 ± 0.082 |
| price+macro | logreg | 0.480 | 0.482 | 0.425 | 0.480 | 0.479 ± 0.062 |
| price+macro | random forest | 0.485 | 0.489 | 0.391 | 0.485 | 0.485 ± 0.075 |
| price+macro | XGBoost | 0.487 | 0.488 | 0.439 | 0.495 | 0.487 ± 0.078 |
| price+macro+news | logreg | 0.501 | 0.504 | 0.425 | 0.499 | 0.501 ± 0.073 |
| price+macro+news | random forest | 0.500 | 0.504 | 0.385 | 0.489 | 0.500 ± 0.079 |
| price+macro+news | XGBoost | 0.492 | 0.494 | 0.436 | 0.491 | 0.493 ± 0.086 |
| – | always up | 0.510 | 0.500 | 0.676 | – | – |
| – | previous-day direction | 0.469 | 0.468 | 0.480 | 0.468 | – |

The fold-to-fold standard deviation (6–9 points) is far larger than any gap between models.

### 4.3 What the tables say

1. **No model beats "always up" on accuracy**, and every ROC-AUC lies between 0.47 and 0.52.
2. **Macro and news make no reliable difference.** Adding news nudges test accuracy to about 51.5% and walk-forward accuracy to about 50%. Both numbers sit inside the coin-flip band, and in validation the news XGBoost model did worse (0.474).
3. **Price-only models score slightly *below* 50% in walk-forward (≈47%), and so does "previous-day direction" (46.9%).** This hints at weak one-day **mean reversion**: the opposite of yesterday's move would have been right about 53% of the time. That is about 1.8 standard errors from 50%, it was found by looking at out-of-sample data, and it does not survive fees (≈280 trades in 17 months). It is a hypothesis to test on *future* data, not a finding.
4. Feature importance (`reports/feature_importance.png`) is almost flat: the top 20 features all sit between 0.025 and 0.029. This pattern is typical of a model fitting noise.

## 5. Backtest (long-or-flat, 0.1% fee per entry/exit)

### Test period (2025-07-01 → 2026-12-07)

| Strategy | Total return | Sharpe | Max drawdown | Trades | Time in market |
|---|---:|---:|---:|---:|---:|
| **Buy & hold** | **+11.4%** | **0.41** | −36.1% | 1 | 100% |
| Previous-day direction | −8.8% | −0.25 | −29.1% | 278 | 50% |
| price · logreg | −8.5% | −0.24 | −20.5% | 121 | 53% |
| price · random forest | −8.4% | −0.25 | −23.0% | 89 | 50% |
| price · XGBoost | −18.4% | −0.73 | −28.7% | 145 | 50% |
| price+macro · logreg | −9.6% | −0.27 | −20.7% | 151 | 53% |
| price+macro · random forest | −6.6% | −0.20 | −25.9% | 95 | 48% |
| price+macro · XGBoost | −20.4% | −0.91 | −28.1% | 167 | 49% |
| price+macro+news · logreg | −0.0% | 0.08 | −20.0% | 164 | 44% |
| price+macro+news · random forest | −14.6% | −0.62 | −26.4% | 104 | 45% |
| price+macro+news · XGBoost | −14.7% | −0.63 | −33.4% | 163 | 45% |

### Walk-forward period (2024-07-01 → 2026-12-07)

| Strategy | Total return | Sharpe | Max drawdown | Trades | Time in market |
|---|---:|---:|---:|---:|---:|
| **Buy & hold** | **+61.1%** | **0.94** | −36.1% | 1 | 100% |
| best model (price+macro+news · logreg) | −3.7% | −0.05 | −17.4% | 250 | 36% |
| worst model (price+macro · random forest) | −34.5% | −1.19 | −39.7% | 239 | 34% |

The full table is in `reports/backtest_walkforward.csv`; equity curves are `reports/equity_test.png` and `reports/equity_walkforward.png`.

**No strategy beats buy-and-hold on total return or Sharpe in either period.** The models' only "advantage" is a smaller maximum drawdown, and that comes simply from being out of the market 50–65% of the time, not from timing. The walk-forward models were also flat for most of a strong gold rally (only 30–42% of days in the market), which is the main reason they fell so far behind. A likely cause is the training data itself: up-days were only 48.4% of the training period, so the models learned a mild "down" bias that the 2024–2026 rally then punished.

## 6. Leakage checks (why the low numbers can be trusted)

* `tests/test_features.py` rebuilds every feature on data **cut at the end of day t** (prices, macro and news) and requires row t to be identical to the full-history build, at four different dates.
* A second test scrambles all prices, macro and news **after** t and requires every row ≤ t to stay unchanged.
* A meta-test adds a deliberately leaky feature (`close.shift(-1)`) and checks that the truncation test **fails**. While writing it I found that the first version of the truncation test could not catch a one-day look-ahead, and fixed it.
* Separate tests confirm the one-day lag on macro and news, that the label is next-day direction, and that the time split and walk-forward folds only train on the past.
* The automatic alarm for any model above 60% accuracy never fired.

17 tests pass (`pytest`).

## 7. Limitations: what this does NOT prove

* **It does not prove gold is unpredictable.** It shows that *these* 40 daily features, with *these* three model families and about 1,700 training days, find no usable next-day signal in PAXG between 2024 and 2026.
* **The sample is small.** 525 test days cannot resolve an edge below about ±4 accuracy points. A real 51–52% edge, which would be economically interesting, could exist and be invisible here.
* **News is GDELT's tone, not FinBERT.** GDELT tone is a lexicon score over whole articles about "gold price". It is noisier and less finance-specific than FinBERT on headlines. FinBERT news remains untested at scale.
* **Macro is lagged one extra day** for safety. That may throw away a same-day signal (for example, a real-yield move during the U.S. session).
* **Only one target and horizon were tried.** The model ignores the size of the move, other horizons (weekly), and volatility prediction, which is usually far more predictable than direction.
* **PAXG is not spot gold.** PAXG trades on weekends and can drift slightly from spot gold. Results may not carry over to XAU/USD or gold futures.
* **The backtest is simplified.** It executes at the daily close with no slippage, no funding and no tax, and assumes the 0.1% fee. Better execution would not turn coin-flip signals into profit.
* **The data covers one regime**, mostly a strong gold bull market in 2024–2026, where staying out of the market is costly.

## 8. What worked / what did not

| Worked | Did not work |
|---|---|
| A reproducible one-command pipeline from public data | Any model beating the "always up" baseline |
| Leak-free features, with tests that are themselves tested | Macro or news adding a reliable gain |
| Honest evaluation: time split, validation-only tuning, walk-forward | FinBERT headline news at full history (GDELT rate limits) |
| A keyless FRED fallback | Any strategy beating buy-and-hold after fees |

## 9. Possible next steps (not done, to stay in budget)

1. Collect FinBERT headlines slowly over days (or ask GDELT for bulk access), then re-run with `--finbert-news`.
2. Test the one-day mean-reversion hypothesis **on data after 2026-12-08 only**.
3. Try a weekly horizon, or predict volatility instead of direction.

## 10. Follow-up: 15-minute signal and live dashboard

Added after the daily study, for traders who want a signal every 15 minutes. Code: `src/intraday.py` (model) and `src/live_app.py` + `app/index.html` (dashboard). Numbers come from `models/intraday_meta.json`.

**Setup.** 138k closed 15-minute PAXG/USDT bars (2023-01 → 2026-12). The 27 features are the daily strategy features (windows counted in bars), plus 1-hour and 1-day returns and volatility, taker-buy share (aggressive buyers vs sellers), share of bars with no price change, and time of day / weekend. Label: is the next bar's close above this bar's close? Bars whose next close is unchanged (17.6% of bars) are left out of training and accuracy, but stay in the backtest. Split: train 2023-01 → 2025-06 (87k bars), validation 2025-H2 (18k), test 2026-01 → 2026-12-09 (33k). Logistic regression (C=0.1) won on validation AUC (0.5255 vs XGBoost's 0.5238). Macro and news are not used: they change once a day and carry no 15-minute information.

**Signals.** BUY when P(up) is in the top 20% of the validation-period predictions (≥ 58.2%), SELL in the bottom 20% (≤ 43.5%), HOLD otherwise. The thresholds were fixed on validation, before the test set was touched.

| Test period 2026 (32,221 moving bars) | Value |
|---|---:|
| Direction accuracy | **51.1%** (coin-flip band 49.5–50.5%) |
| ROC-AUC | 0.518 |
| Walk-forward accuracy (2025-07 → 2026-12, monthly refits, 49.6k bars) | 51.4% (AUC 0.521) |
| Always up / previous-bar direction / opposite of previous bar | 49.8% / 49.4% / 50.6% |
| BUY signals right | 52.4% of 6,410 |
| SELL signals right | 52.3% of 4,582 |
| Average next-bar move after a BUY | **+0.17 bp** (0.0017%) |
| Binance round-trip fee (0.1% + 0.1%) | **20 bp** |
| Median 15-minute move | 5.0 bp |

| Backtest, test period | Return | Max drawdown | Trades |
|---|---:|---:|---:|
| Buy & hold | −13.6% | −39.0% | 1 |
| Long on BUY, else cash, **no fees** | +10.0% | −12.2% | 6,866 |
| Same, **0.1% fees** | **−99.9%** | −99.9% | 6,866 |

**Reading.** Unlike the daily model, the 15-minute model is *statistically* better than a coin flip. With 32k test bars, 51.1% is outside the noise band, and the walk-forward agrees. **But the edge is about 100× smaller than the fees.** Trading it at Binance's standard fee wipes out the account. The no-fee result is also optimistic: it fills at the last traded price, so part of this tiny edge is probably bid–ask bounce (closes alternating between bid and ask), which a real trader pays away in the spread. Conclusion: **the signal is real but not tradeable** at retail costs. At most it could nudge the timing of a trade someone already plans to make.

**Live track record.** The dashboard scores every new bar with a model trained on data up to `data_until`. It logs signals to `data/live/signals.csv` and marks each as right or wrong when the next bar closes. Only bars after `data_until` count toward the live hit rate; older bars are tagged *in-sample*.
