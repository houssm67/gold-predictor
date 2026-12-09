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
