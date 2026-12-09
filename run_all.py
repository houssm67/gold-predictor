"""Run the whole pipeline: collect -> features -> models -> walk-forward -> backtest -> plots.

Usage:
    python run_all.py            # use data already in data/raw (or data/sample)
    python run_all.py --collect  # download fresh data first (Binance, FRED, GDELT+FinBERT)
    python run_all.py --collect --no-news   # skip news
    python run_all.py --collect --finbert-news  # also crawl GDELT headlines + FinBERT (very slow)
"""
from __future__ import annotations

import argparse
import json
import logging
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src import backtest as B  # noqa: E402
from src import collect, config  # noqa: E402
from src import features as F  # noqa: E402
from src import models as M  # noqa: E402

log = logging.getLogger("run_all")
R = config.REPORTS


def plot_price(px: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(px.index, px["close"], lw=1)
    for d, lab in ((config.VAL_START, "val"), (config.TEST_START, "test")):
        ax.axvline(pd.Timestamp(d), color="grey", ls="--", lw=1)
        ax.text(pd.Timestamp(d), ax.get_ylim()[1] * 0.98, f" {lab}", va="top")
    ax.set(title="PAXG/USDT daily close", ylabel="USDT")
    fig.tight_layout()
    fig.savefig(R / "price.png", dpi=120)
    plt.close(fig)


def plot_confusions(rows: list[dict], fname: str) -> None:
    sets = list(dict.fromkeys(r["feature_set"] for r in rows))
    mods = list(dict.fromkeys(r["model"] for r in rows))
    fig, axes = plt.subplots(len(sets), len(mods), figsize=(3.2 * len(mods), 3.0 * len(sets)), squeeze=False)
    vmax = max(max(r["tn"], r["fp"], r["fn"], r["tp"]) for r in rows)
    for r in rows:
        ax = axes[sets.index(r["feature_set"])][mods.index(r["model"])]
        cm = [[r["tn"], r["fp"]], [r["fn"], r["tp"]]]
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i][j], ha="center", va="center")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["down", "up"], yticklabels=["down", "up"],
               xlabel="predicted", ylabel="actual", title=f"{r['feature_set']}\n{r['model']}")
        ax.title.set_fontsize(9)
    fig.tight_layout()
    fig.savefig(R / fname, dpi=120)
    plt.close(fig)


def plot_importance(imp: pd.Series, title: str) -> None:
    top = imp.head(20)[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top.index, top.values)
    ax.set(title=title, xlabel="importance")
    fig.tight_layout()
    fig.savefig(R / "feature_importance.png", dpi=120)
    plt.close(fig)


def plot_equity(curves: dict[str, pd.Series], fname: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for name, eq in curves.items():
        ax.plot(eq.index, eq.values, lw=2 if name == "buy_and_hold" else 1, label=name,
                color="black" if name == "buy_and_hold" else None)
    ax.set(title=title, ylabel="equity (start = 1)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(R / fname, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true", help="download data before modelling")
    ap.add_argument("--no-news", action="store_true", help="skip news collection")
    ap.add_argument("--finbert-news", action="store_true",
                    help="crawl GDELT headlines and score them with FinBERT (slow, rate-limited)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    warnings.filterwarnings("ignore", category=UserWarning)
    R.mkdir(exist_ok=True)
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    # 1. Data -----------------------------------------------------------------
    if args.collect:
        px = collect.collect_prices()
        collect.collect_macro()
        if not args.no_news:
            start = str(px.index.min().date())
            collect.collect_news_timeline(start)
            if args.finbert_news:
                collect.collect_news(start)
    px, macro, news = F.load_raw()
    news_info = "none"
    if news is not None:
        # Only use news if it covers most of the history; otherwise the feature is mostly zeros.
        days = int(((news["count"] > 0) & news.index.isin(px.index)).sum())
        coverage = days / len(px)
        news_info = (f"{news.attrs.get('source', '?')}: {int(news['count'].sum())} articles on "
                     f"{days} days ({coverage:.0%} of price days)")
        if coverage < 0.5:
            log.warning("News covers only %.0f%% of days: dropping news features.", coverage * 100)
            news = None
    log.info("news: %s", news_info)
    plot_price(px)

    # 2. Features ---------------------------------------------------------------
    df, sets = F.build_dataset(px, macro, news)
    df = M.drop_warmup(df, sets["price"])
    df.to_csv(config.DATA_PROCESSED / "dataset.csv")
    split = M.time_split(df)
    log.info("rows train/val/test = %d/%d/%d; feature sets: %s", len(split.train), len(split.val),
             len(split.test), {k: len(v) for k, v in sets.items()})

    # 3. Baselines + models (holdout) ---------------------------------------------
    rows, test_probas = [], {}
    for part in ("val", "test"):
        d = getattr(split, part)
        for name, (pred, proba) in M.baselines(d).items():
            rows.append({"split": part, "feature_set": "-", "model": name, "params": "-",
                         **M.metrics(d["target"].astype(int).to_numpy(), pred, proba)})
    best_params: dict[tuple[str, str], dict] = {}
    for fs, cols in sets.items():
        for name in M.MODEL_GRIDS:
            params, val_m, test_m, p = M.tune_and_test(split, cols, name)
            best_params[(fs, name)] = params
            test_probas[f"{fs}|{name}"] = p
            rows.append({"split": "val", "feature_set": fs, "model": name, "params": json.dumps(params), **val_m})
            rows.append({"split": "test", "feature_set": fs, "model": name, "params": json.dumps(params), **test_m})
            log.info("%-18s %-14s val AUC %.3f | test acc %.3f AUC %.3f", fs, name, val_m["roc_auc"],
                     test_m["accuracy"], test_m["roc_auc"])
    res = pd.DataFrame(rows)
    res.to_csv(R / "results_holdout.csv", index=False)

    suspicious = M.flag_leakage(res[res["model"] != "always_up"])
    if not suspicious.empty:
        log.error("Accuracy above %.0f%% - suspected leakage, investigate before trusting results:\n%s",
                  M.LEAK_THRESHOLD * 100, suspicious[["split", "feature_set", "model", "accuracy"]])

    # 4. Walk-forward -------------------------------------------------------------
    wf_rows, wf_preds = [], {}
    for fs, cols in sets.items():
        for name in M.MODEL_GRIDS:
            wf = M.walk_forward(df, cols, name)
            wf_preds[f"{fs}|{name}"] = wf["proba"]
            wf_rows.append({"feature_set": fs, "model": name, **M.summarize_walk_forward(wf)})
    wf_index = wf.index
    wd = df.loc[wf_index]
    for name, (pred, proba) in M.baselines(wd).items():
        wf_rows.append({"feature_set": "-", "model": name,
                        **M.metrics(wd["target"].astype(int).to_numpy(), pred, proba)})
    wfr = pd.DataFrame(wf_rows)
    wfr.to_csv(R / "results_walkforward.csv", index=False)

    # 5. Plots: confusion matrices, importance --------------------------------------
    test_res = res[(res["split"] == "test") & (res["feature_set"] != "-")]
    plot_confusions(test_res.to_dict("records"), "confusion_matrices_test.png")
    big = list(sets)[-1]
    imp = M.feature_importance(split, sets[big], "xgboost", best_params[(big, "xgboost")])
    imp.to_csv(R / "feature_importance.csv")
    plot_importance(imp, f"XGBoost feature importance ({big})")

    # 6. Backtest ----------------------------------------------------------------
    bt_rows, curves = [], {}
    nr = split.test["next_ret"]
    bh = B.buy_and_hold(nr)
    bt_rows.append({"strategy": "buy_and_hold", **B.stats(bh)})
    curves["buy_and_hold"] = bh["equity"]
    prev = (split.test["ret_1"] > 0).astype(float)
    b = B.run_backtest(prev, nr)
    bt_rows.append({"strategy": "prev_day_direction", **B.stats(b)})
    curves["prev_day_direction"] = b["equity"]
    for key, p in test_probas.items():
        b = B.run_backtest((p > 0.5).astype(float), nr)
        bt_rows.append({"strategy": key, **B.stats(b)})
        if key.endswith("xgboost") or key.endswith("logreg"):
            curves[key] = b["equity"]
    btr = pd.DataFrame(bt_rows)
    btr.to_csv(R / "backtest_test.csv", index=False)
    plot_equity(curves, "equity_test.png", f"Test period {config.TEST_START} onward: long-or-flat, 0.1% fee")

    # Walk-forward backtest (longer out-of-sample span: val + test)
    wnr = df.loc[wf_index, "next_ret"]
    wbt_rows, wcurves = [], {}
    bh = B.buy_and_hold(wnr)
    wbt_rows.append({"strategy": "buy_and_hold", **B.stats(bh)})
    wcurves["buy_and_hold"] = bh["equity"]
    for key, p in wf_preds.items():
        b = B.run_backtest((p > 0.5).astype(float), wnr)
        wbt_rows.append({"strategy": key, **B.stats(b)})
        if key.endswith("xgboost") or key.endswith("logreg"):
            wcurves[key] = b["equity"]
    pd.DataFrame(wbt_rows).to_csv(R / "backtest_walkforward.csv", index=False)
    plot_equity(wcurves, "equity_walkforward.png",
                f"Walk-forward out-of-sample {config.VAL_START} onward: long-or-flat, 0.1% fee")

    summary = {
        "price_range": [str(px.index.min().date()), str(px.index.max().date())],
        "rows": {"train": len(split.train), "val": len(split.val), "test": len(split.test)},
        "feature_sets": {k: len(v) for k, v in sets.items()},
        "macro": macro is not None, "news": news_info, "news_used": "price_macro_news" in sets,
        "test_up_rate": float(split.test["target"].mean()),
        "leakage_flags": len(suspicious),
    }
    (R / "summary.json").write_text(json.dumps(summary, indent=2))
    pd.set_option("display.width", 200)
    print("\n=== Holdout test ===")
    print(res[res["split"] == "test"][["feature_set", "model", "params", "accuracy", "balanced_acc",
                                        "f1", "roc_auc"]].round(3).to_string(index=False))
    print("\n=== Walk-forward (pooled) ===")
    print(wfr[["feature_set", "model", "accuracy", "balanced_acc", "f1", "roc_auc",
               "fold_acc_mean", "fold_acc_std"]].round(3).to_string(index=False))
    print("\n=== Backtest (test) ===")
    print(btr.round(3).to_string(index=False))
    print("\n", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
