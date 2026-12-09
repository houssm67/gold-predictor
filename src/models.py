"""Model training and evaluation.

Protocol
--------
1. Chronological split: train < VAL_START <= val < TEST_START <= test. Never shuffled.
2. Imputer and scaler live inside a sklearn Pipeline, so they are fit on the
   training rows only.
3. Hyperparameters are picked from a tiny grid by validation ROC-AUC. The chosen
   model is refit on train+val and scored once on test. The test set is never
   used for any choice.
4. Walk-forward: expanding window, refit every ``step`` days with fixed default
   hyperparameters, scored on the next ``step`` days (val + test period).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import product
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from . import config

log = logging.getLogger(__name__)
LEAK_THRESHOLD = 0.60


# --------------------------------------------------------------------------- split
@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def time_split(df: pd.DataFrame, val_start: str = config.VAL_START,
               test_start: str = config.TEST_START) -> Split:
    """Split rows by date. Asserts the three blocks do not overlap."""
    tr = df[df.index < val_start]
    va = df[(df.index >= val_start) & (df.index < test_start)]
    te = df[df.index >= test_start]
    assert tr.index.max() < va.index.min() and va.index.max() < te.index.min()
    return Split(tr, va, te)


def drop_warmup(df: pd.DataFrame, price_cols: list[str]) -> pd.DataFrame:
    """Drop the first rows where long rolling windows are not yet defined."""
    return df[df[price_cols].notna().all(axis=1)]


# --------------------------------------------------------------------------- models
def _pipe(est) -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("model", est)])


MODEL_GRIDS: dict[str, tuple[Callable[..., object], dict[str, list]]] = {
    "logreg": (lambda **p: LogisticRegression(max_iter=2000, **p), {"C": [0.01, 0.1, 1.0]}),
    "random_forest": (
        lambda **p: RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1,
                                           random_state=config.RANDOM_STATE, **p),
        {"max_depth": [3, 6]},
    ),
    "xgboost": (
        lambda **p: XGBClassifier(n_estimators=200, learning_rate=0.03, subsample=0.8,
                                  colsample_bytree=0.8, min_child_weight=10, eval_metric="logloss",
                                  random_state=config.RANDOM_STATE, n_jobs=4, **p),
        {"max_depth": [2, 3]},
    ),
}
DEFAULT_PARAMS = {"logreg": {"C": 0.1}, "random_forest": {"max_depth": 3}, "xgboost": {"max_depth": 2}}


def make_model(name: str, params: dict) -> Pipeline:
    """Build a preprocessing + estimator pipeline."""
    return _pipe(MODEL_GRIDS[name][0](**params))


# --------------------------------------------------------------------------- metrics
def metrics(y: np.ndarray, pred: np.ndarray, proba: np.ndarray | None) -> dict[str, float]:
    """Accuracy, balanced accuracy, F1, ROC-AUC and confusion counts."""
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    auc = roc_auc_score(y, proba) if proba is not None and len(np.unique(y)) == 2 else np.nan
    return {"accuracy": accuracy_score(y, pred), "balanced_acc": balanced_accuracy_score(y, pred),
            "f1": f1_score(y, pred, zero_division=0), "roc_auc": auc,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "n": int(len(y))}


def baselines(df: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """Always-up and previous-day-direction predictions (no fitting needed)."""
    up = np.ones(len(df), dtype=int)
    prev = (df["ret_1"] > 0).astype(int).to_numpy()
    return {"always_up": (up, None), "prev_day_direction": (prev, prev.astype(float))}


# --------------------------------------------------------------------------- holdout
def tune_and_test(split: Split, cols: list[str], name: str) -> tuple[dict, dict, dict, pd.Series]:
    """Pick hyperparameters on val, refit on train+val, score on test.

    Returns (best_params, val_metrics, test_metrics, test probabilities).
    """
    ctor, grid = MODEL_GRIDS[name]
    best, best_auc, best_val = None, -np.inf, None
    keys = list(grid)
    for combo in product(*grid.values()):
        params = dict(zip(keys, combo))
        m = make_model(name, params).fit(split.train[cols], split.train["target"])
        p = m.predict_proba(split.val[cols])[:, 1]
        auc = roc_auc_score(split.val["target"], p)
        if auc > best_auc:
            best, best_auc = params, auc
            best_val = metrics(split.val["target"].to_numpy(), (p > 0.5).astype(int), p)
    trval = pd.concat([split.train, split.val])
    m = make_model(name, best).fit(trval[cols], trval["target"])
    p = m.predict_proba(split.test[cols])[:, 1]
    test_m = metrics(split.test["target"].to_numpy(), (p > 0.5).astype(int), p)
    return best, best_val, test_m, pd.Series(p, index=split.test.index)


def feature_importance(split: Split, cols: list[str], name: str, params: dict) -> pd.Series:
    """Importance from a model refit on train+val (coefficients |w| for logreg)."""
    trval = pd.concat([split.train, split.val])
    m = make_model(name, params).fit(trval[cols], trval["target"])
    est = m.named_steps["model"]
    imp = np.abs(est.coef_[0]) if hasattr(est, "coef_") else est.feature_importances_
    return pd.Series(imp, index=cols).sort_values(ascending=False)


# --------------------------------------------------------------------------- walk-forward
def walk_forward(df: pd.DataFrame, cols: list[str], name: str, start: str = config.VAL_START,
                 step: int = 60) -> pd.DataFrame:
    """Expanding-window walk-forward with fixed default hyperparameters.

    For each fold: fit on all rows before the fold start, predict the next
    ``step`` days. Returns one row per out-of-sample day with probability and fold id.
    """
    dates = df.index[df.index >= start]
    out = []
    for k, i in enumerate(range(0, len(dates), step)):
        fold = dates[i:i + step]
        train = df[df.index < fold[0]]
        test = df.loc[fold]
        m = make_model(name, DEFAULT_PARAMS[name]).fit(train[cols], train["target"])
        out.append(pd.DataFrame({"proba": m.predict_proba(test[cols])[:, 1],
                                 "target": test["target"], "fold": k}, index=fold))
    return pd.concat(out)


def summarize_walk_forward(wf: pd.DataFrame) -> dict[str, float]:
    """Pooled metrics over all walk-forward days plus mean/std of per-fold accuracy."""
    pooled = metrics(wf["target"].astype(int).to_numpy(), (wf["proba"] > 0.5).astype(int).to_numpy(),
                     wf["proba"].to_numpy())
    accs = wf.groupby("fold").apply(lambda g: accuracy_score(g["target"], g["proba"] > 0.5))
    pooled.update({"fold_acc_mean": accs.mean(), "fold_acc_std": accs.std(), "n_folds": len(accs)})
    return pooled


def flag_leakage(results: pd.DataFrame) -> pd.DataFrame:
    """Rows whose accuracy exceeds LEAK_THRESHOLD: treated as suspected leakage."""
    return results[results["accuracy"] > LEAK_THRESHOLD]
