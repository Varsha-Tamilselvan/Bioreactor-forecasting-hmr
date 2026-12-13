"""Leakage-safe evaluation: batch-grouped CV, hyper-parameter search and nested CV.

All splitting is by whole batches. Every fold fits its own preprocessing
(medians) and model on training batches only.
"""
from __future__ import annotations

import itertools
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .data import kfold_batches
from .forecaster import BioreactorForecaster

Builder = Callable[[], BioreactorForecaster]
Factory = Callable[..., BioreactorForecaster]


def cross_validate(df: pd.DataFrame, batch_col: str, build: Builder, n_splits: int = 5, seed: int = 0,
                   max_horizon: Optional[int] = None) -> pd.DataFrame:
    """Out-of-fold forecasts for every batch (pooled `predict_frame` output + `fold`)."""
    out = []
    for k, (tr, te) in enumerate(kfold_batches(df[batch_col].unique(), n_splits, seed)):
        fc = build().fit(df[df[batch_col].isin(tr)])
        p = fc.predict_frame(df[df[batch_col].isin(te)], max_horizon=max_horizon)
        p["fold"] = k
        out.append(p)
    return pd.concat(out, ignore_index=True)


def normalized_error(pred: pd.DataFrame) -> float:
    """Mean over (target, horizon) of RMSE / std(y_true): scale-free, comparable across targets."""
    ok = pred.dropna(subset=["y_true", "y_pred"])
    sd = ok.groupby("target")["y_true"].std(ddof=0).replace(0, np.nan)
    se = ok.assign(se=(ok["y_pred"] - ok["y_true"]) ** 2).groupby(["target", "horizon"])["se"].mean()
    return float(np.nanmean([np.sqrt(v) / sd[t] for (t, _), v in se.items()]))


def grid_search(df: pd.DataFrame, batch_col: str, factory: Factory, param_grid: Dict[str, Sequence],
                n_splits: int = 3, seed: int = 0, max_horizon: Optional[int] = None,
                n_jobs: int = 1) -> Tuple[dict, pd.DataFrame]:
    """Exhaustive search of `param_grid` (kwargs of `factory`) by grouped CV.

    `factory(**params)` must return an unfitted BioreactorForecaster. The objective
    is `normalized_error` (lower is better). Returns (best_params, results table).
    """
    keys = list(param_grid)
    combos = [dict(zip(keys, v)) for v in itertools.product(*(param_grid[k] for k in keys))]

    def score(params):
        pred = cross_validate(df, batch_col, lambda: factory(**params), n_splits, seed, max_horizon)
        return normalized_error(pred)

    scores = Parallel(n_jobs=n_jobs)(delayed(score)(p) for p in combos)
    res = pd.DataFrame(combos).assign(score=scores).sort_values("score").reset_index(drop=True)
    return {k: _py(res.loc[0, k]) for k in keys}, res


def nested_cross_validate(df: pd.DataFrame, batch_col: str, factory: Factory, param_grid: Dict[str, Sequence],
                          outer_splits: int = 5, inner_splits: int = 3, seed: int = 0,
                          max_horizon: Optional[int] = None, n_jobs: int = 1) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Honest performance estimate when hyper-parameters are tuned.

    For every outer fold the grid search runs only on that fold's training batches.
    Returns (pooled out-of-fold forecasts, chosen params per outer fold).
    """
    preds, chosen = [], []
    for k, (tr, te) in enumerate(kfold_batches(df[batch_col].unique(), outer_splits, seed)):
        train = df[df[batch_col].isin(tr)]
        best, _ = grid_search(train, batch_col, factory, param_grid, inner_splits, seed + 1 + k,
                              max_horizon, n_jobs)
        fc = factory(**best).fit(train)
        p = fc.predict_frame(df[df[batch_col].isin(te)], max_horizon=max_horizon)
        p["fold"] = k
        preds.append(p)
        chosen.append({"fold": k, **best})
    return pd.concat(preds, ignore_index=True), pd.DataFrame(chosen)


def holdout_split(df: pd.DataFrame, batch_col: str, test_fraction: float = 0.2, seed: int = 0
                  ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split whole batches into (train, test)."""
    ids = np.array(df[batch_col].unique(), dtype=object)
    np.random.default_rng(seed).shuffle(ids)
    n_test = max(1, int(round(len(ids) * test_fraction)))
    test_ids = ids[:n_test]
    mask = df[batch_col].isin(test_ids)
    return df[~mask], df[mask]


def _py(v):
    return v.item() if hasattr(v, "item") else v
