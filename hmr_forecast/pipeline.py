"""The full recipe in the right order:

    1. feature selection per target   (paper Sec. 3.2, nested CV, theta re-tuned per feature-set size)
    2. hyper-parameter grid search    (paper Sec. 3.3) with the selected features
    3. final ensemble fit on all training batches

`pipeline_cross_validate` wraps ALL three steps inside every outer fold, so the reported error
is not biased by selecting features or tuning on the batches being scored.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from .data import Schema, kfold_batches
from .evaluation import grid_search
from .forecaster import BioreactorForecaster
from .selection import PaperSelection, select_features_paper

DEFAULT_THETA = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)           # range used in the paper


def fit_pipeline(train: pd.DataFrame, schema: Schema, *, strategy: str = "direct", max_horizon: int = 3,
                 select_features: bool = True, base_params: Optional[dict] = None,
                 theta_grid: Sequence[float] = DEFAULT_THETA, grid: Optional[Dict[str, Sequence]] = None,
                 outer_splits: int = 5, inner_splits: int = 5, min_folds: Optional[int] = None,
                 tune_splits: int = 3, n_members: int = 10, known_cols: Sequence[str] = (),
                 bounds: Optional[dict] = None, predict_delta: bool = True, add_diff: bool = True,
                 random_state: int = 0, n_jobs: int = 1) -> Tuple[BioreactorForecaster, dict]:
    """Select features -> tune -> fit an HMR ensemble. Returns (forecaster, report)."""
    base = {"lam": 2.0, "ridge": 0.1, **(base_params or {})}
    subsets: Dict[str, List[str]] = {}
    selections: Dict[str, PaperSelection] = {}
    if select_features:
        for t in schema.target_cols:
            sel = select_features_paper(train, schema, t, horizon=1, predict_delta=predict_delta,
                                        add_diff=add_diff, base_params=base, theta_grid=theta_grid,
                                        outer_splits=outer_splits, inner_splits=inner_splits,
                                        min_folds=min_folds, seed=random_state, n_jobs=n_jobs)
            selections[t], subsets[t] = sel, sel.selected

    def make(model="hmr", **params):
        return BioreactorForecaster(schema, max_horizon, strategy, model=model, model_params=params,
                                    predict_delta=predict_delta, add_diff=add_diff,
                                    feature_subsets=subsets or None, known_cols=known_cols, bounds=bounds,
                                    random_state=random_state)

    grid = grid or {"theta": list(theta_grid), "lam": [1.0, 2.0, 4.0], "ridge": [0.01, 0.1, 1.0]}
    best, table = grid_search(train, schema.batch_col, make, grid, tune_splits, random_state, max_horizon, n_jobs)
    final = make("hmr_ensemble", n_members=n_members, **best).fit(train)
    return final, {"selected_features": subsets, "selections": selections, "best_params": best, "grid": table}


def pipeline_cross_validate(df: pd.DataFrame, schema: Schema, cv_folds: int = 5, seed: int = 0,
                            **kw) -> Tuple[pd.DataFrame, List[dict]]:
    """Out-of-fold forecasts where selection + tuning + fitting all happen inside each of `cv_folds` outer folds.
    Extra keyword arguments go to `fit_pipeline` (its outer_splits/inner_splits belong to feature selection)."""
    preds, reports = [], []
    h = kw.get("max_horizon", 3)
    for k, (tr, te) in enumerate(kfold_batches(df[schema.batch_col].unique(), cv_folds, seed)):
        fc, rep = fit_pipeline(df[df[schema.batch_col].isin(tr)], schema, random_state=seed + k, **kw)
        p = fc.predict_frame(df[df[schema.batch_col].isin(te)], max_horizon=h)
        p["fold"] = k
        preds.append(p)
        reports.append({"fold": k, "selected_features": rep["selected_features"], "best_params": rep["best_params"]})
    return pd.concat(preds, ignore_index=True), reports
