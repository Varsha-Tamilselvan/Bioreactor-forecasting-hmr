"""Model factory: HMR plus the baselines it must beat."""
from __future__ import annotations

from typing import Any, Dict, Optional, Union

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .hyperbox import HMREnsemble, HyperboxMixtureRegressor

MODEL_NAMES = ("hmr", "hmr_ensemble", "ridge", "extra_trees", "persistence")


class ZeroRegressor(RegressorMixin, BaseEstimator):
    """Always predicts 0. With delta targets this is the persistence baseline
    ("tomorrow equals today")."""

    def fit(self, X, y):
        y = np.asarray(y)
        self.n_outputs_ = 1 if y.ndim == 1 else y.shape[1]
        return self

    def predict(self, X):
        return np.zeros((len(X), self.n_outputs_))


def make_model(model: Union[str, BaseEstimator], params: Optional[Dict[str, Any]] = None,
               random_state: int = 0) -> BaseEstimator:
    params = dict(params or {})
    if isinstance(model, BaseEstimator):
        est = clone(model)
        if params:
            est.set_params(**params)
        return est
    name = str(model).lower()
    if name == "hmr":
        params.setdefault("random_state", random_state)
        return HyperboxMixtureRegressor(**params)
    if name == "hmr_ensemble":
        params.setdefault("random_state", random_state)
        return HMREnsemble(**params)
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=params.pop("alpha", 1.0), **params))
    if name == "extra_trees":
        params.setdefault("n_estimators", 200)
        params.setdefault("min_samples_leaf", 2)
        params.setdefault("random_state", random_state)
        return ExtraTreesRegressor(**params)
    if name == "persistence":
        return ZeroRegressor()
    raise ValueError(f"Unknown model '{model}'. Use one of {MODEL_NAMES} or a scikit-learn estimator.")
