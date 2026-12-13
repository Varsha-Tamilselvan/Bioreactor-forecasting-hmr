"""Small regression metrics and forecast-frame summaries."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    sse = float(np.sum(err ** 2))
    sst = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "n": int(y_true.size),
        "rmse": float(np.sqrt(sse / max(y_true.size, 1))),
        "mae": float(np.mean(np.abs(err))) if y_true.size else float("nan"),
        "r2": 1.0 - sse / sst if sst > 0 else float("nan"),
    }


def summarize(pred: pd.DataFrame, by: Sequence[str] = ("target", "horizon")) -> pd.DataFrame:
    """Error table from `BioreactorForecaster.predict_frame` output.

    Adds the persistence RMSE (forecast = last known value) and the skill score
        skill = 1 - rmse / persistence_rmse
    skill > 0 means the model beats "tomorrow equals today"; this is the number to
    watch, because bioreactor targets are so autoregressive that a raw R^2 looks
    great for any model.
    """
    ok = pred.dropna(subset=["y_true", "y_pred"])
    rows = []
    for key, g in ok.groupby(list(by), sort=True):
        m = regression_metrics(g["y_true"], g["y_pred"])
        m["persistence_rmse"] = float(np.sqrt(np.mean((g["y_true"] - g["y_origin"]) ** 2)))
        m["skill"] = 1.0 - m["rmse"] / m["persistence_rmse"] if m["persistence_rmse"] > 0 else float("nan")
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), **m})
    return pd.DataFrame(rows)
