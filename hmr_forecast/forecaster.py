"""Timestep forecaster for batch bioreactor runs, built on Hyperbox Mixture Regression.

Two multi-step strategies are supported:

direct      one model per horizon h = 1..H, each mapping the state at time t to the
            target at t+h. No error accumulation and no future inputs needed; but
            horizon h only has (T - h) samples per batch, which hurts on short runs.
recursive   one one-step model for the *whole* dynamic state (all feature and target
            columns), rolled forward H steps. Uses every transition of a short batch
            and can consume planned future values of controlled variables
            (`known_cols`, e.g. a temperature-shift setpoint), but errors compound.

Both use delta targets by default (predict y(t+h) - y(t)), which is far better
conditioned than predicting levels when the target is strongly autoregressive
(mAb titer is ~0.97 correlated with its previous value).
"""
from __future__ import annotations

import pickle
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .data import (Batch, BatchPreprocessor, Schema, assemble_features, feature_matrix, feature_names,
                    iter_batches, make_supervised)
from .models import make_model


@dataclass
class _Fitted:
    est: object
    out_idx: np.ndarray    # positions in the output columns this estimator predicts
    feat_idx: np.ndarray   # columns of the feature matrix it consumes


class BioreactorForecaster:
    """Fit on a long-format table of batches; forecast the next steps of target columns.

    Parameters
    ----------
    schema : Schema
    max_horizon : steps ahead to forecast ("direct" trains this many models).
    strategy : "direct" | "recursive".
    model : "hmr" | "hmr_ensemble" | "ridge" | "extra_trees" | "persistence" | sklearn estimator.
    model_params : kwargs for the model, e.g. {"theta": 0.2, "ridge": 0.1}.
    predict_delta : model y(t+h) - y(t) instead of the level (recommended; required by "persistence").
    add_diff : add first differences of every dynamic column as features (trend information).
    separate_models : one model per output column (robust to sparsely measured targets
        and lets each target use its own features, as in the paper). False = one joint
        multi-output model per horizon (rows with any missing label are dropped).
    feature_subsets : {output column: [feature names]} to restrict inputs per output
        (see `hmr_forecast.selection.select_features`). Only with separate_models=True.
    known_cols : dynamic columns whose *future* values are supplied at forecast time
        (recursive strategy only), e.g. ["temperature"] for a planned temperature shift.
    bounds : {column: (lo, hi)} physical limits applied to predictions (None = open side),
        e.g. {"viability": (0, 100), "titer": (0, None)}.
    impute : "ffill" (causal, default) or "interpolate" (non-causal; offline analysis only).
    min_samples : refuse to fit a model on fewer training rows than this.
    """

    def __init__(self, schema: Schema, max_horizon: int = 3, strategy: str = "direct",
                 model="hmr", model_params: Optional[dict] = None, predict_delta: bool = True,
                 add_diff: bool = True, separate_models: bool = True,
                 feature_subsets: Optional[Dict[str, Sequence[str]]] = None,
                 known_cols: Sequence[str] = (), bounds: Optional[Dict[str, Tuple]] = None,
                 impute: str = "ffill", min_samples: int = 20, random_state: int = 0):
        if strategy not in ("direct", "recursive"):
            raise ValueError("strategy must be 'direct' or 'recursive'.")
        if max_horizon < 1:
            raise ValueError("max_horizon must be >= 1.")
        if isinstance(model, str) and model.lower() == "persistence" and not predict_delta:
            raise ValueError("The persistence baseline needs predict_delta=True.")
        bad = [c for c in known_cols if c not in schema.dynamic_cols]
        if bad:
            raise ValueError(f"known_cols must be dynamic columns of the schema: {bad}")
        if known_cols and strategy == "direct":
            warnings.warn("known_cols are only used by the 'recursive' strategy; ignored for 'direct'.")
        fn = feature_names(schema, add_diff)
        if feature_subsets:
            if not separate_models:
                raise ValueError("feature_subsets requires separate_models=True.")
            for out, feats in feature_subsets.items():
                miss = [f for f in feats if f not in fn]
                if miss:
                    raise ValueError(f"Unknown features for '{out}': {miss}. Available: {fn}")
        self.schema, self.max_horizon, self.strategy = schema, int(max_horizon), strategy
        self.model, self.model_params = model, dict(model_params or {})
        self.predict_delta, self.add_diff = predict_delta, add_diff
        self.separate_models = separate_models
        self.feature_subsets = {k: list(v) for k, v in (feature_subsets or {}).items()}
        self.known_cols, self.bounds = tuple(known_cols), dict(bounds or {})
        self.impute, self.min_samples, self.random_state = impute, int(min_samples), int(random_state)

    # ------------------------------------------------------------------ helpers
    @property
    def feature_names_(self) -> List[str]:
        return feature_names(self.schema, self.add_diff)

    def _out_cols(self) -> List[str]:
        return list(self.schema.target_cols) if self.strategy == "direct" else list(self.schema.dynamic_cols)

    def _feat_idx(self, out_col: str) -> np.ndarray:
        fn = self.feature_names_
        feats = self.feature_subsets.get(out_col)
        return np.arange(len(fn)) if feats is None else np.array([fn.index(f) for f in feats])

    @staticmethod
    def _members(est) -> list:
        return list(est.members_) if hasattr(est, "members_") else [est]

    def _clip(self, arr: np.ndarray, cols: Sequence[str]) -> np.ndarray:
        for j, c in enumerate(cols):
            lo, hi = self.bounds.get(c, (None, None))
            if lo is not None or hi is not None:
                arr[..., j] = np.clip(arr[..., j], -np.inf if lo is None else lo, np.inf if hi is None else hi)
        return arr

    # --------------------------------------------------------------------- fit
    def fit(self, df: pd.DataFrame) -> "BioreactorForecaster":
        s = self.schema
        self.pre_ = BatchPreprocessor(s, impute=self.impute).fit(df)
        d = self.pre_.transform(df)
        diffs = [np.diff(g[s.time_col].to_numpy()) for _, g in d.groupby(s.batch_col, sort=False)]
        diffs = np.concatenate([x for x in diffs if len(x)]) if diffs else np.array([])
        diffs = diffs[diffs > 0]
        self.dt_ = float(np.median(diffs)) if len(diffs) else 1.0
        if len(diffs) and diffs.max() > 1.5 * diffs.min():
            warnings.warn("Irregular sampling intervals detected; horizons are counted in rows, not time units.")
        self._tdyn = np.array(s.target_idx)

        out_cols = self._out_cols()
        groups = [[j] for j in range(len(out_cols))] if self.separate_models else [list(range(len(out_cols)))]
        horizons = range(1, self.max_horizon + 1) if self.strategy == "direct" else [1]
        self.models_: Dict[int, List[_Fitted]] = {}
        cov = []
        for h in horizons:
            try:
                S = make_supervised(d, s, horizon=h, add_diff=self.add_diff, output_cols=out_cols)
            except ValueError as e:
                raise ValueError(f"{e} Reduce max_horizon.") from e
            fitted = []
            for js in groups:
                Y = S.Y[:, js]
                ok = np.isfinite(Y).all(axis=1)
                if ok.sum() < self.min_samples:
                    names = [out_cols[j] for j in js]
                    raise ValueError(f"Only {int(ok.sum())} usable training rows for {names} at horizon {h} "
                                     f"(min_samples={self.min_samples}). Reduce max_horizon or min_samples.")
                for j in js:
                    cov += [{"target": out_cols[j], "horizon": h, "origin_idx": int(o)}
                            for o in S.origin_idx[np.isfinite(S.Y[:, j])]]
                if self.predict_delta:
                    Y = Y - S.base[:, js]
                feats = self._feat_idx(out_cols[js[0]]) if self.separate_models else np.arange(S.X.shape[1])
                est = make_model(self.model, self.model_params, self.random_state)
                y_fit = Y[ok]
                est.fit(S.X[ok][:, feats], y_fit.ravel() if y_fit.shape[1] == 1 else y_fit)
                fitted.append(_Fitted(est, np.array(js), feats))
            self.models_[h] = fitted
        self._coverage = pd.DataFrame(cov)
        return self

    def training_coverage(self) -> pd.DataFrame:
        """How many training rows each model really uses, by position of the origin in the batch.

        Rows = (target, horizon) ; columns = origin row index (0 = first observation/day).
        A sparse target such as mAb titer shows zeros for the early origins at short horizons:
        those rows have no label and cannot supervise that model (they are NOT dropped as
        inputs for other targets, and longer horizons can still use them).
        """
        self._check_fitted()
        c = self._coverage
        if c.empty:
            return pd.DataFrame()
        return (c.groupby(["target", "horizon", "origin_idx"]).size().unstack("origin_idx", fill_value=0)
                .sort_index())

    # ----------------------------------------------------------- batch forecasts
    def _predict_direct(self, b: Batch, H):
        dyn = b.dyn
        T, nt = len(dyn), len(self.schema.target_cols)
        mean = np.full((H, T, nt), np.nan)
        std = np.full((H, T, nt), np.nan)
        F = feature_matrix(b, self.schema, self.add_diff)
        for h in range(1, H + 1):
            for f in self.models_[h]:
                X = F[:, f.feat_idx]
                p = np.asarray(f.est.predict(X), dtype=float).reshape(T, -1)
                if self.predict_delta:
                    p = p + dyn[:, self._tdyn[f.out_idx]]
                mean[h - 1][:, f.out_idx] = p
                if hasattr(f.est, "predict_std"):
                    std[h - 1][:, f.out_idx] = np.asarray(f.est.predict_std(X), dtype=float).reshape(T, -1)
        return self._clip(mean, self.schema.target_cols), std

    def _rollout(self, b: Batch, H, kfut, member):
        sch = self.schema
        dyn = b.dyn
        T, D = dyn.shape
        dyn_cols = list(sch.dynamic_cols)
        kidx = [dyn_cols.index(c) for c in self.known_cols]
        cur, prev = dyn.copy(), np.vstack([dyn[:1], dyn[:-1]])
        t_cur = b.times.astype(float).copy()
        srows = np.repeat(b.static[None, :], T, axis=0) if b.static.size else None
        fresh = np.tile([1.0, 0.0], (T, len(sch.indicator_cols)))     # predicted values count as fresh readings
        out = np.empty((H, T, D))
        origins = np.arange(T)
        for k in range(H):
            if k == 0:
                extra = b.extra
            else:
                parts = ([((t_cur - b.t0) / b.total)[:, None]] if sch.phase_on else []) + [fresh]
                extra = np.hstack(parts)
            F = assemble_features(cur, prev, t_cur, srows, self.add_diff, extra, sch.include_time)
            nxt = np.empty_like(cur)
            for f in self.models_[1]:
                est = self._members(f.est)[member]
                p = np.asarray(est.predict(F[:, f.feat_idx]), dtype=float).reshape(T, -1)
                nxt[:, f.out_idx] = p + cur[:, f.out_idx] if self.predict_delta else p
            if kidx and kfut is not None:                      # planned future setpoints override the model
                nxt[:, kidx] = kfut[np.minimum(origins + k + 1, len(kfut) - 1)]
            nxt = self._clip(nxt, dyn_cols)
            out[k] = nxt
            prev, cur, t_cur = cur, nxt, t_cur + self.dt_
        return out

    def _predict_recursive(self, b: Batch, H, kfut):
        n_members = min(len(self._members(f.est)) for f in self.models_[1])
        traj = np.stack([self._rollout(b, H, kfut, m) for m in range(n_members)])
        mean = traj.mean(axis=0)[..., self._tdyn]
        std = traj.std(axis=0)[..., self._tdyn] if n_members > 1 else np.full_like(mean, np.nan)
        return mean, std

    def _predict_batch(self, b: Batch, H, kfut):
        if self.strategy == "direct":
            if H > self.max_horizon:
                raise ValueError(f"Direct strategy was trained for max_horizon={self.max_horizon}; got {H}.")
            return self._predict_direct(b, H)
        return self._predict_recursive(b, H, kfut)

    def _known_future(self, dyn: np.ndarray, extra: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        if not self.known_cols or self.strategy != "recursive":
            return None
        kidx = [list(self.schema.dynamic_cols).index(c) for c in self.known_cols]
        k = dyn[:, kidx]
        return k if extra is None else np.vstack([k, extra])

    # ----------------------------------------------------------------- public API
    def predict_frame(self, df: pd.DataFrame, max_horizon: Optional[int] = None,
                      use_known_future: bool = True) -> pd.DataFrame:
        """Forecast h = 1..H steps ahead from *every* row of every batch in `df`.

        Long format, one row per (batch, target, horizon, origin):
            y_pred    forecast; y_std ensemble spread (NaN for non-ensemble models);
            y_true    measured value at origin + h (NaN if not measured / beyond the batch);
            y_origin  last known value at the origin (the persistence forecast).
        With `known_cols`, the true future values of those columns taken from `df`
        are used in the roll-out (legitimate for planned setpoints; disable with
        use_known_future=False).
        """
        self._check_fitted()
        s, H = self.schema, int(max_horizon or self.max_horizon)
        d = self.pre_.transform(df)
        tc = list(s.target_cols)
        frames = []
        if s.phase_mode == "observed_max":
            warnings.warn("phase_mode='observed_max' uses each batch's final time, i.e. information from the "
                          "future of every forecast origin: these evaluation numbers are optimistic.")
        for b in iter_batches(d, s):
            bid, dyn, times, obs = b.bid, b.dyn, b.times, b.obs
            T = len(dyn)
            kfut = self._known_future(dyn) if use_known_future else None
            mean, std = self._predict_batch(b, H, kfut)
            raw = np.where(obs[:, self._tdyn], dyn[:, self._tdyn], np.nan)
            seen = np.maximum.accumulate(obs[:, self._tdyn], axis=0)       # target measured at least once so far
            phase = b.extra[:, 0] if s.phase_on else np.full(T, np.nan)
            hh, oo, jj = np.meshgrid(np.arange(1, H + 1), np.arange(T), np.arange(len(tc)), indexing="ij")
            idx = oo + hh
            valid = idx < T
            tgt_time = np.where(valid, times[np.minimum(idx, T - 1)], times[oo] + hh * self.dt_)
            frames.append(pd.DataFrame({
                self.schema.batch_col: bid,
                "target": np.array(tc, dtype=object)[jj.ravel()],
                "horizon": hh.ravel(), "origin_idx": oo.ravel(),
                "origin_time": times[oo.ravel()], "target_time": tgt_time.ravel(),
                "origin_phase": phase[oo.ravel()], "target_seen": seen[oo.ravel(), jj.ravel()],
                "y_pred": mean.ravel(), "y_std": std.ravel(),
                "y_true": np.where(valid, raw[np.minimum(idx, T - 1), jj], np.nan).ravel(),
                "y_origin": dyn[oo.ravel(), self._tdyn[jj.ravel()]],
            }))
        out = pd.concat(frames, ignore_index=True)
        return out.sort_values([s.batch_col, "target", "horizon", "origin_idx"]).reset_index(drop=True)

    def forecast(self, history: pd.DataFrame, steps: Optional[int] = None,
                 future: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Forecast the next `steps` rows of ONE running batch.

        history : rows measured so far (batch column optional, must be a single batch).
        future  : optional planned values of `known_cols` for the coming steps
                  (one row per step; missing/NaN entries hold the last value).
        Returns one row per step with the forecast time, each target and `<target>_std`.
        """
        self._check_fitted()
        s = self.schema
        steps = int(steps or self.max_horizon)
        h = history.copy()
        if s.batch_col not in h.columns:
            h[s.batch_col] = 0
        if h[s.batch_col].nunique() != 1:
            raise ValueError("`history` must contain exactly one batch.")
        if s.phase_mode == "observed_max":
            raise ValueError("phase_mode='observed_max' needs the batch's final time, which a running batch does "
                             "not have. Use phase_mode='column' with a planned run length, or phase_mode='none'.")
        d = self.pre_.transform(h)
        (b,) = list(iter_batches(d, s))
        dyn, times = b.dyn, b.times
        extra = None
        if self.known_cols and self.strategy == "recursive":
            last = dyn[-1, [list(s.dynamic_cols).index(c) for c in self.known_cols]]
            extra = np.tile(last, (steps, 1))
            if future is not None:
                fut = future[list(self.known_cols)].to_numpy(dtype=float)[:steps]
                fut = pd.DataFrame(fut).ffill().to_numpy()                  # hold last planned value
                fut = np.where(np.isnan(fut), last, fut)
                extra[: len(fut)] = fut
        kfut = self._known_future(dyn, extra)
        mean, std = self._predict_batch(b, steps, kfut)
        res = {"step": np.arange(1, steps + 1), "time": times[-1] + np.arange(1, steps + 1) * self.dt_}
        for j, c in enumerate(s.target_cols):
            res[c] = mean[:, -1, j]
            res[f"{c}_std"] = std[:, -1, j]
        return pd.DataFrame(res)

    def explain(self, history: pd.DataFrame, target: str, horizon: int = 1, top: int = 3) -> list:
        """Which hyperboxes (fuzzy if-then rules) drive the next forecast of `target`.
        Direct strategy with an HMR / HMR ensemble only."""
        self._check_fitted()
        if self.strategy != "direct":
            raise NotImplementedError("explain() is implemented for the direct strategy.")
        s = self.schema
        h = history.copy()
        if s.batch_col not in h.columns:
            h[s.batch_col] = 0
        d = self.pre_.transform(h)
        (b,) = list(iter_batches(d, s))
        F = feature_matrix(b, s, self.add_diff)
        j = list(s.target_cols).index(target)
        for f in self.models_[horizon]:
            if j in f.out_idx:
                est = self._members(f.est)[0]
                if not hasattr(est, "explain"):
                    raise NotImplementedError("explain() needs an HMR model.")
                names = [self.feature_names_[i] for i in f.feat_idx]
                return est.explain(F[-1, f.feat_idx], feature_names=names, top=top)
        raise KeyError(target)

    # ------------------------------------------------------------- persistence
    def _check_fitted(self):
        if not hasattr(self, "models_"):
            raise RuntimeError("Forecaster is not fitted.")

    def save(self, path: str) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str) -> "BioreactorForecaster":
        """Only load files you created yourself (pickle can execute code)."""
        with open(path, "rb") as fh:
            return pickle.load(fh)
