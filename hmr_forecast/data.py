"""Batch-aware data handling for variable-length bioreactor runs.

Rules every function here follows:

* a sample's past and its future target always come from the *same* batch;
* validation folds are split by whole batches (see `kfold_batches`);
* imputation is *causal* (forward fill) and labels are never imputed;
* a variable that is structurally blank early in a run (e.g. mAb titer before the
  first assay) is NOT dropped and NOT filled with a misleading median: it gets a
  chosen start value (`leading_fill`) plus "seen / age" indicator features so the
  model can tell "not measured yet" from a real reading.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

OBS_PREFIX = "__obs__"        # boolean "was this value actually measured" columns
_T0, _TOTAL = "__t0__", "__total__"
AGE_CAP = 10                  # cap for "steps since last measurement"
PHASE_MODES = ("none", "column", "observed_max")


@dataclass(frozen=True)
class Schema:
    """Column roles of a long-format bioreactor table (one row per observation).

    batch_col, time_col  batch id and numeric elapsed time (run time in days, or run hours)
    feature_cols         dynamic process variables (temperature, ph, ammonia, lactate, ...)
    target_cols          variables to forecast (mab_titer, viability); automatically also inputs
    static_cols          per-batch constants, repeated on every row

    bin_width            e.g. 1.0 when time_col is in days (24 for hours). All observations in
                         the same bin are merged (last measured value of each column) and
                         the batch is put on a regular grid (empty bins become unobserved rows).
                         Solves "two observations on one day" and gives every batch one row per day.
    phase_mode           "none" | "column" | "observed_max"  -> adds a `phase` feature in [0, ~1]:
                           column        phase = (t - t0) / value of `phase_col` (planned total run
                                         length of the batch, same unit as time_col). Safe for live use
                                         ONLY if that length is really decided in advance.
                           observed_max  phase = (t - t0) / (last time of the batch). Uses the batch's
                                         END, i.e. the future: fine for aligning/plotting finished
                                         batches, optimistic in forecast evaluation, and unavailable for
                                         a running batch.
    include_time         keep the raw elapsed time as a feature (also keep it when using phase,
                         unless you want a purely relative clock)
    leading_fill         {column: value|"median"|"min"|"zero"} used before a column's first
                         measurement in a batch. Default "median" (misleading for titer: use 0.0).
    indicator_cols       columns that get `<col>__seen` (measured at least once so far) and
                         `<col>__age` (steps since last measurement) features.
    """
    batch_col: str
    time_col: str
    feature_cols: Tuple[str, ...]
    target_cols: Tuple[str, ...]
    static_cols: Tuple[str, ...] = ()
    bin_width: Optional[float] = None
    phase_mode: str = "none"
    phase_col: Optional[str] = None
    include_time: bool = True
    leading_fill: Union[Mapping[str, object], Tuple] = ()
    indicator_cols: Tuple[str, ...] = ()

    def __post_init__(self):
        for f in ("feature_cols", "target_cols", "static_cols", "indicator_cols"):
            object.__setattr__(self, f, tuple(getattr(self, f)))
        object.__setattr__(self, "leading_fill",
                           tuple(sorted(dict(self.leading_fill).items())) if self.leading_fill else ())
        if not self.target_cols:
            raise ValueError("At least one target column is required.")
        reserved = {self.batch_col, self.time_col}
        for c in self.feature_cols + self.target_cols + self.static_cols:
            if c in reserved:
                raise ValueError(f"'{c}' is the batch/time column and cannot be a feature/target/static column.")
        if set(self.static_cols) & set(self.feature_cols + self.target_cols):
            raise ValueError("static_cols must not overlap with feature_cols/target_cols.")
        if self.bin_width is not None and not self.bin_width > 0:
            raise ValueError("bin_width must be > 0.")
        if self.phase_mode not in PHASE_MODES:
            raise ValueError(f"phase_mode must be one of {PHASE_MODES}.")
        if self.phase_mode == "column":
            if not self.phase_col:
                raise ValueError("phase_mode='column' needs phase_col (planned total run length per batch).")
            if self.phase_col in reserved | set(self.feature_cols + self.target_cols + self.static_cols):
                raise ValueError("phase_col must be a separate column.")
        dyn = set(self.dynamic_cols)
        bad = [c for c in self.indicator_cols if c not in dyn]
        if bad:
            raise ValueError(f"indicator_cols must be dynamic columns: {bad}")
        for c, v in self.leading_fill:
            if c not in dyn:
                raise ValueError(f"leading_fill column '{c}' is not a dynamic column.")
            if not (isinstance(v, (int, float)) or v in ("median", "min", "zero")):
                raise ValueError(f"leading_fill['{c}'] must be a number, 'median', 'min' or 'zero'.")
        if not self.include_time and self.phase_mode == "none":
            warnings.warn("include_time=False and phase_mode='none': the model gets no clock at all.")

    @property
    def dynamic_cols(self) -> Tuple[str, ...]:
        extra = tuple(c for c in self.target_cols if c not in self.feature_cols)
        return tuple(dict.fromkeys(self.feature_cols + extra))

    @property
    def all_cols(self) -> Tuple[str, ...]:
        cols = (self.batch_col, self.time_col) + self.dynamic_cols + self.static_cols
        return cols + ((self.phase_col,) if self.phase_mode == "column" else ())

    @property
    def target_idx(self) -> List[int]:
        dyn = self.dynamic_cols
        return [dyn.index(c) for c in self.target_cols]

    @property
    def leading_fill_map(self) -> dict:
        return dict(self.leading_fill)

    @property
    def phase_on(self) -> bool:
        return self.phase_mode != "none"


class BatchPreprocessor:
    """Bin, sort, de-duplicate and impute a long-format table.

    impute="ffill" (default, causal): within each batch a missing value is replaced by the
        last measured value. Before a column's first measurement of a batch the value is the
        column's `leading_fill` (training median unless configured). This is what is available
        in real time, so evaluation numbers are not optimistic.
    impute="interpolate" (NON-causal; offline analysis only): leaks future information.

    `transform` appends boolean `__obs__<col>` columns (was the value really measured), the
    indicator columns `<col>__seen` / `<col>__age`, and `__t0__` / `__total__` for the phase.
    """

    def __init__(self, schema: Schema, impute: str = "ffill"):
        if impute not in ("ffill", "interpolate"):
            raise ValueError("impute must be 'ffill' or 'interpolate'.")
        self.schema = schema
        self.impute = impute

    # ----------------------------------------------------------------- cleaning
    def _bin(self, d: pd.DataFrame, num_cols: List[str]) -> pd.DataFrame:
        s, bw = self.schema, float(self.schema.bin_width)
        d = d.assign(__bin=np.floor(d[s.time_col].to_numpy() / bw + 1e-9).astype(np.int64))
        g = d.groupby([s.batch_col, "__bin"], sort=True)[num_cols].last()   # last NON-null value per column
        rows = []
        for b, sub in g.groupby(level=0, sort=False):
            k = sub.index.get_level_values(1)
            rows.extend((b, i) for i in range(int(k.min()), int(k.max()) + 1))
        full = pd.MultiIndex.from_tuples(rows, names=[s.batch_col, "__bin"])
        g = g.reindex(full).reset_index()                                  # empty bins -> all-NaN rows
        g[s.time_col] = g["__bin"].to_numpy() * bw
        return g[[s.batch_col, s.time_col] + num_cols]

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        s = self.schema
        missing = [c for c in s.all_cols if c not in df.columns]
        if missing:
            raise KeyError(f"Columns missing from data: {missing}")
        d = df[list(s.all_cols)].copy()
        d = d.dropna(subset=[s.batch_col, s.time_col])
        if np.issubdtype(d[s.time_col].dtype, np.datetime64):
            t0 = d.groupby(s.batch_col)[s.time_col].transform("min")
            d[s.time_col] = (d[s.time_col] - t0).dt.total_seconds() / 3600.0   # elapsed hours
        dyn, static = list(s.dynamic_cols), list(s.static_cols)
        num_cols = dyn + static + ([s.phase_col] if s.phase_mode == "column" else [])
        for c in [s.time_col] + num_cols:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d[num_cols] = d[num_cols].replace([np.inf, -np.inf], np.nan)
        d = d.dropna(subset=[s.time_col])
        d = d.sort_values([s.batch_col, s.time_col], kind="stable")
        if s.bin_width:
            d = self._bin(d, num_cols)
        else:
            n_dup = int(d.duplicated([s.batch_col, s.time_col]).sum())
            if n_dup:
                warnings.warn(f"{n_dup} duplicate (batch, time) rows found; keeping the last of each. "
                              "Set Schema(bin_width=...) to merge several observations per day properly.")
                d = d.drop_duplicates([s.batch_col, s.time_col], keep="last")
        d = d.reset_index(drop=True)

        obs = d[dyn].notna().to_numpy()                                    # before any imputation
        grp = d.groupby(s.batch_col, sort=False)
        if self.impute == "ffill":
            d[dyn] = grp[dyn].ffill()
        else:
            d[dyn] = grp[dyn].transform(lambda col: col.interpolate(limit_direction="both"))
        const = static + ([s.phase_col] if s.phase_mode == "column" else [])
        if const:
            d[const] = grp[const].transform("first")                       # constant per batch: cannot leak
        for j, c in enumerate(dyn):
            d[OBS_PREFIX + c] = obs[:, j]

        if s.phase_on:
            t0 = grp[s.time_col].transform("min")
            total = (grp[s.phase_col].transform("first") if s.phase_mode == "column"
                     else grp[s.time_col].transform("max") - t0)
            total = total.where(total > 0, np.nan)
            if s.phase_mode == "column" and total.isna().any():
                raise ValueError(f"phase_col '{s.phase_col}' must be a positive value for every batch.")
            d[_T0], d[_TOTAL] = t0, total.fillna(1.0)

        positions = grp.indices
        for c in s.indicator_cols:
            j = dyn.index(c)
            seen = np.zeros(len(d))
            age = np.zeros(len(d))
            for pos in positions.values():
                idx = np.arange(len(pos))
                last = np.maximum.accumulate(np.where(obs[pos, j], idx, -1))
                seen[pos] = last >= 0
                age[pos] = np.where(last >= 0, np.minimum(idx - last, AGE_CAP), 0)
            d[f"{c}__seen"], d[f"{c}__age"] = seen, age
        return d

    # ---------------------------------------------------------------- fit/transform
    def fit(self, df: pd.DataFrame) -> "BatchPreprocessor":
        d = self._clean(df)
        s = self.schema
        lf = s.leading_fill_map
        fill, med = {}, {}
        for c in s.dynamic_cols:
            seen = d.loc[d[OBS_PREFIX + c], c]
            if seen.empty:
                raise ValueError(f"Columns with no usable values in the training data: ['{c}']")
            rule = lf.get(c, "median")
            fill[c] = (float(seen.median()) if rule == "median" else float(seen.min()) if rule == "min"
                       else 0.0 if rule == "zero" else float(rule))
            med[c] = float(seen.median())
        for c in s.static_cols:
            med[c] = float(d[c].median())
            if not np.isfinite(med[c]):
                raise ValueError(f"Columns with no usable values in the training data: ['{c}']")
        self.medians_, self.fill_values_ = pd.Series(med), pd.Series(fill)
        self._diagnose_fit(d)
        return self

    def _diagnose_fit(self, d: pd.DataFrame) -> None:
        s = self.schema
        grp = d.groupby(s.batch_col, sort=False)
        for c in s.dynamic_cols:
            first_blank = grp[OBS_PREFIX + c].apply(lambda x: not bool(x.iloc[0])).mean()
            if first_blank > 0.2 and c not in s.leading_fill_map and c not in s.indicator_cols:
                warnings.warn(
                    f"'{c}' is blank at the start of {first_blank:.0%} of batches; it will be filled with the "
                    f"training median, which looks like a real mid-run value. Consider "
                    f"Schema(leading_fill={{'{c}': 0.0}}, indicator_cols=('{c}',)).")
        if s.phase_on:
            last = d.groupby(s.batch_col, sort=False).agg(t=(s.time_col, "max"), t0=(_T0, "first"),
                                                          tot=(_TOTAL, "first"))
            final_phase = float(((last["t"] - last["t0"]) / last["tot"]).median())
            if not 0.25 <= final_phase <= 4.0:
                warnings.warn(f"Median final phase is {final_phase:.3g} (expected about 1). Is '{s.phase_col or 'the total'}' "
                              f"in the same unit as time column '{s.time_col}' (hours vs days)?")
        cols = [s.time_col] + list(s.dynamic_cols)
        if len(d) > 10:
            cm = d[cols].corr().abs().to_numpy()
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    if cm[i, j] > 0.995:
                        warnings.warn(f"'{cols[i]}' and '{cols[j]}' are almost perfectly correlated "
                                      f"(|r|={cm[i, j]:.4f}); keep only one (e.g. run time OR run hours).")

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "medians_"):
            raise RuntimeError("BatchPreprocessor is not fitted.")
        d = self._clean(df)
        dyn, static = list(self.schema.dynamic_cols), list(self.schema.static_cols)
        d[dyn] = d[dyn].fillna(self.fill_values_[dyn])
        if static:
            d[static] = d[static].fillna(self.medians_[static])
        return d


# --------------------------------------------------------------------------- #
# Batches and feature construction (shared by training windows and roll-outs)
# --------------------------------------------------------------------------- #
@dataclass
class Batch:
    bid: object
    dyn: np.ndarray       # (T, D) imputed dynamic state
    times: np.ndarray     # (T,)
    static: np.ndarray    # (S,)
    obs: np.ndarray       # (T, D) bool, really measured
    extra: np.ndarray     # (T, E) [phase] + [seen, age] per indicator column, in feature order
    t0: float             # batch start time (nan without phase)
    total: float          # normalising length for phase (nan without phase)


def iter_batches(df: pd.DataFrame, schema: Schema) -> Iterator[Batch]:
    """Yield `Batch` objects from a frame returned by `BatchPreprocessor.transform`."""
    dyn_cols = list(schema.dynamic_cols)
    obs_cols = [OBS_PREFIX + c for c in dyn_cols]
    for bid, g in df.groupby(schema.batch_col, sort=False):
        times = g[schema.time_col].to_numpy(dtype=float)
        parts, t0, total = [], np.nan, np.nan
        if schema.phase_on:
            t0, total = float(g[_T0].iloc[0]), float(g[_TOTAL].iloc[0])
            parts.append(((times - t0) / total)[:, None])
        for c in schema.indicator_cols:
            parts += [g[f"{c}__seen"].to_numpy(float)[:, None], g[f"{c}__age"].to_numpy(float)[:, None]]
        yield Batch(
            bid, g[dyn_cols].to_numpy(dtype=float), times,
            g[list(schema.static_cols)].iloc[0].to_numpy(dtype=float) if schema.static_cols else np.empty(0),
            g[obs_cols].to_numpy(dtype=bool),
            np.hstack(parts) if parts else np.empty((len(g), 0)), t0, total)


def feature_names(schema: Schema, add_diff: bool = True) -> List[str]:
    names = list(schema.dynamic_cols)
    if add_diff:
        names += [f"d_{c}" for c in schema.dynamic_cols]
    if schema.include_time:
        names.append(schema.time_col)
    names += list(schema.static_cols)
    if schema.phase_on:
        names.append("phase")
    for c in schema.indicator_cols:
        names += [f"{c}__seen", f"{c}__age"]
    return names


def assemble_features(cur: np.ndarray, prev: np.ndarray, times: np.ndarray,
                      static_rows: Optional[np.ndarray], add_diff: bool = True,
                      extra: Optional[np.ndarray] = None, include_time: bool = True) -> np.ndarray:
    """Feature rows from the current state, the previous state, the time and the extras."""
    parts = [cur]
    if add_diff:
        parts.append(cur - prev)
    if include_time:
        parts.append(np.asarray(times, dtype=float)[:, None])
    if static_rows is not None and static_rows.shape[1] > 0:
        parts.append(static_rows)
    if extra is not None and extra.shape[1] > 0:
        parts.append(extra)
    return np.hstack(parts)


def feature_matrix(b: Batch, schema: Schema, add_diff: bool = True) -> np.ndarray:
    """Features for every timestep of one batch. The first step has a zero 'diff'."""
    prev = np.vstack([b.dyn[:1], b.dyn[:-1]])
    srows = np.repeat(b.static[None, :], len(b.dyn), axis=0) if b.static.size else None
    return assemble_features(b.dyn, prev, b.times, srows, add_diff, b.extra, schema.include_time)


@dataclass
class SupervisedSet:
    X: np.ndarray            # (N, F) features at the origin step
    Y: np.ndarray            # (N, m) values `horizon` steps later; NaN where not actually measured
    base: np.ndarray         # (N, m) (imputed) values at the origin step, for delta targets / persistence
    groups: np.ndarray       # (N,) batch id of each sample
    origin_time: np.ndarray  # (N,)
    origin_idx: np.ndarray   # (N,) position of the origin row within its batch
    feature_names: List[str]
    output_cols: List[str]


def make_supervised(df: pd.DataFrame, schema: Schema, horizon: int = 1, add_diff: bool = True,
                    output_cols: Optional[Sequence[str]] = None) -> SupervisedSet:
    """Sliding windows over each batch: (state at t) -> (state at t + horizon).

    A batch with T rows yields T - horizon samples; a batch is never mixed with another.
    `df` must come from `BatchPreprocessor.transform`. Labels that were not measured
    are NaN (never imputed); callers drop those rows per output. Rows are NOT dropped
    because an *input* was blank: that is what the leading fill / indicators are for.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    dyn_cols = list(schema.dynamic_cols)
    out_cols = list(output_cols) if output_cols is not None else list(schema.target_cols)
    out_idx = [dyn_cols.index(c) for c in out_cols]
    X, Y, B, G, T0, O = [], [], [], [], [], []
    for b in iter_batches(df, schema):
        T = len(b.dyn)
        if T <= horizon:
            continue
        F = feature_matrix(b, schema, add_diff)
        X.append(F[: T - horizon])
        Y.append(np.where(b.obs[horizon:, out_idx], b.dyn[horizon:, out_idx], np.nan))
        B.append(b.dyn[: T - horizon, out_idx])
        G.extend([b.bid] * (T - horizon))
        T0.append(b.times[: T - horizon])
        O.append(np.arange(T - horizon))
    if not X:
        raise ValueError(f"No batch has more than {horizon} timesteps; cannot build horizon-{horizon} samples.")
    groups = np.empty(len(G), dtype=object)
    groups[:] = G
    return SupervisedSet(np.vstack(X), np.vstack(Y), np.vstack(B), groups, np.concatenate(T0),
                         np.concatenate(O), feature_names(schema, add_diff), out_cols)


def kfold_batches(batch_ids: Sequence, n_splits: int = 5, seed: int = 0):
    """Yield (train_ids, test_ids) with whole batches held out together."""
    ids = np.array(pd.unique(pd.Series(list(batch_ids))), dtype=object)
    if n_splits < 2 or n_splits > len(ids):
        raise ValueError(f"n_splits={n_splits} is invalid for {len(ids)} batches.")
    np.random.default_rng(seed).shuffle(ids)
    folds = np.array_split(ids, n_splits)
    for k in range(n_splits):
        train = np.concatenate([folds[j] for j in range(n_splits) if j != k])
        yield train, folds[k]
