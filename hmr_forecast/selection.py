"""Feature selection.

`select_features_paper`  the procedure of the paper (Sec. 3.2): nested CV, theta re-tuned at every
                         feature-set size, final set = features chosen in >= 3 of 5 outer folds.
`select_features`        a cheaper single-level variant (fixed hyper-parameters, optional 1-SE rule).
                         NOT the paper's procedure; useful for quick looks.

Run either on TRAINING batches only; the chosen subset then goes to
`BioreactorForecaster(feature_subsets={target: result.selected})`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .data import BatchPreprocessor, Schema, kfold_batches, make_supervised
from .models import make_model


@dataclass
class SelectionResult:
    ranking: pd.Series      # |corr| per feature, descending
    curve: pd.DataFrame     # k, cv_error (RMSE / std of target), cv_se
    selected: List[str]


def select_features(df: pd.DataFrame, schema: Schema, target: str, horizon: int = 1,
                    predict_delta: bool = True, add_diff: bool = True, model: str = "hmr",
                    model_params: Optional[dict] = None, n_splits: int = 5, max_features: Optional[int] = None,
                    one_se: bool = True, always_include: Optional[List[str]] = None, seed: int = 0,
                    impute: str = "ffill") -> SelectionResult:
    """Forward selection over the |correlation| ranking.

    one_se : pick the smallest feature set within one standard error of the best
             (parsimony matters with ~100 short batches).
    always_include : features kept in every candidate set (e.g. the target itself).
    """
    pre = BatchPreprocessor(schema, impute=impute).fit(df)
    S = make_supervised(pre.transform(df), schema, horizon, add_diff, output_cols=[target])
    ok = np.isfinite(S.Y[:, 0])
    X, g = S.X[ok], S.groups[ok]
    y = S.Y[ok, 0] - (S.base[ok, 0] if predict_delta else 0.0)
    names = S.feature_names

    sd = X.std(axis=0)
    corr = np.array([abs(np.corrcoef(X[:, j], y)[0, 1]) if sd[j] > 1e-12 else 0.0 for j in range(X.shape[1])])
    ranking = pd.Series(corr, index=names).sort_values(ascending=False)
    always = list(always_include or [])
    order = always + [f for f in ranking.index if f not in always]
    kmax = min(max_features or len(order), len(order))

    folds = list(kfold_batches(pd.unique(g), n_splits, seed))
    ysd = y.std() or 1.0
    rows = []
    for k in range(max(1, len(always)), kmax + 1):
        cols = [names.index(f) for f in order[:k]]
        errs = []
        for tr, te in folds:
            tri, tei = np.isin(g, tr), np.isin(g, te)
            est = make_model(model, model_params, seed).fit(X[tri][:, cols], y[tri].reshape(-1, 1))
            pred = np.asarray(est.predict(X[tei][:, cols])).reshape(-1)
            errs.append(np.sqrt(np.mean((pred - y[tei]) ** 2)) / ysd)
        rows.append({"k": k, "cv_error": float(np.mean(errs)),
                     "cv_se": float(np.std(errs, ddof=1) / np.sqrt(len(errs))) if len(errs) > 1 else 0.0})
    curve = pd.DataFrame(rows)
    best = curve["cv_error"].idxmin()
    if one_se:
        thr = curve.loc[best, "cv_error"] + curve.loc[best, "cv_se"]
        k_sel = int(curve.loc[curve["cv_error"] <= thr, "k"].min())
    else:
        k_sel = int(curve.loc[best, "k"])
    return SelectionResult(ranking, curve, order[:k_sel])


# --------------------------------------------------------------------------- #
# Paper-faithful procedure (Nik-Khorasani et al. 2025, Sec. 3.2)
# --------------------------------------------------------------------------- #
@dataclass
class PaperSelection:
    selected: List[str]          # final features: chosen in >= min_folds outer folds, best first
    votes: pd.Series             # number of outer folds in which each feature was in the chosen set
    per_fold: pd.DataFrame       # fold, k_best, val_rmse, features
    curves: pd.DataFrame         # fold, k, feature_added, val_rmse, tuned params at that k
    min_folds: int


def _rmse(est, Xva, yva):
    return float(np.sqrt(np.mean((np.asarray(est.predict(Xva)).reshape(-1) - yva) ** 2)))


def select_features_paper(df: pd.DataFrame, schema: Schema, target: str, horizon: int = 1,
                          predict_delta: bool = True, add_diff: bool = True, model: str = "hmr",
                          base_params: Optional[dict] = None,
                          theta_grid: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
                          outer_splits: int = 5, inner_splits: int = 5, min_folds: Optional[int] = None,
                          max_features: Optional[int] = None, always_include: Optional[Sequence[str]] = None,
                          rank_on: str = "level", seed: int = 0, n_jobs: int = 1,
                          impute: str = "ffill") -> PaperSelection:
    """Paper procedure, per target, on batch-grouped folds.

    For every outer fold (training part = 'selection' folds, one fold = validation):
      1. rank all features by |correlation| with the target, using the training part only;
      2. for k = 1..K: take the top-k features, tune theta by INNER CV on the training part
         (lowest mean RMSE), refit with the best theta, record RMSE on the outer validation fold;
      3. keep the k with the lowest validation RMSE -> that fold's selected list.
    Final features = those present in the selected list of at least `min_folds` outer folds
    (default 3 of 5, i.e. ceil(0.6 * outer_splits)).

    rank_on : "level" correlates with y(t+h) as in the paper; "delta" with the quantity actually
              modelled when predict_delta=True.
    always_include : kept in every candidate set (default: the target's own column, the
              autoregressive anchor, which the paper's ranking also puts first).
    Cost ~ outer * K * len(theta_grid) * inner model fits; use n_jobs and fewer folds/thetas to speed up.
    """
    if rank_on not in ("level", "delta"):
        raise ValueError("rank_on must be 'level' or 'delta'.")
    pre = BatchPreprocessor(schema, impute=impute).fit(df)
    S = make_supervised(pre.transform(df), schema, horizon, add_diff, output_cols=[target])
    ok = np.isfinite(S.Y[:, 0])
    X, g, names = S.X[ok], S.groups[ok], S.feature_names
    y_level = S.Y[ok, 0]
    y_fit = y_level - S.base[ok, 0] if predict_delta else y_level
    y_rank = y_level if rank_on == "level" else y_fit
    always = list(always_include) if always_include is not None else [target]
    for a in always:
        if a not in names:
            raise ValueError(f"always_include feature '{a}' is not a model feature. Available: {names}")
    kmax = min(max_features or len(names), len(names))
    kmin = max(1, len(always))
    min_folds = int(min_folds or int(np.ceil(0.6 * outer_splits)))
    base = dict(base_params or {})
    params_list = [{**base, "theta": float(t)} for t in theta_grid] if model == "hmr" else [base]
    outer = list(kfold_batches(pd.unique(g), outer_splits, seed))

    def run_fold(f, tr_ids, va_ids):
        tr, va = np.isin(g, tr_ids), np.isin(g, va_ids)
        Xtr, ytr, gtr = X[tr], y_fit[tr], g[tr]
        sd = Xtr.std(axis=0)
        corr = np.array([abs(np.corrcoef(Xtr[:, j], y_rank[tr])[0, 1]) if sd[j] > 1e-12 else 0.0
                         for j in range(len(names))])
        corr = np.nan_to_num(corr)
        order = always + [names[j] for j in np.argsort(-corr, kind="stable") if names[j] not in always]
        inner = [(np.isin(gtr, a), np.isin(gtr, b)) for a, b in
                 kfold_batches(pd.unique(gtr), inner_splits, seed + 1 + f)]
        rows = []
        for k in range(kmin, kmax + 1):
            cols = [names.index(n) for n in order[:k]]
            best_p, best_s = None, np.inf
            for p in params_list:                                     # inner CV: tune theta for THIS feature set
                sc = np.mean([_rmse(make_model(model, p, seed).fit(Xtr[a][:, cols], ytr[a]),
                                    Xtr[b][:, cols], ytr[b]) for a, b in inner])
                if sc < best_s:
                    best_p, best_s = p, sc
            est = make_model(model, best_p, seed).fit(Xtr[:, cols], ytr)
            rows.append({"fold": f, "k": k, "feature_added": order[k - 1],
                         "val_rmse": _rmse(est, X[va][:, cols], y_fit[va]), "inner_rmse": float(best_s),
                         **{f"param_{a}": b for a, b in best_p.items()}})
        cur = pd.DataFrame(rows)
        k_best = int(cur.loc[cur["val_rmse"].idxmin(), "k"])
        return cur, order[:k_best], order

    res = Parallel(n_jobs=n_jobs)(delayed(run_fold)(f, tr, va) for f, (tr, va) in enumerate(outer))
    curves = pd.concat([r[0] for r in res], ignore_index=True)
    votes = pd.Series(0, index=names, dtype=int)
    rank_pos = pd.DataFrame({f: pd.Series({n: i for i, n in enumerate(r[2])}) for f, r in enumerate(res)})
    per_fold = []
    for f, (cur, sel, _) in enumerate(res):
        votes[sel] += 1
        per_fold.append({"fold": f, "k_best": len(sel), "val_rmse": float(cur["val_rmse"].min()),
                         "features": list(sel)})
    mean_rank = rank_pos.mean(axis=1)
    keep = [n for n in names if votes[n] >= min_folds or n in always]
    if len(keep) <= len(always):                                       # no consensus: fall back to median size
        k_med = int(round(np.median([r["k_best"] for r in per_fold])))
        keep = sorted(names, key=lambda n: (-votes[n], mean_rank[n]))[:max(k_med, len(always))]
        keep = list(dict.fromkeys(always + keep))
    selected = sorted(keep, key=lambda n: (n not in always, -votes[n], mean_rank[n]))
    return PaperSelection(selected, votes.sort_values(ascending=False), pd.DataFrame(per_fold), curves, min_folds)
