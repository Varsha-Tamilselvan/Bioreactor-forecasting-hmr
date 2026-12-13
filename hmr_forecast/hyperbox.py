"""Hyperbox Mixture Regression (HMR).

Implements the architecture of Nik-Khorasani, Khuat & Gabrys (2025),
"Hyperbox Mixture Regression for process performance prediction in antibody
production", Digital Chemical Engineering 14, 100221.

Network (paper Eq. 1-5)
    layer 1  fuzzy hyperbox membership            u_l(x)
    layer 2  membership normalisation             z_l(x) = u_l / sum_j u_j
    layer 3  one local linear model per hyperbox  f_l(x) = d_l . x + r_l
    layer 4  weighted sum                         y(x)   = sum_l z_l(x) f_l(x)

Learning (paper Sec. 2.2)
    1. single-pass min-max hyperbox clustering (Eq. 6-8): each sample either
       expands one of its top-K winning boxes or founds a new box;
    2. all local linear models solved jointly by least squares (Eq. 9-16).

Deliberate deviations from the paper (all documented because they matter for
very small datasets such as short bioreactor batches):
    * Ridge-regularised least squares instead of a plain pseudo-inverse. With
      few samples the number of parameters L*(n+1) easily exceeds N.
    * A sample that already lies inside a ranked box is absorbed by it instead
      of being forced through the expansion test.
    * Samples with zero membership in every box (possible at inference when
      lam is large) fall back to the nearest box instead of dividing by zero.
    * Optional shuffling of the presentation order (single-pass learning is
      order dependent; the fixed seed keeps it deterministic).
    * Inputs are clipped to [-clip_margin, 1 + clip_margin] after min-max
      scaling so local linear models cannot extrapolate wildly.
    * Multi-output: all targets share the same hyperboxes and are solved in a
      single least-squares problem. Targets are standardised internally.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_array, check_is_fitted

_ROW_CHUNK = 256     # rows per block when evaluating memberships
_PRED_CHUNK = 2048   # rows per block when building the design matrix


# --------------------------------------------------------------------------- #
# Layer 1: membership function and distance
# --------------------------------------------------------------------------- #
def hyperbox_membership(X: np.ndarray, V: np.ndarray, W: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """Membership of each row of X in each hyperbox (paper Eq. 1-2).

    X: (N, n); V, W: (L, n) min / max points. Returns (N, L) in [0, 1].
    u = min_i min(1 - g(x_i - w_i), 1 - g(v_i - x_i)),  g(r) = clip(r * lam, 0, 1).
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    out = np.empty((X.shape[0], V.shape[0]))
    for s in range(0, X.shape[0], _ROW_CHUNK):
        xb = X[s:s + _ROW_CHUNK, None, :]
        over = np.clip((xb - W[None]) * lam, 0.0, 1.0)
        under = np.clip((V[None] - xb) * lam, 0.0, 1.0)
        out[s:s + _ROW_CHUNK] = 1.0 - np.maximum(over, under).max(axis=2)
    return out


def hyperbox_distance(X: np.ndarray, V: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Euclidean distance from each row of X to each box (0 if inside)."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    out = np.empty((X.shape[0], V.shape[0]))
    for s in range(0, X.shape[0], _ROW_CHUNK):
        xb = X[s:s + _ROW_CHUNK, None, :]
        excess = np.maximum(xb - W[None], 0.0) + np.maximum(V[None] - xb, 0.0)
        out[s:s + _ROW_CHUNK] = np.sqrt((excess ** 2).sum(axis=2))
    return out


# --------------------------------------------------------------------------- #
# Single HMR model
# --------------------------------------------------------------------------- #
class HyperboxMixtureRegressor(RegressorMixin, BaseEstimator):
    """Hyperbox Mixture Regression (scikit-learn compatible, multi-output).

    Parameters
    ----------
    theta : float in (0, 1]
        Expansion coefficient. Smaller -> more, tighter hyperboxes (use for
        strongly non-linear targets); larger -> fewer, wider boxes.
    lam : float > 0
        Membership sensitivity. Paper uses 1. Larger -> sharper membership
        decay outside a box, i.e. more local behaviour.
    top_k : int
        Number of winning boxes tried for expansion before a new box is created.
    dim_fraction : float in (0, 1]
        Fraction of dimensions that must satisfy the expansion criterion
        (paper: 0.6, from Kumar et al. 2019). Use 1.0 for strict boxes.
    ridge : float >= 0
        L2 penalty of the least-squares solve.
    shuffle : bool
        Randomise sample order during hyperbox learning.
    clip_margin : float or None
        Scaled inputs are clipped to [-m, 1 + m]. None disables clipping.
    random_state : int
    """

    def __init__(self, theta: float = 0.2, lam: float = 1.0, top_k: int = 5,
                 dim_fraction: float = 0.6, ridge: float = 1e-2, shuffle: bool = True,
                 clip_margin: Optional[float] = 0.5, random_state: int = 0):
        self.theta = theta
        self.lam = lam
        self.top_k = top_k
        self.dim_fraction = dim_fraction
        self.ridge = ridge
        self.shuffle = shuffle
        self.clip_margin = clip_margin
        self.random_state = random_state

    # ------------------------------------------------------------------ fit
    def _validate_params(self) -> None:
        if not (0 < self.theta <= 1):
            raise ValueError("theta must be in (0, 1].")
        if self.lam <= 0:
            raise ValueError("lam must be > 0.")
        if int(self.top_k) < 1:
            raise ValueError("top_k must be >= 1.")
        if not (0 < self.dim_fraction <= 1):
            raise ValueError("dim_fraction must be in (0, 1].")
        if self.ridge < 0:
            raise ValueError("ridge must be >= 0.")
        if self.clip_margin is not None and self.clip_margin < 0:
            raise ValueError("clip_margin must be None or >= 0.")

    def fit(self, X, y):
        self._validate_params()
        X = check_array(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.y_1d_ = y.ndim == 1
        Y = y.reshape(len(y), -1)
        if len(X) != len(Y):
            raise ValueError("X and y have inconsistent numbers of samples.")
        if not np.isfinite(Y).all():
            raise ValueError("y contains NaN or infinite values.")

        self.n_features_in_ = X.shape[1]
        self.x_min_ = X.min(axis=0)
        rng_ = X.max(axis=0) - self.x_min_
        rng_[rng_ < 1e-12] = 1.0
        self.x_range_ = rng_
        self.y_mean_ = Y.mean(axis=0)
        sd = Y.std(axis=0)
        sd[sd < 1e-12] = 1.0
        self.y_std_ = sd

        Xs = self._scale_x(X)
        Ys = (Y - self.y_mean_) / self.y_std_
        self._learn_hyperboxes(Xs)
        A = self._design(Xs)
        self.coef_ = self._solve(A, Ys)
        return self

    def _scale_x(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.x_min_) / self.x_range_
        if self.clip_margin is not None:
            Z = np.clip(Z, -self.clip_margin, 1.0 + self.clip_margin)
        return Z

    def _learn_hyperboxes(self, Xs: np.ndarray) -> None:
        """Single-pass min-max clustering (paper Sec. 2.2.1)."""
        N, n = Xs.shape
        lam, theta = self.lam, self.theta
        rng = np.random.default_rng(self.random_state)
        order = rng.permutation(N) if self.shuffle else np.arange(N)
        V = np.empty((N, n))
        W = np.empty((N, n))
        counts = np.zeros(N, dtype=int)
        L = 0
        need = self.dim_fraction * n - 1e-9
        for i in order:
            x = Xs[i]
            if L == 0:
                V[0] = W[0] = x
                counts[0] = 1
                L = 1
                continue
            v, w = V[:L], W[:L]
            mem = 1.0 - np.maximum(np.clip((x - w) * lam, 0, 1), np.clip((v - x) * lam, 0, 1)).max(axis=1)
            dist = np.sqrt((np.maximum(x - w, 0.0) ** 2 + np.maximum(v - x, 0.0) ** 2).sum(axis=1))
            winners = np.lexsort((dist, -mem))[: int(self.top_k)]   # membership desc, distance asc
            placed = False
            for l in winners:
                if dist[l] == 0.0:                                   # already inside: absorb
                    counts[l] += 1
                    placed = True
                    break
                new_v = np.minimum(v[l], x)                          # Eq. 7
                new_w = np.maximum(w[l], x)                          # Eq. 8
                if np.count_nonzero((new_w - new_v) <= theta) >= need:   # Eq. 6
                    V[l], W[l] = new_v, new_w
                    counts[l] += 1
                    placed = True
                    break
            if not placed:
                V[L] = W[L] = x
                counts[L] = 1
                L += 1
        self.V_, self.W_, self.box_counts_ = V[:L].copy(), W[:L].copy(), counts[:L].copy()

    def _normalized_membership(self, Xs: np.ndarray) -> np.ndarray:
        U = hyperbox_membership(Xs, self.V_, self.W_, self.lam)
        total = U.sum(axis=1)
        bad = total <= 1e-12
        if bad.any():                                                # nearest-box fallback
            nearest = hyperbox_distance(Xs[bad], self.V_, self.W_).argmin(axis=1)
            U[bad] = 0.0
            U[np.flatnonzero(bad), nearest] = 1.0
            total = U.sum(axis=1)
        return U / total[:, None]

    def _design(self, Xs: np.ndarray) -> np.ndarray:
        """Matrix A of Eq. 10-12: row h = [z_h1*[x_h,1], ..., z_hL*[x_h,1]]."""
        Z = self._normalized_membership(Xs)
        Xa = np.hstack([Xs, np.ones((len(Xs), 1))])
        return (Z[:, :, None] * Xa[:, None, :]).reshape(len(Xs), -1)

    def _solve(self, A: np.ndarray, Y: np.ndarray) -> np.ndarray:
        N, S = A.shape
        a = float(self.ridge)
        try:
            if S <= N:
                G = A.T @ A
                G[np.diag_indices(S)] += a
                return np.linalg.solve(G, A.T @ Y)
            K = A @ A.T                                              # dual form when S > N
            K[np.diag_indices(N)] += a
            return A.T @ np.linalg.solve(K, Y)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(A, Y, rcond=None)[0]

    # -------------------------------------------------------------- predict
    def predict(self, X) -> np.ndarray:
        check_is_fitted(self, ["coef_", "V_"])
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}.")
        Xs = self._scale_x(X)
        out = np.empty((len(Xs), self.coef_.shape[1]))
        for s in range(0, len(Xs), _PRED_CHUNK):
            out[s:s + _PRED_CHUNK] = self._design(Xs[s:s + _PRED_CHUNK]) @ self.coef_
        out = out * self.y_std_ + self.y_mean_
        return out.ravel() if self.y_1d_ else out

    # ------------------------------------------------------ interpretability
    @property
    def n_hyperboxes_(self) -> int:
        check_is_fitted(self, "V_")
        return int(self.V_.shape[0])

    def _bounds_original(self):
        return self.V_ * self.x_range_ + self.x_min_, self.W_ * self.x_range_ + self.x_min_

    def rules(self, feature_names: Optional[Sequence[str]] = None) -> List[Dict]:
        """Fuzzy if-then antecedents: one hyperbox (in original units) per rule."""
        check_is_fitted(self, "V_")
        names = list(feature_names) if feature_names is not None else [f"x{i}" for i in range(self.n_features_in_)]
        lo, hi = self._bounds_original()
        return [
            {"box": l, "n_train": int(self.box_counts_[l]),
             "bounds": {names[i]: (float(lo[l, i]), float(hi[l, i])) for i in range(len(names))}}
            for l in range(self.n_hyperboxes_)
        ]

    def explain(self, x, feature_names: Optional[Sequence[str]] = None, top: int = 3) -> List[Dict]:
        """Boxes that dominate the prediction for one sample.

        Returns, for the `top` boxes by normalised membership: weight, the box's
        local linear prediction (original units) and its bounds.
        """
        check_is_fitted(self, "coef_")
        x = np.asarray(x, dtype=float).reshape(1, -1)
        Xs = self._scale_x(x)
        z = self._normalized_membership(Xs)[0]
        xa = np.append(Xs[0], 1.0)
        coef = self.coef_.reshape(self.n_hyperboxes_, self.n_features_in_ + 1, -1)
        local = np.einsum("f,lfm->lm", xa, coef) * self.y_std_ + self.y_mean_
        rules = self.rules(feature_names)
        out = []
        for l in np.argsort(-z)[:top]:
            out.append({"box": int(l), "weight": float(z[l]), "local_prediction": local[l],
                        "n_train": int(self.box_counts_[l]), "bounds": rules[l]["bounds"]})
        return out


# --------------------------------------------------------------------------- #
# Ensemble (robustness + uncertainty)
# --------------------------------------------------------------------------- #
class HMREnsemble(RegressorMixin, BaseEstimator):
    """Average of HMRs trained with different sample orders and jittered theta.

    Single-pass hyperbox learning depends on presentation order, and with a few
    hundred samples that variance is noticeable; averaging removes most of it and
    gives a spread (`predict_std`) usable as a cheap uncertainty signal.
    """

    def __init__(self, n_members: int = 5, theta: float = 0.2, lam: float = 1.0, top_k: int = 5,
                 dim_fraction: float = 0.6, ridge: float = 1e-2, clip_margin: Optional[float] = 0.5,
                 theta_jitter: float = 0.25, random_state: int = 0):
        self.n_members = n_members
        self.theta = theta
        self.lam = lam
        self.top_k = top_k
        self.dim_fraction = dim_fraction
        self.ridge = ridge
        self.clip_margin = clip_margin
        self.theta_jitter = theta_jitter
        self.random_state = random_state

    def fit(self, X, y):
        if self.n_members < 1:
            raise ValueError("n_members must be >= 1.")
        rng = np.random.default_rng(self.random_state)
        self.members_ = []
        for i in range(int(self.n_members)):
            th = float(np.clip(self.theta * (1.0 + self.theta_jitter * rng.uniform(-1, 1)), 1e-3, 1.0))
            m = HyperboxMixtureRegressor(
                theta=th, lam=self.lam, top_k=self.top_k, dim_fraction=self.dim_fraction,
                ridge=self.ridge, shuffle=True, clip_margin=self.clip_margin,
                random_state=int(self.random_state) + i)
            self.members_.append(m.fit(X, y))
        return self

    def _stack(self, X) -> np.ndarray:
        check_is_fitted(self, "members_")
        return np.stack([m.predict(X) for m in self.members_], axis=0)

    def predict(self, X) -> np.ndarray:
        return self._stack(X).mean(axis=0)

    def predict_std(self, X) -> np.ndarray:
        return self._stack(X).std(axis=0)

    @property
    def n_hyperboxes_(self) -> float:
        return float(np.mean([m.n_hyperboxes_ for m in self.members_]))
