import numpy as np
import pytest

from hmr_forecast.hyperbox import HMREnsemble, HyperboxMixtureRegressor, hyperbox_membership


def naive_membership(x, v, w, lam):
    """Direct transcription of paper Eq. 1-2 for one sample / one box."""
    g = lambda r: 1.0 if r * lam > 1 else (r * lam if r * lam >= 0 else 0.0)
    return min(min(1 - g(x[i] - w[i]), 1 - g(v[i] - x[i])) for i in range(len(x)))


def test_membership_matches_paper_formula():
    rng = np.random.default_rng(0)
    V = rng.random((6, 4)) * 0.5
    W = V + rng.random((6, 4)) * 0.4
    X = rng.random((10, 4)) * 1.4 - 0.2
    for lam in (0.5, 1.0, 3.0):
        U = hyperbox_membership(X, V, W, lam)
        for i in range(len(X)):
            for l in range(len(V)):
                assert U[i, l] == pytest.approx(naive_membership(X[i], V[l], W[l], lam))


def test_inside_box_is_full_membership():
    V, W = np.array([[0.2, 0.2]]), np.array([[0.6, 0.6]])
    assert hyperbox_membership(np.array([[0.3, 0.5]]), V, W)[0, 0] == 1.0


def test_every_training_sample_lies_in_a_box():
    rng = np.random.default_rng(1)
    X = rng.random((200, 5))
    m = HyperboxMixtureRegressor(theta=0.3, clip_margin=None).fit(X, X[:, 0])
    U = hyperbox_membership(m._scale_x(X), m.V_, m.W_, m.lam)
    assert (U.max(axis=1) > 1 - 1e-9).all()


def test_theta_controls_number_of_boxes():
    rng = np.random.default_rng(2)
    X = rng.random((300, 4))
    n = [HyperboxMixtureRegressor(theta=t, dim_fraction=1.0).fit(X, X[:, 0]).n_hyperboxes_ for t in (0.05, 0.2, 0.6, 1.0)]
    assert n == sorted(n, reverse=True) and n[-1] == 1 and n[0] > n[1]


def test_global_linear_function_recovered_exactly():
    # sum_l z_l = 1, so identical local models reproduce any linear function exactly.
    rng = np.random.default_rng(3)
    X = rng.random((150, 3))
    y = X @ np.array([1.5, -2.0, 0.7]) + 0.3
    m = HyperboxMixtureRegressor(theta=0.2, ridge=1e-10).fit(X, y)
    assert m.n_hyperboxes_ > 1
    assert np.sqrt(np.mean((m.predict(X) - y) ** 2)) < 1e-3


def test_nonlinear_function_beats_global_linear():
    rng = np.random.default_rng(4)
    X = rng.random((400, 2))
    y = np.sin(6 * X[:, 0]) + X[:, 1] ** 2
    Xt = rng.random((200, 2))
    yt = np.sin(6 * Xt[:, 0]) + Xt[:, 1] ** 2
    rmse = lambda m: np.sqrt(np.mean((m.predict(Xt) - yt) ** 2))
    lin = HyperboxMixtureRegressor(theta=1.0, ridge=1e-3).fit(X, y)       # single box = linear regression
    sharp = HyperboxMixtureRegressor(theta=0.15, lam=3.0, ridge=1e-3).fit(X, y)
    diffuse = HyperboxMixtureRegressor(theta=0.15, lam=1.0, ridge=1e-3).fit(X, y)   # paper default
    assert rmse(sharp) < 0.2 * rmse(lin)
    # lam matters: with lam=1 memberships overlap so much the mixture is nearly global
    assert rmse(sharp) < 0.5 * rmse(diffuse) < rmse(lin)


def test_far_away_points_do_not_produce_nan():
    rng = np.random.default_rng(5)
    X = rng.random((80, 3))
    m = HyperboxMixtureRegressor(theta=0.1, lam=50.0, clip_margin=None).fit(X, X.sum(1))
    far = np.full((4, 3), 50.0)                       # zero membership in every box
    assert np.isfinite(m.predict(far)).all()
    assert np.allclose(m._normalized_membership(m._scale_x(far)).sum(1), 1.0)


def test_multi_output_and_determinism():
    rng = np.random.default_rng(6)
    X = rng.random((120, 4))
    Y = np.c_[X[:, 0] * 3, X[:, 1] - X[:, 2]]
    a = HyperboxMixtureRegressor(random_state=7).fit(X, Y).predict(X)
    b = HyperboxMixtureRegressor(random_state=7).fit(X, Y).predict(X)
    assert a.shape == (120, 2) and np.array_equal(a, b)


def test_ensemble_std_and_rules():
    rng = np.random.default_rng(8)
    X = rng.random((120, 3))
    y = np.sin(4 * X[:, 0])
    ens = HMREnsemble(n_members=4, theta=0.2).fit(X, y)
    assert ens.predict_std(X).shape == y.shape and ens.predict_std(X).max() > 0
    m = ens.members_[0]
    rules = m.rules(["a", "b", "c"])
    assert len(rules) == m.n_hyperboxes_ and set(rules[0]["bounds"]) == {"a", "b", "c"}
    ex = m.explain(X[0], ["a", "b", "c"], top=2)
    assert abs(sum(e["weight"] for e in ex)) <= 1.0 + 1e-9


def test_bad_inputs_rejected():
    with pytest.raises(ValueError):
        HyperboxMixtureRegressor(theta=0).fit(np.zeros((5, 2)), np.zeros(5))
    with pytest.raises(ValueError):
        HyperboxMixtureRegressor().fit(np.zeros((5, 2)), np.array([0, 1, np.nan, 0, 0.0]))
