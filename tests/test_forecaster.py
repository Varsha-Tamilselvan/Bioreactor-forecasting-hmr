import warnings

import numpy as np
import pandas as pd
import pytest

from hmr_forecast import (BioreactorForecaster, Schema, cross_validate, grid_search, holdout_split,
                          make_synthetic_bioreactor, select_features, summarize)

SCHEMA = Schema("batch_id", "day", ("temperature", "ph", "glucose", "lactate", "vcd"),
                ("titer", "viability"), static_cols=("seed_vcd",))


@pytest.fixture(scope="module")
def data():
    return make_synthetic_bioreactor(n_batches=60, seed=1)


def make(strategy="direct", model="hmr", **kw):
    kw.setdefault("model_params", {"theta": 0.2, "ridge": 0.1} if model.startswith("hmr") else None)
    return BioreactorForecaster(SCHEMA, max_horizon=3, strategy=strategy, model=model, **kw)


def test_synthetic_data_matches_problem_description(data):
    sizes = data.groupby("batch_id").size()
    assert sizes.max() <= 13 and 7 <= sizes.mean() <= 9 and sizes.min() >= 5
    assert data[["glucose", "titer"]].isna().any().any()


@pytest.mark.parametrize("strategy", ["direct", "recursive"])
def test_predict_frame_schema_and_alignment(data, strategy):
    fc = make(strategy).fit(data)
    p = fc.predict_frame(data)
    assert {"target", "horizon", "origin_idx", "y_pred", "y_true", "y_origin", "y_std"} <= set(p.columns)
    assert set(p.target) == {"titer", "viability"} and set(p.horizon) == {1, 2, 3}
    assert np.isfinite(p.y_pred).all()
    # y_true really is the observed value h rows after the origin
    row = p[(p.batch_id == "B000") & (p.target == "titer") & (p.horizon == 2) & (p.origin_idx == 1)].iloc[0]
    b = data[data.batch_id == "B000"].reset_index(drop=True)
    expect = b.loc[3, "titer"]
    assert (np.isnan(row.y_true) and np.isnan(expect)) or row.y_true == pytest.approx(expect)
    # origins whose future lies beyond the batch have no truth
    last = p[(p.batch_id == "B000") & (p.origin_idx == len(b) - 1)]
    assert last.y_true.isna().all()


def test_direct_forecast_ignores_the_future(data):
    """Leakage test: editing rows after an origin must not change that origin's forecast."""
    fc = make("direct").fit(data)
    b = data[data.batch_id == "B003"].reset_index(drop=True)
    o = 3
    base = fc.predict_frame(b)
    tampered = b.copy()
    tampered.loc[o + 1:, ["glucose", "lactate", "vcd", "titer", "viability", "ph"]] = 999.0
    alt = fc.predict_frame(tampered)
    sel = lambda f: f[f.origin_idx <= o].sort_values(["target", "horizon", "origin_idx"]).y_pred.to_numpy()
    assert np.allclose(sel(base), sel(alt))


def test_recursive_without_known_cols_ignores_the_future(data):
    fc = make("recursive").fit(data)
    b = data[data.batch_id == "B005"].reset_index(drop=True)
    o = 2
    tampered = b.copy()
    tampered.loc[o + 1:, ["temperature", "glucose", "vcd", "titer"]] = 1e3
    a = fc.predict_frame(b)
    t = fc.predict_frame(tampered)
    sel = lambda f: f[f.origin_idx <= o].sort_values(["target", "horizon", "origin_idx"]).y_pred.to_numpy()
    assert np.allclose(sel(a), sel(t))


def test_persistence_equals_last_value(data):
    p = make("direct", "persistence").fit(data).predict_frame(data)
    assert np.allclose(p.y_pred, p.y_origin)
    r = make("recursive", "persistence").fit(data).predict_frame(data)
    assert np.allclose(r.y_pred, r.y_origin)
    s = summarize(p)
    assert np.allclose(s["skill"], 0.0)
    with pytest.raises(ValueError):
        BioreactorForecaster(SCHEMA, model="persistence", predict_delta=False)


def test_known_future_values_are_used(data):
    fc = make("recursive", known_cols=["temperature"]).fit(data)
    hist = data[data.batch_id == "B002"].iloc[:4]
    hot = fc.forecast(hist, 3, future=pd.DataFrame({"temperature": [37.0] * 3}))
    cold = fc.forecast(hist, 3, future=pd.DataFrame({"temperature": [31.0] * 3}))
    assert not np.allclose(hot.titer, cold.titer) or not np.allclose(hot.viability, cold.viability)
    held = fc.forecast(hist, 3)                       # no plan supplied -> holds last temperature
    assert np.isfinite(held[["titer", "viability"]].to_numpy()).all()


def test_forecast_output_and_bounds(data):
    fc = make("direct", bounds={"viability": (0, 100), "titer": (0, None)}).fit(data)
    hist = data[data.batch_id == "B001"].drop(columns="batch_id").iloc[:5]     # batch column optional
    f = fc.forecast(hist, steps=3)
    assert list(f["step"]) == [1, 2, 3] and f.time.iloc[0] == hist.day.iloc[-1] + 1
    assert (f.viability <= 100).all() and (f.titer >= 0).all()
    with pytest.raises(ValueError):
        fc.forecast(hist, steps=4)                    # beyond trained horizon for direct
    rec = make("recursive").fit(data).forecast(hist, steps=6)   # recursive can go beyond max_horizon
    assert len(rec) == 6


def test_ensemble_gives_uncertainty_for_both_strategies(data):
    for strat in ("direct", "recursive"):
        fc = make(strat, "hmr_ensemble", model_params={"n_members": 3, "theta": 0.2}).fit(data)
        f = fc.forecast(data[data.batch_id == "B004"].iloc[:4], 2)
        assert np.isfinite(f["titer_std"]).all() and (f["titer_std"] >= 0).all()


def test_save_load_roundtrip(data, tmp_path):
    fc = make("direct").fit(data)
    path = str(tmp_path / "m.pkl")
    fc.save(path)
    a = fc.predict_frame(data.iloc[:30]).y_pred
    b = BioreactorForecaster.load(path).predict_frame(data.iloc[:30]).y_pred
    assert np.array_equal(a, b)


def test_explain_returns_rules(data):
    fc = make("direct").fit(data)
    ex = fc.explain(data[data.batch_id == "B001"].iloc[:4], "titer", top=2)
    assert len(ex) == 2
    assert set(ex[0]) >= {"box", "weight", "local_prediction", "n_train", "bounds"}
    assert "glucose" in ex[0]["bounds"] and ex[0]["weight"] >= ex[1]["weight"]


def test_short_data_is_rejected_clearly():
    tiny = make_synthetic_bioreactor(n_batches=3, seed=0)
    with pytest.raises(ValueError, match="usable training rows|Reduce max_horizon"):
        make("direct").fit(tiny)


def test_cv_is_grouped_and_hmr_is_useful(data):
    batch = "batch_id"
    preds = cross_validate(data, batch, lambda: make("direct"), n_splits=4, seed=0)
    # every batch is predicted exactly once, by a model that never saw it
    assert preds.groupby(batch)["fold"].nunique().max() == 1
    s = summarize(preds)
    assert (s.loc[s.horizon == 1, "skill"] > 0).all()          # beats persistence one step ahead


def test_grid_search_and_holdout(data):
    train, test = holdout_split(data, "batch_id", 0.25, seed=0)
    assert not set(train.batch_id) & set(test.batch_id)
    factory = lambda **p: make("direct", model_params=p)
    best, res = grid_search(train, "batch_id", factory, {"theta": [0.1, 0.4], "ridge": [0.01, 1.0]}, n_splits=3)
    assert set(best) == {"theta", "ridge"} and len(res) == 4 and res.score.is_monotonic_increasing


def test_feature_selection_returns_subset(data):
    r = select_features(data, SCHEMA, "titer", horizon=1, n_splits=3, max_features=6,
                        always_include=["titer"], model_params={"theta": 0.3, "ridge": 0.1})
    assert r.selected[0] == "titer" and 1 <= len(r.selected) <= 6
    fc = BioreactorForecaster(SCHEMA, 2, model_params={"theta": 0.3}, feature_subsets={"titer": r.selected})
    fc.fit(data)
    titer_model, viab_model = fc.models_[1]            # output order follows schema.target_cols
    assert len(titer_model.feat_idx) == len(r.selected)
    assert len(viab_model.feat_idx) == len(fc.feature_names_)   # unrestricted target keeps all features


def test_constructor_validation():
    with pytest.raises(ValueError):
        BioreactorForecaster(SCHEMA, strategy="nope")
    with pytest.raises(ValueError):
        BioreactorForecaster(SCHEMA, known_cols=["not_a_col"])
    with pytest.raises(ValueError):
        BioreactorForecaster(SCHEMA, feature_subsets={"titer": ["bogus"]})
    with pytest.raises(ValueError):
        BioreactorForecaster(SCHEMA, feature_subsets={"titer": ["titer"]}, separate_models=False)
