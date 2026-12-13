import numpy as np
import pandas as pd
import pytest

from hmr_forecast import (BatchPreprocessor, BioreactorForecaster, Schema, make_realistic_bioreactor,
                          summarize)
from hmr_forecast.data import OBS_PREFIX, feature_names


def small():
    # day:    0     1     1(2nd)  2     (3 missing)  4
    return pd.DataFrame({
        "b": ["A"] * 5,
        "t": [0.1, 1.1, 1.6, 2.3, 4.3],
        "ph": [7.0, 7.1, 7.9, 7.3, 7.5],
        "titer": [np.nan, np.nan, np.nan, 0.5, 0.9],
    })


# ------------------------------------------------------------------ binning
def test_two_observations_per_day_are_merged_and_grid_is_regular():
    s = Schema("b", "t", ("ph",), ("titer",), bin_width=1.0)
    d = BatchPreprocessor(s).fit(small()).transform(small())
    assert d["t"].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]                       # one row per day, day 3 inserted
    assert d["ph"].tolist() == [7.0, 7.9, 7.3, 7.3, 7.5]                      # day 1 keeps the LAST reading
    assert d[OBS_PREFIX + "ph"].tolist() == [True, True, True, False, True]   # inserted day is unobserved


def test_without_bin_width_duplicates_warn():
    df = small().assign(t=[0.0, 1.0, 1.0, 2.0, 3.0])
    with pytest.warns(UserWarning, match="bin_width"):
        BatchPreprocessor(Schema("b", "t", ("ph",), ("titer",))).fit(df)


# ------------------------------------------------------- structural blanks
def test_leading_fill_and_indicators_exact_values():
    s = Schema("b", "t", ("ph",), ("titer",), bin_width=1.0, leading_fill={"titer": 0.0},
               indicator_cols=("titer",))
    d = BatchPreprocessor(s).fit(small()).transform(small())
    assert d["titer"].tolist() == [0.0, 0.0, 0.5, 0.5, 0.9]       # start value 0, then last measured value
    assert d[OBS_PREFIX + "titer"].tolist() == [False, False, True, False, True]
    assert d["titer__seen"].tolist() == [0, 0, 1, 1, 1]
    assert d["titer__age"].tolist() == [0, 0, 0, 1, 0]            # day 3 is one step after the day-2 reading


def test_default_blank_fill_warns_and_uses_median():
    df = pd.concat([small().assign(b=f"b{i}") for i in range(5)], ignore_index=True)
    s = Schema("b", "t", ("ph",), ("titer",), bin_width=1.0)
    with pytest.warns(UserWarning, match="blank at the start"):
        pre = BatchPreprocessor(s).fit(df)
    assert pre.transform(df)["titer"].iloc[0] == pytest.approx(0.7)           # median of {0.5, 0.9}: misleading


def test_indicators_and_fill_are_causal():
    s = Schema("b", "t", ("ph",), ("titer",), bin_width=1.0, leading_fill={"titer": 0.0},
               indicator_cols=("titer",))
    pre = BatchPreprocessor(s).fit(small())
    a = pre.transform(small())
    tampered = small().copy()
    tampered.loc[3:, ["ph", "titer"]] = [[99.0, 99.0], [99.0, 99.0]]            # rewrite the future (day >= 2)
    b = pre.transform(tampered)
    cols = ["ph", "titer", "titer__seen", "titer__age"]
    assert a.loc[:1, cols].equals(b.loc[:1, cols])                              # days 0-1 unchanged


# ---------------------------------------------------------------- phase
def realistic_schema(**kw):
    base = dict(batch_col="batch_id", time_col="run_hours",
                feature_cols=("temperature", "ph", "ammonia", "lactate"),
                target_cols=("mab_titer", "viability"), bin_width=24.0,
                leading_fill={"mab_titer": 0.0}, indicator_cols=("mab_titer",))
    base.update(kw)
    return Schema(**base)


@pytest.fixture(scope="module")
def real():
    return make_realistic_bioreactor(50, seed=3)


def test_phase_column_mode_range(real):
    s = realistic_schema(phase_mode="column", phase_col="planned_hours")
    d = BatchPreprocessor(s).fit(real).transform(real)
    from hmr_forecast.data import iter_batches
    last = [b.extra[-1, 0] for b in iter_batches(d, s)]
    first = [b.extra[0, 0] for b in iter_batches(d, s)]
    assert max(first) == 0.0 and 0.85 <= min(last) and max(last) <= 1.0


def test_phase_observed_max_ends_at_one_and_warns_in_evaluation(real):
    s = realistic_schema(phase_mode="observed_max")
    d = BatchPreprocessor(s).fit(real).transform(real)
    from hmr_forecast.data import iter_batches
    assert all(b.extra[-1, 0] == pytest.approx(1.0) for b in iter_batches(d, s))
    fc = BioreactorForecaster(s, 2, model_params={"theta": 0.3}).fit(real)
    with pytest.warns(UserWarning, match="optimistic"):
        fc.predict_frame(real[real.batch_id == "B000"])
    with pytest.raises(ValueError, match="running batch"):
        fc.forecast(real[real.batch_id == "B000"].iloc[:5], 2)


def test_phase_unit_mismatch_warns(real):
    s = realistic_schema(time_col="run_time", bin_width=1.0, phase_mode="column", phase_col="planned_hours")
    with pytest.warns(UserWarning, match="same unit"):
        BatchPreprocessor(s).fit(real)


def test_collinear_time_columns_warn(real):
    s = realistic_schema(feature_cols=("temperature", "ph", "ammonia", "lactate", "run_time"))
    with pytest.warns(UserWarning, match="almost perfectly correlated"):
        BatchPreprocessor(s).fit(real)


def test_feature_names_follow_schema():
    s = realistic_schema(phase_mode="column", phase_col="planned_hours")
    n = feature_names(s)
    assert n[-3:] == ["phase", "mab_titer__seen", "mab_titer__age"] and "run_hours" in n
    assert "run_hours" not in feature_names(realistic_schema(include_time=False, phase_mode="column",
                                                             phase_col="planned_hours"))


def test_schema_validation():
    with pytest.raises(ValueError):
        Schema("b", "t", ("x",), ("y",), phase_mode="column")                      # needs phase_col
    with pytest.raises(ValueError):
        Schema("b", "t", ("x",), ("y",), indicator_cols=("nope",))
    with pytest.raises(ValueError):
        Schema("b", "t", ("x",), ("y",), leading_fill={"y": "mean"})
    with pytest.raises(ValueError):
        Schema("b", "t", ("x",), ("y",), bin_width=0)


# ------------------------------------------- the early-phase titer problem
@pytest.fixture(scope="module")
def fitted(real):
    s = realistic_schema(phase_mode="column", phase_col="planned_hours")
    fc = BioreactorForecaster(s, 3, model="hmr", model_params={"theta": 0.3, "lam": 2.0, "ridge": 0.1},
                              bounds={"viability": (0, 100), "mab_titer": (0, None)}).fit(real)
    return s, fc


def test_early_rows_are_kept_for_other_targets_and_longer_horizons(fitted):
    _, fc = fitted
    cov = fc.training_coverage()
    titer1, titer3 = cov.loc[("mab_titer", 1)], cov.loc[("mab_titer", 3)]
    viab1 = cov.loc[("viability", 1)]
    assert viab1.loc[0] > 0                                       # viability still learns from the very first day
    assert titer1.loc[[0, 1, 2]].sum() == 0                       # no label exists that early for h=1 ...
    assert titer3.loc[2:4].sum() > titer1.loc[2:4].sum()          # ... but h=3 reaches back to earlier origins


def test_predictions_cover_unmeasured_phase_and_are_split_by_target_seen(fitted, real):
    _, fc = fitted
    p = fc.predict_frame(real)
    assert np.isfinite(p.y_pred).all()
    assert {"origin_phase", "target_seen"} <= set(p.columns)
    t = p[p.target == "mab_titer"]
    assert (~t.target_seen).any() and t.target_seen.any()
    tab = summarize(p, by=("target", "horizon", "target_seen"))
    assert set(tab.target_seen) == {False, True}


def test_direct_forecast_ignores_future_with_binning_phase_and_indicators(fitted, real):
    _, fc = fitted
    b = real[real.batch_id == "B004"].reset_index(drop=True)
    o = 4                                                          # origin = day-4 bin
    base = fc.predict_frame(b)
    tampered = b.copy()
    later = tampered.run_hours >= 24.0 * (o + 1)
    tampered.loc[later, ["temperature", "ph", "ammonia", "lactate", "mab_titer", "viability"]] = 999.0
    alt = fc.predict_frame(tampered)
    sel = lambda f: f[f.origin_idx <= o].sort_values(["target", "horizon", "origin_idx"]).y_pred.to_numpy()
    assert np.allclose(sel(base), sel(alt))


def test_recursive_rollout_with_phase_and_indicators(real):
    s = realistic_schema(phase_mode="column", phase_col="planned_hours")
    fc = BioreactorForecaster(s, 4, strategy="recursive", model_params={"theta": 0.3, "lam": 2.0},
                              known_cols=["temperature"]).fit(real)
    hist = real[real.batch_id == "B002"]
    hist = hist[hist.run_hours < 24 * 4]                           # 4 days of history, titer not yet assayed
    f = fc.forecast(hist, steps=4, future=pd.DataFrame({"temperature": [33.0] * 4}))
    assert len(f) == 4 and np.isfinite(f[["mab_titer", "viability"]].to_numpy()).all()
    assert f.time.iloc[0] == 24.0 * 4                              # grid time continues in the user's units
