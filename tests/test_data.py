import numpy as np
import pandas as pd
import pytest

from hmr_forecast import BatchPreprocessor, Schema, kfold_batches, make_supervised
from hmr_forecast.data import OBS_PREFIX

SCHEMA = Schema("batch", "day", ("glucose", "ph"), ("titer",))


def frame():
    return pd.DataFrame({
        "batch": ["a"] * 4 + ["b"] * 3,
        "day": [0, 1, 2, 3, 0, 1, 2],
        "glucose": [5.0, np.nan, np.nan, 2.0, 6.0, 5.0, 4.0],
        "ph": [7.0, 7.1, 7.2, 7.3, np.nan, 7.0, 7.0],
        "titer": [0.1, 0.2, np.nan, 0.4, 0.1, 0.2, 0.3],
    })


def test_imputation_is_causal():
    d = BatchPreprocessor(SCHEMA).fit(frame()).transform(frame())
    a = d[d.batch == "a"]
    assert a["glucose"].tolist() == [5.0, 5.0, 5.0, 2.0]          # forward fill, never uses the 2.0 from the future
    assert a["titer"].tolist()[2] == 0.2
    assert d.loc[(d.batch == "b") & (d.day == 0), "ph"].iloc[0] == pytest.approx(np.nanmedian(frame()["ph"]), abs=0.2)


def test_interpolate_option_is_noncausal():
    d = BatchPreprocessor(SCHEMA, impute="interpolate").fit(frame()).transform(frame())
    assert d[d.batch == "a"]["glucose"].iloc[1] != 5.0


def test_labels_are_never_imputed():
    d = BatchPreprocessor(SCHEMA).fit(frame()).transform(frame())
    S = make_supervised(d, SCHEMA, horizon=1)
    # batch a: titer observed at days 0,1,3; labels are for days 1,2,3 -> day 2 must be NaN
    assert np.isnan(S.Y[:, 0]).sum() == 1
    assert d[OBS_PREFIX + "titer"].sum() == 6


def test_supervised_shapes_and_batch_isolation():
    d = BatchPreprocessor(SCHEMA).fit(frame()).transform(frame())
    for h, expected in [(1, 3 + 2), (2, 2 + 1), (3, 1)]:
        S = make_supervised(d, SCHEMA, horizon=h)
        assert len(S.X) == expected and S.X.shape[1] == len(S.feature_names)
    S = make_supervised(d, SCHEMA, horizon=1)
    last_a = S.X[S.groups == "a"][-1]                    # origin day 2 of batch a -> never pairs with batch b
    assert last_a[S.feature_names.index("day")] == 2.0
    with pytest.raises(ValueError):
        make_supervised(d, SCHEMA, horizon=4)


def test_time_feature_and_diff_features():
    d = BatchPreprocessor(SCHEMA).fit(frame()).transform(frame())
    S = make_supervised(d, SCHEMA, horizon=1)
    names = S.feature_names
    first_a = S.X[S.groups == "a"][0]
    assert first_a[names.index("d_glucose")] == 0.0       # no previous step -> zero diff
    assert first_a[names.index("day")] == 0.0


def test_kfold_batches_are_disjoint_and_complete():
    ids = [f"b{i}" for i in range(23)]
    seen = []
    for tr, te in kfold_batches(ids, 5, seed=1):
        assert not set(tr) & set(te)
        assert len(tr) + len(te) == 23
        seen += list(te)
    assert sorted(seen) == sorted(ids)


def test_validation_errors():
    with pytest.raises(KeyError):
        BatchPreprocessor(SCHEMA).fit(frame().drop(columns="ph"))
    bad = frame().assign(ph=np.nan)
    with pytest.raises(ValueError):
        BatchPreprocessor(SCHEMA).fit(bad)
    with pytest.raises(ValueError):
        Schema("b", "t", ("x",), ())
