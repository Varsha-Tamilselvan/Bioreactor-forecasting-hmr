import os
import sys

import numpy as np
import pandas as pd
import pytest

from hmr_forecast import (Schema, fit_pipeline, make_realistic_bioreactor, pipeline_cross_validate,
                          select_features_paper)
from hmr_forecast.diagnostics import diagnose, format_diagnosis, suggest_indicator_cols

SCHEMA = Schema("batch_id", "run_hours", ("temperature", "ph", "ammonia", "lactate"),
                ("mab_titer", "viability"), bin_width=24.0, phase_mode="column", phase_col="planned_hours",
                leading_fill={"mab_titer": 0.0}, indicator_cols=("mab_titer",))


@pytest.fixture(scope="module")
def df():
    return make_realistic_bioreactor(45, seed=5)


def test_paper_selection_structure(df):
    thetas = (0.2, 0.6)
    r = select_features_paper(df, SCHEMA, "viability", outer_splits=3, inner_splits=2, theta_grid=thetas,
                              max_features=6, seed=0)
    assert r.min_folds == 2                                          # ceil(0.6 * 3)
    assert r.selected[0] == "viability"                              # target kept as anchor, listed first
    assert len(r.curves) == 3 * 6                                    # every outer fold evaluates k = 1..6
    assert set(r.curves["param_theta"]) <= set(thetas)               # theta chosen from the inner-CV grid
    assert (r.per_fold["k_best"].between(1, 6)).all() and r.votes.max() <= 3
    keep = set(r.votes[r.votes >= r.min_folds].index) | {"viability"}
    assert set(r.selected) == keep                                   # >= min_folds-of-outer-folds rule
    again = select_features_paper(df, SCHEMA, "viability", outer_splits=3, inner_splits=2, theta_grid=thetas,
                                  max_features=6, seed=0)
    assert again.selected == r.selected                              # deterministic


def test_paper_selection_validates_inputs(df):
    with pytest.raises(ValueError):
        select_features_paper(df, SCHEMA, "viability", always_include=["nope"], outer_splits=3, inner_splits=2)
    with pytest.raises(ValueError):
        select_features_paper(df, SCHEMA, "viability", rank_on="x")


def test_fit_pipeline_applies_selection_and_tuning(df):
    fc, rep = fit_pipeline(df, SCHEMA, max_horizon=2, outer_splits=3, inner_splits=2, tune_splits=2,
                           theta_grid=(0.2, 0.5), grid={"theta": [0.2, 0.5], "lam": [2.0], "ridge": [0.1]},
                           n_members=3)
    assert set(fc.feature_subsets) == {"mab_titer", "viability"} == set(rep["selected_features"])
    assert rep["best_params"]["theta"] in (0.2, 0.5) and len(rep["grid"]) == 2
    n_feats = {f.out_idx[0]: len(f.feat_idx) for f in fc.models_[1]}
    assert n_feats[0] == len(rep["selected_features"]["mab_titer"])
    f = fc.forecast(df[df.batch_id == "B001"].iloc[:6], steps=2)
    assert np.isfinite(f[["mab_titer", "viability"]].to_numpy()).all()


def test_pipeline_cv_scores_each_batch_once_and_reports_per_fold(df):
    preds, reps = pipeline_cross_validate(
        df, SCHEMA, cv_folds=3, max_horizon=2, outer_splits=3, inner_splits=2, tune_splits=2,
        theta_grid=(0.3,), grid={"theta": [0.3], "lam": [2.0], "ridge": [0.1]}, n_members=2)
    assert preds.groupby("batch_id")["fold"].nunique().max() == 1
    assert len(reps) == 3 and all("mab_titer" in r["selected_features"] for r in reps)
    assert preds.y_pred.notna().all()


def test_diagnose_flags_real_world_issues(df):
    s = Schema("batch_id", "run_hours", ("temperature", "ph", "ammonia", "lactate", "run_time"),
               ("mab_titer", "viability"), bin_width=24.0)
    r = diagnose(df, s)
    assert r["extra_readings_merged"] > 0 and r["suggested_indicator_cols"] == ["mab_titer"]
    assert any({a, b} == {"run_hours", "run_time"} for a, b, _ in r["collinear_pairs"])
    assert r["columns"].loc["mab_titer", "batches_blank_at_start_%"] == 100.0
    assert 4 * 24 <= r["columns"].loc["mab_titer", "first_measured_min"] and \
        r["columns"].loc["mab_titer", "first_measured_max"] <= 9 * 24
    assert "REDUNDANT" in format_diagnosis(r)
    assert suggest_indicator_cols(df, s) == ["mab_titer"]


def test_cli_end_to_end_smoke(df, tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import run_csv
    path = tmp_path / "runs.csv"
    df.to_csv(path, index=False)
    out = tmp_path / "out"
    run_csv.main(["--csv", str(path), "--batch-col", "batch_id", "--time-col", "run_hours",
                  "--features", "temperature", "ph", "ammonia", "lactate", "--targets", "mab_titer", "viability",
                  "--bin-width", "24", "--leading-fill", "mab_titer=0", "--indicators", "auto",
                  "--phase-mode", "column", "--phase-col", "planned_hours", "--horizon", "2",
                  "--fast", "--skip-cv", "--members", "2", "--out", str(out)])
    assert (out / "model.pkl").exists() and (out / "selected_features.json").exists()
    from hmr_forecast import BioreactorForecaster
    fc = BioreactorForecaster.load(str(out / "model.pkl"))
    assert fc.schema.indicator_cols == ("mab_titer",) and fc.schema.leading_fill_map == {"mab_titer": 0.0}
