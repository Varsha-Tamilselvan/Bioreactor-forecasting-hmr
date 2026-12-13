"""STEP 2 - honest evaluation + final model on YOUR csv.

    python scripts/run_csv.py --csv runs.csv --batch-col batch_id --time-col run_hours \
        --features temperature ph ammonia lactate --targets mab_titer viability \
        --bin-width 24 --leading-fill mab_titer=0 --indicators mab_titer \
        --phase-mode column --phase-col planned_hours \
        --strategy direct --horizon 3 --jobs 4 --out outputs

What it does (all splits are by whole batches, preprocessing is refit in every fold):
  1. prints a data diagnosis;
  2. HMR, full recipe INSIDE each outer CV fold:
       a. feature selection per target  (paper Sec. 3.2: nested CV, theta re-tuned for every feature-set
          size, final set = features chosen in >= 3 of 5 outer folds)
       b. grid search of theta / lambda / ridge with those features (paper Sec. 3.3)
       c. fit an HMR ensemble
     compared with persistence, ridge and extra-trees baselines;
  3. writes cv_metrics.csv, cv_metrics_by_target_seen.csv, cv_predictions_*.csv;
  4. fits the same recipe on ALL batches -> model.pkl, selected_features.json, tuning_grid.csv.

--fast uses 3 folds and small grids (minutes instead of tens of minutes).
"""
import argparse
import json
import os
import sys
import time

import pandas as pd

from _cli import add_schema_args, schema_from_args
from hmr_forecast import BioreactorForecaster, cross_validate, fit_pipeline, pipeline_cross_validate, summarize
from hmr_forecast.diagnostics import diagnose, format_diagnosis


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_schema_args(ap)
    r = ap.add_argument_group("forecasting / evaluation")
    r.add_argument("--strategy", choices=["direct", "recursive"], default="direct")
    r.add_argument("--horizon", type=int, default=3, help="steps ahead (rows after binning, e.g. days)")
    r.add_argument("--known", nargs="*", default=[], help="planned columns known in advance (recursive only)")
    r.add_argument("--bounds", default="{}", help='JSON, e.g. \'{"viability": [0, 100], "mab_titer": [0, null]}\'')
    r.add_argument("--cv-folds", type=int, default=5, help="outer folds of the final evaluation")
    r.add_argument("--select-outer", type=int, default=5)
    r.add_argument("--select-inner", type=int, default=5)
    r.add_argument("--tune-folds", type=int, default=3)
    r.add_argument("--no-select", action="store_true", help="skip feature selection (use all features)")
    r.add_argument("--members", type=int, default=10, help="ensemble size of the final model")
    r.add_argument("--fast", action="store_true")
    r.add_argument("--skip-cv", action="store_true", help="only fit the final model")
    r.add_argument("--jobs", type=int, default=1)
    r.add_argument("--out", default="outputs")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    df = pd.read_csv(a.csv)
    schema = schema_from_args(a, df)
    print(format_diagnosis(diagnose(df, schema)))
    print(f"\nschema: bin_width={schema.bin_width} phase={schema.phase_mode} indicators={schema.indicator_cols} "
          f"leading_fill={schema.leading_fill_map}")
    n = df[a.batch_col].nunique()
    if n < 2 * a.cv_folds:
        sys.exit(f"Only {n} batches: too few for {a.cv_folds}-fold CV. Lower --cv-folds.")

    kw = dict(strategy=a.strategy, max_horizon=a.horizon, select_features=not a.no_select,
              outer_splits=a.select_outer, inner_splits=a.select_inner, tune_splits=a.tune_folds,
              n_members=a.members, known_cols=a.known, n_jobs=a.jobs,
              bounds={k: tuple(v) for k, v in json.loads(a.bounds).items()})
    cv_folds = a.cv_folds
    if a.fast:
        cv_folds = min(cv_folds, 3)
        kw.update(outer_splits=3, inner_splits=3, theta_grid=(0.1, 0.3, 0.5, 0.7),
                  grid={"theta": [0.1, 0.3, 0.5], "lam": [1.0, 3.0], "ridge": [0.1]})

    if not a.skip_cv:
        t0 = time.time()
        print(f"\n[1/2] HMR full recipe inside {cv_folds} outer folds ...")
        preds = {}
        preds["HMR (select+tune)"], reports = pipeline_cross_validate(df, schema, cv_folds=cv_folds, **kw)
        print(f"      done in {time.time() - t0:.0f}s. Per outer fold:")
        for rep in reports:
            print(f"      fold {rep['fold']}: params={rep['best_params']}")
            for t, f in rep["selected_features"].items():
                print(f"        {t}: {len(f)} features: {', '.join(f)}")
        print("[2/2] baselines (all features, no selection) ...")
        for name, model in [("persistence", "persistence"), ("ridge", "ridge"), ("extra_trees", "extra_trees")]:
            preds[name] = cross_validate(
                df, a.batch_col,
                lambda m=model: BioreactorForecaster(schema, a.horizon, a.strategy, model=m, known_cols=a.known,
                                                     bounds=kw["bounds"]),
                cv_folds, max_horizon=a.horizon)
        tabs, tabs_seen = [], []
        for name, p in preds.items():
            p.assign(model=name).to_csv(os.path.join(a.out, f"cv_predictions_{name.split()[0]}.csv"), index=False)
            tabs.append(summarize(p).assign(model=name))
            tabs_seen.append(summarize(p, by=("target", "horizon", "target_seen")).assign(model=name))
        res, res_seen = pd.concat(tabs), pd.concat(tabs_seen)
        res.to_csv(os.path.join(a.out, "cv_metrics.csv"), index=False)
        res_seen.to_csv(os.path.join(a.out, "cv_metrics_by_target_seen.csv"), index=False)
        pd.set_option("display.width", 150)
        print("\nOut-of-fold RMSE (original units; lower is better):")
        print(res.pivot_table(index=["target", "horizon"], columns="model", values="rmse").round(4).to_string())
        h = res[res.model == "HMR (select+tune)"]
        print("\nHMR skill vs persistence (1 = perfect, 0 = no better than 'same as last reading'):")
        print(h[["target", "horizon", "rmse", "skill", "n"]].round(3).to_string(index=False))
        print("\nHMR error split by whether the target had been measured yet at the forecast origin")
        print("(target_seen=False is the blank early phase, e.g. titer before its first assay):")
        print(res_seen[res_seen.model == "HMR (select+tune)"][["target", "horizon", "target_seen", "rmse", "n"]]
              .round(4).to_string(index=False))
        if schema.phase_mode == "observed_max":
            print("\nWARNING: phase_mode=observed_max uses each batch's end time: these numbers are optimistic.")

    print("\nFitting the final model on all batches (select -> tune -> ensemble) ...")
    final, rep = fit_pipeline(df, schema, random_state=0, **kw)
    final.save(os.path.join(a.out, "model.pkl"))
    with open(os.path.join(a.out, "selected_features.json"), "w") as fh:
        json.dump({"selected_features": rep["selected_features"],
                   "best_params": {k: float(v) for k, v in rep["best_params"].items()}}, fh, indent=2)
    rep["grid"].to_csv(os.path.join(a.out, "tuning_grid.csv"), index=False)
    print(f"best params {rep['best_params']}\nselected features: {rep['selected_features']}")
    print("training rows actually used per model, by position of the origin in the batch:")
    print(final.training_coverage().to_string())
    print(f"\nSaved model.pkl, selected_features.json, tuning_grid.csv in '{a.out}/'")


if __name__ == "__main__":
    main()
