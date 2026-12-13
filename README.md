# hmr_forecast — Hyperbox Mixture Regression for bioreactor timestep forecasting

Forecast the next timesteps of targets (mAb titer, viability, …) from short, variable-length batch
records (8–14 days) with several process inputs (temperature, pH, ammonia, lactate, …).

Based on: Nik-Khorasani, Khuat & Gabrys (2025), *Hyperbox Mixture Regression for process performance
prediction in antibody production*, Digital Chemical Engineering 14, 100221.

## How to run it (step by step)

**0. Install** (Python ≥ 3.9)
```bash
git clone https://github.com/Varsha-Tamilselvan/Bioreactor-forecasting-hmr.git && cd Bioreactor-forecasting-hmr
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                                                 # run the tests
```

**1. Prepare your CSV** — long format, one row per observation, a batch id column, one numeric time column.
Use ONE of run time / run hours as the time column (they are the same clock; keeping both as features is
redundant and triggers a warning). Blank cells = missing.
```
batch_id,run_hours,temperature,ph,ammonia,lactate,mab_titer,viability,planned_hours
B001,2.4,37.0,7.05,0.7,0.3,,99.6,240
B001,25.3,37.0,7.02,0.9,0.4,,98.0,240
...
```
(see `outputs/demo_runs.csv` after step 2 for a full example)

**2. Try the demo first** (synthetic data; writes the example CSV):
```bash
python scripts/run_demo.py --jobs 4 --fast
```

**3. Inspect your data** — batch lengths, merged double readings, when each variable is first measured, redundant columns:
```bash
python scripts/inspect_data.py --csv runs.csv --batch-col batch_id --time-col run_hours \
    --features temperature ph ammonia lactate --targets mab_titer viability --bin-width 24
```

**4. Evaluate and train** — full recipe inside cross-validation, compared with baselines, then a final model:
```bash
python scripts/run_csv.py --csv runs.csv --batch-col batch_id --time-col run_hours \
    --features temperature ph ammonia lactate --targets mab_titer viability \
    --bin-width 24 --leading-fill mab_titer=0 --indicators mab_titer \
    --horizon 3 --jobs 4 --out outputs --fast          # drop --fast for the full paper-size search
```
Add `--phase-mode column --phase-col planned_hours` to test the normalised-time feature (read the caveat below).
If time is in days use `--time-col run_time --bin-width 1`. Column names with spaces must be quoted or renamed.

**5. Forecast a running batch**
```python
from hmr_forecast import BioreactorForecaster
fc = BioreactorForecaster.load("outputs/model.pkl")        # only load files you created (pickle)
fc.forecast(history_df_of_running_batch, steps=3)           # next 3 days, with ensemble std
```
Outputs: `cv_metrics.csv` (RMSE/MAE/R²/skill by target & horizon), `cv_metrics_by_target_seen.csv`,
`cv_predictions_*.csv`, `model.pkl`, `selected_features.json`, `tuning_grid.csv`.

## How data issues are handled

| Issue | Handling |
|---|---|
| Two observations on one day, irregular decimals (0.1, 1.1, 2.3, 4.3) | `bin_width` (1 for days, 24 for hours): readings in one bin are merged (last *measured* value of each column) and every batch is put on a regular grid, one row per day; a day with no reading becomes an unobserved row. Horizon *h* then means *h days*. |
| 8–14 day batches | Batches of any length are fine; each batch of T steps yields T−h training rows for horizon h. |
| mAb titer blank until day 5–8 | **Not dropped as an input.** Before its first assay the titer takes `leading_fill` (use `0` for titer; the old default was the training median, which looked like a real mid-run value) and gets `mab_titer__seen` (measured yet?) and `mab_titer__age` (steps since last reading) features, so the model can tell "not measured" from a real value. Labels are never imputed: a model only trains on rows whose target at t+h was truly measured. `fc.training_coverage()` shows exactly how many rows each model uses per origin day. |
| Early-phase error | `cv_metrics_by_target_seen.csv` reports error separately for "target not yet measured at the forecast origin" vs "measured". Expect it to be worse early: for h=1 the earliest origins have **no label** to learn from, which no method can fix; longer horizons (h=3) do reach back to earlier origins, and the seen/age features let the model switch behaviour. |
| Run time **and** run hours | Perfectly collinear (|r|=0.9986 here): keep one. A warning is raised if both are used. |
| Other missing values | Causal forward fill within the batch (never uses later readings). `impute="interpolate"` exists but leaks the future. |

### Normalised time ("phase = hours / total run hours") — read before using
Normalised time makes batches of different lengths comparable, and it is useful for aligning and plotting
finished batches. For **forecasting a running batch** it has a catch: the total run length is not known until
the batch ends, and if it is chosen *because* of how the batch went (e.g. harvested early when viability
dropped), then `t/T` secretly tells the model the outcome. Two modes:
* `phase_mode="column"` (`phase_col` = planned total run hours per batch, same unit as the time column):
  legitimate **only if the plan is fixed in advance**. Works for live forecasting.
* `phase_mode="observed_max"` (T taken from the data): fine for retrospective analysis, **optimistic** in
  evaluation, and `forecast()` refuses it for a running batch. A warning is printed.

The raw time stays as a feature unless `include_time=False` (`--no-time-feature`). Decide with data: run step 4
twice (with and without `--phase-mode`) into different `--out` folders and compare `cv_metrics.csv`; keep phase
only if it helps *and* the planned length is genuinely known in advance. (The synthetic demo cannot answer
this: its lengths are independent of the dynamics.)

## Feature selection and tuning
The paper (Sec. 3.2–3.3) does, per target: outer 5-fold CV for feature selection; inside it, an inner 5-fold CV
tuning θ ∈ 0.1…0.7 **for every feature-set size**; features ranked by |correlation| with the target on the
training part; k with the lowest outer-validation RMSE kept per fold; final features = those chosen in **≥ 3 of 5**
folds; then a grid search with the selected features.

* `select_features_paper` implements exactly that (batch-grouped folds, θ re-tuned per k, ≥ ⌈0.6·folds⌉ consensus,
  target's own column always kept, ranking on the training part only).
* `fit_pipeline` runs select → grid-search (θ, λ, ridge) → ensemble fit; `pipeline_cross_validate` runs all of it
  **inside every outer fold**, so the score is not biased by selecting/tuning on the batches being scored.
* Differences from the paper that remain: λ and the ridge penalty are also tuned (the paper fixes λ=1; it matters,
  see below); correlation ranking is on the level y(t+h) as in the paper (`rank_on="delta"` available); features
  include differences, time/phase and seen/age indicators, not only raw variables.
* Cost: ≈ folds × K × |θ grid| × inner folds model fits per target — use `--jobs`, or `--fast` while exploring.

## Architecture → code
```
hmr_forecast/
  hyperbox.py    HMR (paper Eq. 1-16) + HMREnsemble              sklearn-compatible
  data.py        Schema, binning, leading fill, indicators, phase, windowing, batch-grouped k-fold
  forecaster.py  BioreactorForecaster: direct & recursive multi-step forecasting, coverage report
  selection.py   select_features_paper (paper procedure) + select_features (quick variant)
  pipeline.py    fit_pipeline / pipeline_cross_validate (select -> tune -> fit, nested)
  evaluation.py  grouped CV, grid search, nested CV, holdout split
  diagnostics.py inspect your raw table
  models.py      hmr, hmr_ensemble, ridge, extra_trees, persistence
  metrics.py     RMSE/MAE/R², persistence skill score
  synthetic.py   simulated batches (demo/tests only; NOT real data)
scripts/  inspect_data.py  run_csv.py  run_demo.py          tests/ (54 tests)
```
| Paper | Code |
|---|---|
| Layer 1 hyperbox membership, Eq. 1–2 | `hyperbox_membership` |
| Layer 2 normalisation, Eq. 3 | `_normalized_membership` |
| Layer 3 local linear models, Eq. 4 | `coef_` |
| Layer 4 weighted sum, Eq. 5 | `predict` |
| Min-max clustering, top-K winners, 60 %-of-dimensions θ rule, Eq. 6–8 | `_learn_hyperboxes` |
| Least squares, Eq. 9–16 | `_design`, `_solve` |
| Next-day / two-day models (Sec. 3.4) | `strategy="direct"` / `"recursive"` |
| If-then rules per hyperbox | `rules()`, `explain()` |

Deviations for small data: ridge least squares; samples already inside a box are absorbed; nearest-box fallback
when all memberships are 0; inputs clipped to [-0.5, 1.5] after min-max scaling; order shuffling + ensemble.

## Forecasting design
* **direct**: one model per horizon h=1..H on the state at t. No error build-up, no future inputs.
* **recursive**: one one-step model of the whole state, rolled forward; supports `known_cols` (planned setpoints).
  In the roll-out phase is recomputed each step and predicted values count as fresh readings.
* Targets are modelled as deltas `y(t+h) − y(t)` by default; models are per target (`separate_models=True`) so a
  sparse target only drops its own unlabeled rows.

## Practical notes and limitations
* **Tune `lam`**: with the paper's λ=1 memberships overlap so much the mixture is nearly global (toy test: RMSE 0.27 vs
  0.03 at λ=2–5). It is in the default grid.
* **Not validated on real bioreactor data.** On the synthetic data HMR is competitive with, but not consistently better
  than, ridge and extra-trees (the paper compared against ANFIS/FNN, not these). Always read the baseline columns.
* Ensemble spread (`y_std`) is a model-variance signal, not a calibrated interval.
* Binning with `last` means a day's forecast origin is that day's last reading. Horizons are rows (days) after binning.
* `save/load` uses pickle: only load files you created.
