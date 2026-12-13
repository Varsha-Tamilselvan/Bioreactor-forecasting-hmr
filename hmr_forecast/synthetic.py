"""Synthetic fed-batch CHO-like runs for demos and tests (NOT real data).

Daily samples, 5-13 rows per batch (mean ~8). Includes batch-to-batch variability,
a planned temperature shift, unrecorded bolus glucose feeds (jumps), measurement
noise and missing values. Columns:
    batch_id, day, temperature, ph, glucose, lactate, vcd, viability, titer, seed_vcd
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_bioreactor(n_batches: int = 120, seed: int = 0, min_len: int = 5, max_len: int = 13,
                              mean_len: float = 8.0, missing_rate: float = 0.03) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_batches):
        L = int(np.clip(rng.poisson(mean_len - min_len) + min_len, min_len, max_len))
        mu_max = rng.normal(0.95, 0.12)
        qp0 = rng.normal(0.022, 0.004)
        shift_day = int(rng.integers(3, 6))
        t_shift = rng.choice([31.0, 33.0, 34.0])
        seed_vcd = float(np.clip(rng.normal(0.5, 0.1), 0.25, 0.9))
        X, Xd, glc, lac, P = seed_vcd, 0.0, rng.normal(6.0, 0.4), 0.3, 0.0
        for day in range(L):
            temp = 37.0 if day < shift_day else t_shift
            viab = 100.0 * X / (X + Xd + 1e-9)
            ph = 7.05 - 0.05 * (lac - 1.0) + rng.normal(0, 0.015)
            obs = {"batch_id": f"B{b:03d}", "day": float(day), "temperature": temp, "ph": ph,
                   "glucose": glc, "lactate": lac, "vcd": X, "viability": viab, "titer": P,
                   "seed_vcd": seed_vcd}
            rows.append(obs)
            # integrate one day with 10 sub-steps
            for _ in range(10):
                dt = 0.1
                tf = 1.0 if temp >= 36 else 0.65
                mu = mu_max * glc / (0.5 + glc) / (1.0 + lac / 4.0) * tf
                kd = 0.03 + 0.05 * (lac / 6.0) ** 2 + 0.004 * day
                cons = 0.22 * X * (0.25 + mu / mu_max)
                dX, dXd = (mu - kd) * X, kd * X
                glc = max(glc - cons * dt, 0.0)
                lac = max(lac + (0.55 * cons if glc > 1.0 else -0.25 * lac * X / 10.0) * dt, 0.0)
                P += qp0 * (1.0 + 0.6 * (temp < 35)) * X * (viab / 100.0) * dt
                X += dX * dt
                Xd += dXd * dt
            if day >= 2 and glc < 3.0:                       # unrecorded bolus feed
                glc += rng.normal(4.0, 0.7)

    df = pd.DataFrame(rows)
    for c, rel in [("glucose", 0.03), ("lactate", 0.04), ("vcd", 0.04), ("titer", 0.03)]:
        df[c] = df[c] * (1.0 + rng.normal(0, rel, len(df)))
    df["viability"] = np.clip(df["viability"] + rng.normal(0, 0.6, len(df)), 0.0, 100.0)
    df["temperature"] = df["temperature"] + rng.normal(0, 0.05, len(df))
    for c in ["ph", "glucose", "lactate", "vcd", "viability", "titer"]:
        df.loc[rng.random(len(df)) < missing_rate, c] = np.nan
    return df


def make_realistic_bioreactor(n_batches: int = 100, seed: int = 0, assay_start=(5, 8),
                              double_obs_rate: float = 0.12) -> pd.DataFrame:
    """Synthetic data shaped like a real export (NOT real data):

    * 8-14 daily steps per batch; `run_time` in days with decimals (0.1, 1.1, 2.3, ...),
      `run_hours` = run_time * 24 (perfectly collinear: use only one as a feature);
    * some days have two observations;
    * `mab_titer` is blank until a per-batch first assay day (default 5-8);
    * `planned_hours`: planned total run length per batch (for Schema(phase_mode="column")).
    Columns: batch_id, run_time, run_hours, temperature, ph, ammonia, lactate, mab_titer,
             viability, planned_hours
    """
    rng = np.random.default_rng(seed + 1000)
    base = make_synthetic_bioreactor(n_batches, seed=seed, min_len=8, max_len=14, mean_len=10.5,
                                     missing_rate=0.02)
    rows = []
    for bid, g in base.groupby("batch_id", sort=False):
        g = g.reset_index(drop=True)
        L = len(g)
        start = int(rng.integers(assay_start[0], assay_start[1] + 1))
        slope = 0.17 * (1 + 0.15 * rng.normal())
        for i, r in g.iterrows():
            day = int(r["day"])
            t = day + float(rng.uniform(0.02, 0.45))
            rec = {"batch_id": bid, "run_time": t, "temperature": r["temperature"], "ph": r["ph"],
                   "lactate": r["lactate"], "viability": r["viability"], "mab_titer": r["titer"],
                   "ammonia": 0.6 + slope * day + 0.08 * (r["lactate"] if np.isfinite(r["lactate"]) else 1.0)
                              + rng.normal(0, 0.03),
                   "planned_hours": 24.0 * L}
            rows.append(rec)
            if day >= 1 and rng.random() < double_obs_rate:          # second reading the same day
                r2 = dict(rec)
                r2["run_time"] = min(t + float(rng.uniform(0.2, 0.5)), day + 0.99)
                r2["viability"] = float(np.clip(rec["viability"] + rng.normal(0, 0.4), 0, 100))
                r2["ph"] = rec["ph"] + rng.normal(0, 0.01)
                r2["temperature"] = rec["temperature"] + rng.normal(0, 0.05)
                r2["ammonia"] = rec["ammonia"] + rng.normal(0, 0.03)
                r2["mab_titer"] = rec["mab_titer"] * (1 + rng.normal(0, 0.01))
                rows.append(r2)
        df_b = pd.DataFrame([x for x in rows if x["batch_id"] == bid])
        mask = (np.floor(df_b["run_time"]) < start).to_numpy()
        idx = df_b.index[mask] + (len(rows) - len(df_b))
        for ix in idx:
            rows[ix]["mab_titer"] = np.nan                            # assay not started yet
    out = pd.DataFrame(rows)
    out["run_hours"] = out["run_time"] * 24.0
    return out[["batch_id", "run_time", "run_hours", "temperature", "ph", "ammonia", "lactate",
                "mab_titer", "viability", "planned_hours"]].sort_values(["batch_id", "run_time"]).reset_index(drop=True)
