"""Look at your raw table before modelling: lengths, blanks, double readings, collinear columns."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .data import Schema


def _num(df: pd.DataFrame, schema: Schema) -> pd.DataFrame:
    d = df.copy()
    for c in [schema.time_col, *schema.dynamic_cols]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.dropna(subset=[schema.batch_col, schema.time_col]).sort_values([schema.batch_col, schema.time_col])


def suggest_indicator_cols(df: pd.DataFrame, schema: Schema, min_missing: float = 0.05) -> List[str]:
    """Dynamic columns blank in at least `min_missing` of raw rows (candidates for `indicator_cols`)."""
    d = _num(df, schema)
    frac = d[list(schema.dynamic_cols)].isna().mean()
    return [c for c in schema.dynamic_cols if frac[c] >= min_missing]


def diagnose(df: pd.DataFrame, schema: Schema) -> Dict[str, object]:
    s = schema
    d = _num(df, s)
    dyn = list(s.dynamic_cols)
    g = d.groupby(s.batch_col, sort=False)
    out: Dict[str, object] = {"n_batches": g.ngroups, "n_rows": len(d)}
    out["rows_per_batch"] = g.size().describe()[["min", "mean", "max"]]
    if s.bin_width:
        bins = np.floor(d[s.time_col] / s.bin_width + 1e-9).astype(int)
        d = d.assign(_bin=bins)
        gb = d.groupby(s.batch_col, sort=False)["_bin"]
        out["steps_per_batch_after_binning"] = (gb.max() - gb.min() + 1).describe()[["min", "mean", "max"]]
        out["extra_readings_merged"] = int(len(d) - gb.nunique().sum())
        out["empty_steps_inserted"] = int((gb.max() - gb.min() + 1 - gb.nunique()).sum())
    miss = d[dyn].isna().mean().mul(100).round(1).rename("missing_%")
    first = {c: g.apply(lambda x: x.loc[x[c].notna(), s.time_col].min() if x[c].notna().any() else np.nan)
             for c in dyn}
    first_df = pd.DataFrame(first)
    t0 = g[s.time_col].min()
    rel = first_df.sub(t0, axis=0)
    tab = pd.DataFrame({
        "missing_%": miss,
        "batches_blank_at_start_%": [((first_df[c] > t0 + 1e-9) | first_df[c].isna()).mean() * 100 for c in dyn],
        "never_measured_in_%_batches": [first_df[c].isna().mean() * 100 for c in dyn],
        "first_measured_min": [rel[c].min() for c in dyn],
        "first_measured_median": [rel[c].median() for c in dyn],
        "first_measured_max": [rel[c].max() for c in dyn],
    }, index=dyn).round(2)
    out["columns"] = tab
    cols = [s.time_col] + dyn
    cm = d[cols].corr().abs()
    out["collinear_pairs"] = [(a, b, round(float(cm.loc[a, b]), 4)) for i, a in enumerate(cols)
                              for b in cols[i + 1:] if cm.loc[a, b] > 0.995]
    out["suggested_indicator_cols"] = suggest_indicator_cols(df, s)
    return out


def format_diagnosis(r: Dict[str, object]) -> str:
    L = [f"{r['n_batches']} batches, {r['n_rows']} rows",
         "rows per batch      : " + ", ".join(f"{k}={v:.1f}" for k, v in r["rows_per_batch"].items())]
    if "steps_per_batch_after_binning" in r:
        L.append("steps per batch after binning: " + ", ".join(f"{k}={v:.1f}" for k, v in
                                                               r["steps_per_batch_after_binning"].items()))
        L.append(f"extra same-bin readings merged: {r['extra_readings_merged']}   "
                 f"empty steps inserted: {r['empty_steps_inserted']}")
    L += ["", "per column (times relative to each batch's start, in your time unit):", r["columns"].to_string()]
    if r["collinear_pairs"]:
        L.append("\nREDUNDANT (|r|>0.995), keep only one of each pair: " + "; ".join(f"{a} ~ {b} ({v})"
                                                                                  for a, b, v in r["collinear_pairs"]))
    if r["suggested_indicator_cols"]:
        L.append("\nsuggested indicator_cols (often blank): " + ", ".join(r["suggested_indicator_cols"]) +
                 "  -> pair with leading_fill, e.g. {'mab_titer': 0.0}")
    return "\n".join(L)
