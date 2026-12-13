"""Shared command-line plumbing for the scripts (schema arguments)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from hmr_forecast import Schema                                  # noqa: E402
from hmr_forecast.diagnostics import suggest_indicator_cols      # noqa: E402


def add_schema_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("data layout")
    g.add_argument("--csv", required=True, help="long table: one row per observation")
    g.add_argument("--batch-col", required=True, help="column identifying the batch/run")
    g.add_argument("--time-col", required=True,
                   help="elapsed time since inoculation (run time in days, OR run hours); use only one time column")
    g.add_argument("--features", nargs="+", required=True, help="process variables, e.g. temperature ph ammonia lactate")
    g.add_argument("--targets", nargs="+", required=True, help="variables to forecast, e.g. mab_titer viability")
    g.add_argument("--static", nargs="*", default=[], help="per-batch constant columns")
    g.add_argument("--bin-width", type=float, default=None,
                   help="merge readings within this time span into one step: 1 if --time-col is days, 24 if hours")
    g.add_argument("--phase-mode", choices=["none", "column", "observed_max"], default="none",
                   help="add normalised time 'phase' = t / total run length (see README before using)")
    g.add_argument("--phase-col", default=None, help="with --phase-mode column: planned total run length per batch "
                                                     "(same unit as --time-col)")
    g.add_argument("--no-time-feature", action="store_true", help="drop raw time, keep only phase")
    g.add_argument("--leading-fill", nargs="*", default=[], metavar="COL=VALUE",
                   help="start value before a column's first reading, e.g. mab_titer=0 (VALUE may be median/min/zero)")
    g.add_argument("--indicators", nargs="*", default=[], metavar="COL",
                   help="columns that get seen/age features, or 'auto' = every often-blank column")


def schema_from_args(a, df) -> Schema:
    lf = {}
    for item in a.leading_fill:
        k, v = item.split("=", 1)
        lf[k] = float(v) if v.replace(".", "", 1).replace("-", "", 1).isdigit() else v
    kw = dict(batch_col=a.batch_col, time_col=a.time_col, feature_cols=tuple(a.features),
              target_cols=tuple(a.targets), static_cols=tuple(a.static), bin_width=a.bin_width,
              phase_mode=a.phase_mode, phase_col=a.phase_col, include_time=not a.no_time_feature,
              leading_fill=lf)
    if a.indicators == ["auto"]:
        kw["indicator_cols"] = tuple(suggest_indicator_cols(df, Schema(**kw)))
    else:
        kw["indicator_cols"] = tuple(a.indicators)
    return Schema(**kw)
