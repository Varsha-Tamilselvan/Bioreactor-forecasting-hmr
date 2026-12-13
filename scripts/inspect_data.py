"""STEP 1 - look at your data before modelling.

    python scripts/inspect_data.py --csv runs.csv --batch-col batch_id --time-col run_hours \
        --features temperature ph ammonia lactate --targets mab_titer viability --bin-width 24

Prints batch lengths, how many double readings get merged, how late each variable is first measured,
and which columns are redundant (e.g. run time and run hours).
"""
import argparse

import pandas as pd

from _cli import add_schema_args, schema_from_args
from hmr_forecast.diagnostics import diagnose, format_diagnosis


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_schema_args(ap)
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    print(format_diagnosis(diagnose(df, schema_from_args(a, df))))


if __name__ == "__main__":
    main()
