"""Split the weekly manual preparation into its tasks.

Reads exports/prep_hours.csv (written by benchmarks/prep_hours.py) and costs each task with the same per-step minutes, taking the
median week for each task. Writes exports/prep_steps.csv, one row per task, so the estimate shows where the hours go.
"""

import os
import sys

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "benchmarks"))
from prep_hours import MANUAL_MINUTES, WEEKLY_TASKS  # noqa: E402

PER_FILE = sum(MANUAL_MINUTES[k] for k in ("open_file", "check_file", "convert_file", "append_file"))


def main() -> pd.DataFrame:
    # Task names are short so they fit a chart label: daily files = open, check, convert and append each state's daily file;
    # land-change log = record each area shift over 100 ha; weekly reports = summary table, map layers, dashboard and forecast.
    weeks = pd.read_csv(os.path.join(BASE, "exports", "prep_hours.csv"))
    tasks = {
        "Daily files": weeks["files"] * PER_FILE,
        "Land-change log": weeks["land_changes"] * MANUAL_MINUTES["log_change"],
        "Weekly reports": pd.Series(sum(MANUAL_MINUTES[k] for k in WEEKLY_TASKS), index=weeks.index),
        "Shock review": weeks["shocks"] * MANUAL_MINUTES["review_shock"],
        "Row fixes": weeks["rows_fixed"] * MANUAL_MINUTES["fix_row"],
    }
    out = pd.DataFrame([{"task": name, "minutes_per_week": int(minutes.median())} for name, minutes in tasks.items()])
    out = out[out["minutes_per_week"] > 0].sort_values("minutes_per_week", ascending=False)
    out.to_csv(os.path.join(BASE, "exports", "prep_steps.csv"), index=False)
    print(out.to_string(index=False))
    return out


if __name__ == "__main__":
    main()
