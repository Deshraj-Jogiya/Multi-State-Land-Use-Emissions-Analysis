"""How small a shock does the detector still catch? Generates the same simulated daily land-cover series as the pipeline
(etl/pipeline.py, same seed), removes the generator's own shocks (each shocked day is replaced by the mean of its neighbours),
then injects 100 shocks of one size at a time on random days and runs the pipeline's detect_outliers. Records the share caught and
the false alarms on the other days for each size. Writes exports/shock_sensitivity.csv."""
import os
import sys
from datetime import timedelta

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from etl.pipeline import END_DATE, RNG_SEED, START_DATE, STATES, generate_synthetic_csv  # noqa: E402
from etl.transform import detect_outliers  # noqa: E402

OUT = os.path.join(ROOT, "exports", "shock_sensitivity.csv")
SIZES = [0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05]
SHOCKS_PER_SIZE = 100


def clean_series():
    rng = np.random.default_rng(RNG_SEED)
    frames, day = [], START_DATE
    while day <= END_DATE:
        for state in STATES:
            frames.append(generate_synthetic_csv(state, day, rng))
        day += timedelta(days=1)
    df = pd.concat(frames, ignore_index=True).sort_values(["state", "land_type", "date"]).reset_index(drop=True)
    grp = df.groupby(["state", "land_type"])["area_ha"]
    neighbours = (grp.shift(1) + grp.shift(-1)) / 2
    shocked = df["injected_shock"] == 1
    df.loc[shocked, "area_ha"] = neighbours[shocked].fillna(df.loc[shocked, "area_ha"])
    return df[["state", "land_type", "date", "area_ha"]]


def sensitivity(df, sizes=SIZES, n=SHOCKS_PER_SIZE, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for size in sizes:
        trial = df.copy()
        days = rng.choice(len(trial), size=n, replace=False)
        signs = rng.choice([-1, 1], size=n)
        trial.loc[days, "area_ha"] = trial.loc[days, "area_ha"].to_numpy() * (1 + signs * size)
        flagged = detect_outliers(trial)["is_anomaly"].to_numpy() == 1
        injected = np.zeros(len(trial), dtype=bool)
        injected[days] = True
        rows.append({"shock_size_pct": round(size * 100, 2), "shocks": n, "caught": int((flagged & injected).sum()),
                     "recall": round((flagged & injected).sum() / n, 4), "false_alarms": int((flagged & ~injected).sum())})
    return pd.DataFrame(rows)


def main():
    df = clean_series()
    base_flags = int(detect_outliers(df)["is_anomaly"].sum())
    table = sensitivity(df)
    table.to_csv(OUT, index=False)
    print(f"{len(df)} records, flags on the cleaned series: {base_flags}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
