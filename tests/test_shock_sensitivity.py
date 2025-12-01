import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks"))
from shock_sensitivity import sensitivity  # noqa: E402


def quiet_series():
    rng = np.random.default_rng(0)
    rows = [{"state": s, "land_type": "forest", "date": f"2025-01-{d:02d}", "area_ha": 1000 * (1 + rng.normal(0, 0.001))}
            for s in ("AA", "BB") for d in range(1, 29)]
    return pd.DataFrame(rows)


def test_large_shocks_are_all_caught_and_tiny_ones_are_not():
    table = sensitivity(quiet_series(), sizes=[0.0001, 0.05], n=6).set_index("shock_size_pct")
    assert table.loc[5.0, "recall"] == 1.0
    assert table.loc[0.01, "recall"] < 0.5
