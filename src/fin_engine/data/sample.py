"""Offline SYNTHETIC data source so the pipeline runs without network access.

The numbers are generated, not real: a growing seasonal company with noise and one
regime shift. Use it for demos, tests and CI; use source="live" for real analysis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sample_fundamentals(n_quarters: int = 48, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ends = pd.date_range("2013-03-31", periods=n_quarters, freq="QE")
    t = np.arange(n_quarters)
    season = np.tile([0.94, 0.98, 1.00, 1.12], n_quarters // 4 + 1)[:n_quarters]
    shift = np.where(t >= int(n_quarters * 0.7), 0.88, 1.0)  # demand shock late in the series
    revenue = 1_000e6 * (1.025**t) * season * shift * rng.normal(1, 0.02, n_quarters)
    op_margin = 0.18 + 0.02 * np.sin(t / 3) + rng.normal(0, 0.01, n_quarters)
    operating_income = revenue * op_margin
    net_income = operating_income * 0.78
    ocf = net_income * rng.normal(1.15, 0.08, n_quarters)
    capex = revenue * rng.normal(0.06, 0.008, n_quarters)
    rows = []
    for metric, values in {
        "revenue": revenue,
        "net_income": net_income,
        "operating_income": operating_income,
        "operating_cash_flow": ocf,
        "capex": capex,
    }.items():
        for end, v in zip(ends, values):
            rows.append(
                {
                    "period_end": end,
                    "value": float(v),
                    "derived": False,
                    "source_form": "SYNTHETIC",
                    "filed": end + pd.Timedelta(days=35),
                    "accn": "synthetic",
                    "tag": "synthetic",
                    "metric": metric,
                }
            )
    return pd.DataFrame(rows)


def sample_prices(start: str = "2012-01-01", end: str = "2025-12-31", seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end, name="date")
    close = 50 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, len(idx))))
    return pd.DataFrame(
        {"open": close, "high": close * 1.01, "low": close * 0.99, "close": close, "volume": 1e6},
        index=idx,
    )
