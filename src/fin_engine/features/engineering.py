"""Leakage-safe features for one-step-ahead forecasting.

Rule: the feature row for quarter t may only use information available at the end of
quarter t-1. Every feature is therefore built from the target shifted by at least one
period (and exogenous columns are shifted too). tests/test_features.py checks this.
"""

from __future__ import annotations

import pandas as pd


def build_features(
    panel: pd.DataFrame,
    target: str,
    lags: tuple[int, ...] = (1, 2, 4),
    rolling_windows: tuple[int, ...] = (4,),
    exogenous: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Return a frame with column `y` (target at t) plus features known at t-1.

    Rows that lack enough history for any feature are dropped. `y` itself may be NaN
    on the last row, which is how the pipeline asks for a forecast of the next quarter.
    """
    if target not in panel:
        raise KeyError(f"Target {target!r} not in panel columns {list(panel.columns)}")
    y = panel[target]
    feats = pd.DataFrame(index=panel.index)
    feats["y"] = y

    for k in lags:
        feats[f"lag_{k}"] = y.shift(k)

    past = y.shift(1)
    for w in rolling_windows:
        feats[f"roll_mean_{w}"] = past.rolling(w).mean()
        feats[f"roll_std_{w}"] = past.rolling(w).std()

    # Year-over-year growth of the last known quarter (needs lag 1 and lag 5).
    # A zero a year earlier gives an infinite growth rate, which would crash the regression.
    # Use 0 (no growth signal) so the row, possibly the next-quarter row, is kept.
    feats["yoy_growth_lag1"] = (past / y.shift(5) - 1).replace([float("inf"), float("-inf")], 0.0)

    for col in exogenous:
        if col in panel:
            feats[f"{col}_lag1"] = panel[col].shift(1)

    quarter = pd.get_dummies(panel.index.quarter, prefix="q", dtype=float)
    quarter.index = panel.index
    feats = feats.join(quarter.drop(columns="q_1", errors="ignore"))

    feature_cols = [c for c in feats.columns if c != "y"]
    return feats.dropna(subset=feature_cols)
