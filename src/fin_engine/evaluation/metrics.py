"""Error metrics. All take aligned arrays of actuals and predictions."""

from __future__ import annotations

import numpy as np


def mae(actual, predicted) -> float:
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    return float(np.mean(np.abs(a - p)))


def rmse(actual, predicted) -> float:
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    return float(np.sqrt(np.mean((a - p) ** 2)))


def mape(actual, predicted) -> float:
    """Mean absolute percentage error, ignoring zero actuals. NaN if none remain."""
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    mask = a != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((a[mask] - p[mask]) / a[mask])) * 100)


def summarize(actual, predicted) -> dict[str, float]:
    return {"MAE": mae(actual, predicted), "RMSE": rmse(actual, predicted), "MAPE_%": mape(actual, predicted)}
