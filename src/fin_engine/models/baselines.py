"""Univariate benchmarks. Any 'smart' model has to beat these to earn its place."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from fin_engine.models.base import Forecaster


class Naive(Forecaster):
    """Next quarter equals last quarter."""

    name = "naive"

    def predict_next(self, y_hist, x_row=None):
        return float(y_hist.iloc[-1])


class SeasonalNaive(Forecaster):
    """Next quarter equals the same quarter last year."""

    def __init__(self, season: int = 4):
        self.season = season
        self.name = f"seasonal_naive_{season}"

    def predict_next(self, y_hist, x_row=None):
        return float(y_hist.iloc[-self.season])


class MovingAverage(Forecaster):
    """Mean of the last `window` quarters."""

    def __init__(self, window: int = 4):
        self.window = window
        self.name = f"moving_avg_{window}"

    def predict_next(self, y_hist, x_row=None):
        return float(y_hist.iloc[-self.window :].mean())


class HoltLinear(Forecaster):
    """Holt's linear-trend exponential smoothing.

    alpha (level) and beta (trend) are chosen by grid search to minimise one-step
    squared error on the training window only.
    """

    name = "holt_linear"
    GRID = np.round(np.arange(0.1, 1.0, 0.1), 2)

    def __init__(self):
        self.alpha = 0.5
        self.beta = 0.1

    @staticmethod
    def _run(y: np.ndarray, alpha: float, beta: float) -> tuple[float, float, float]:
        level, trend = y[0], y[1] - y[0]
        sse = 0.0
        for obs in y[1:]:
            pred = level + trend
            sse += (obs - pred) ** 2
            new_level = alpha * obs + (1 - alpha) * (level + trend)
            trend = beta * (new_level - level) + (1 - beta) * trend
            level = new_level
        return level, trend, sse

    def fit(self, y, X=None):
        arr = y.to_numpy(dtype=float)
        best = min(
            itertools.product(self.GRID, self.GRID),
            key=lambda ab: self._run(arr, *ab)[2],
        )
        self.alpha, self.beta = best
        return self

    def predict_next(self, y_hist, x_row=None):
        level, trend, _ = self._run(y_hist.to_numpy(dtype=float), self.alpha, self.beta)
        return float(level + trend)
