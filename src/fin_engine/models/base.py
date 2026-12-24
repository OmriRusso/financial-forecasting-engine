"""The contract every forecaster follows.

fit(y, X)            -> learn from a training window (y: target history, X: features)
predict_next(y, x)   -> one-step-ahead forecast given history up to t-1 and the
                        feature row for t (which itself only contains t-1 information)

Keeping one-step-ahead as the unit makes walk-forward evaluation trivial and leak-free.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class Forecaster(ABC):
    name: str = "forecaster"
    uses_features: bool = False

    def fit(self, y: pd.Series, X: pd.DataFrame | None = None) -> "Forecaster":
        return self

    @abstractmethod
    def predict_next(self, y_hist: pd.Series, x_row: pd.Series | None = None) -> float: ...

    def __repr__(self) -> str:
        return self.name
