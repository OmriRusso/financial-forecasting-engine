"""Regression on engineered lag / rolling features."""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fin_engine.models.base import Forecaster


class LagRegression(Forecaster):
    """Ridge regression of y_t on features known at t-1.

    Scaled features + cross-validated L2 penalty keep it stable on the short
    histories typical of quarterly data (~40-60 rows).
    """

    name = "ridge_lags"
    uses_features = True

    def __init__(self, alphas=(0.1, 1.0, 10.0, 100.0)):
        self.alphas = alphas
        self.model = None
        self.columns: list[str] = []

    def fit(self, y, X=None):
        if X is None or X.empty:
            raise ValueError("LagRegression needs a feature matrix")
        self.columns = list(X.columns)
        self.model = make_pipeline(StandardScaler(), RidgeCV(alphas=self.alphas))
        self.model.fit(X.to_numpy(dtype=float), y.to_numpy(dtype=float))
        return self

    def predict_next(self, y_hist, x_row=None):
        if self.model is None or x_row is None:
            raise RuntimeError("Call fit() and pass the feature row for the forecast step")
        x = pd.DataFrame([x_row[self.columns]]).to_numpy(dtype=float)
        return float(self.model.predict(x)[0])
