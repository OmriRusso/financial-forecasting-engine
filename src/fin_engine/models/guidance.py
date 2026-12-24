"""Forecasts that start from management's revenue guidance (see data/guidance.py).

guidance_midpoint   the middle of the range management gave for the quarter.
guidance_adjusted   the midpoint times the company's typical "beat": the median of
                    actual / guided midpoint over the last (up to 8) guided quarters that
                    had already been reported. Nvidia, for example, has tended to beat its
                    own outlook, so the raw midpoint is usually too low.

This is roughly what analysts do: start from the guide, then correct it with how the
company has fared against its guides before.

Timing: guidance for quarter t is published with the results of quarter t-1, before
quarter t ends, so using it for a one-step-ahead forecast of t is fair. The backtest
therefore measures "a forecast made right after the previous earnings release".

Quarters without guidance (older history, or two or more quarters ahead) use a
Holt-Winters forecast instead, fitted on the same history.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fin_engine.models.base import Forecaster
from fin_engine.models.statistical import HoltWinters


class GuidanceForecaster(Forecaster):
    def __init__(self, guidance_mid: pd.Series, adjust: bool, window: int = 8):
        self.guidance = guidance_mid.dropna().astype(float)
        self.guidance.index = pd.DatetimeIndex(self.guidance.index).astype("datetime64[ns]")
        self.adjust = adjust
        self.window = window
        self.name = "guidance_adjusted" if adjust else "guidance_midpoint"
        self.fallback = HoltWinters()
        self.fallback_reason: str | None = None  # the pipeline writes its own coverage note

    def fit(self, y, X=None):
        self.fallback.fit(y, X)
        return self

    def beat_ratio(self, y_hist: pd.Series) -> float:
        """Median actual / guided midpoint over the last `window` guided quarters in y_hist."""
        common = self.guidance.index.intersection(y_hist.index)
        if len(common) < 2:
            return 1.0
        ratios = (y_hist.loc[common] / self.guidance.loc[common]).tail(self.window)
        ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
        return float(ratios.median()) if len(ratios) >= 2 else 1.0

    def predict_next(self, y_hist, x_row=None):
        t = getattr(x_row, "name", None)
        if t is not None and pd.Timestamp(t) in self.guidance.index:
            mid = float(self.guidance.loc[pd.Timestamp(t)])
            return mid * self.beat_ratio(y_hist) if self.adjust else mid
        return self.fallback.predict_next(y_hist, x_row)

    def predict_ahead(self, y_hist, x_row, step: int) -> float:
        """Forecast `step` quarters after the last known one. Guidance only exists for the
        quarter right after a release, so later steps never use it (that would leak
        releases published after the forecast was made)."""
        if step > 1:
            return self.fallback.predict_next(y_hist, x_row)
        return self.predict_next(y_hist, x_row)


__all__ = ["GuidanceForecaster"]
