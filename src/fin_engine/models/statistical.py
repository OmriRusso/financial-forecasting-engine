"""Classical time-series models from statsmodels: SARIMA and Holt-Winters.

Both learn the yearly (4-quarter) seasonal pattern that Holt's linear trend ignores,
e.g. a retailer's or Apple's strong December quarter.

Shared design choices
* The series is divided by its mean absolute value before fitting and the forecast is
  multiplied back. Revenue in the billions otherwise makes the optimiser unstable.
* Model structure (SARIMA orders, Holt-Winters seasonality type) is chosen by AIC on the
  training window only, so the test quarters never influence it.
* If statsmodels cannot fit a window (too short, optimiser failure), the model falls back
  to the seasonal naive forecast and records why in `fallback_reason`, so one bad window
  never crashes a whole run.
"""

from __future__ import annotations

import itertools
import warnings
from contextlib import contextmanager

import numpy as np

from fin_engine.models.base import Forecaster

SEASON = 4  # quarters per year


@contextmanager
def _quiet():
    """statsmodels warns a lot on short series (convergence, frequency). Keep runs readable."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with np.errstate(all="ignore"):
            yield


def _scale_of(arr: np.ndarray) -> float:
    s = float(np.nanmean(np.abs(arr)))
    return s if np.isfinite(s) and s > 0 else 1.0


def _seasonal_naive(arr: np.ndarray) -> float:
    return float(arr[-SEASON] if len(arr) >= SEASON else arr[-1])


class SARIMA(Forecaster):
    """Seasonal ARIMA (p,d,q)(P,D,Q)[4].

    d=1 removes the trend and D=1 removes the yearly pattern; the AR/MA terms then model
    what is left: how a quarter's surprise carries into the next ones. The orders are
    picked from a small grid by AIC on the first training window and then kept, while the
    coefficients are re-estimated on every refit (the usual practice for walk-forward
    tests: choosing structure once is cheaper and less prone to overfitting noise).
    """

    name = "sarima"
    ORDERS = [(0, 1, 1), (1, 1, 0), (1, 1, 1)]
    SEASONAL_ORDERS = [(0, 1, 1, SEASON), (1, 1, 0, SEASON)]

    def __init__(self, order=None, seasonal_order=None):
        self.order = order
        self.seasonal_order = seasonal_order
        self.fallback_reason: str | None = None
        self._res = None
        self._scale = 1.0
        self._n = 0

    def _fit_once(self, z: np.ndarray, order, seasonal_order):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        model = SARIMAX(z, order=order, seasonal_order=seasonal_order, trend="n")
        return model.fit(disp=False, maxiter=200)

    def fit(self, y, X=None):
        arr = y.to_numpy(dtype=float)
        self._scale, self._n, self._res = _scale_of(arr), len(arr), None
        z = arr / self._scale
        if len(arr) < 3 * SEASON:
            self.fallback_reason = f"only {len(arr)} quarters; SARIMA needs {3 * SEASON}"
            return self
        with _quiet():
            try:
                if self.order is None or self.seasonal_order is None:
                    best = None
                    for o, so in itertools.product(self.ORDERS, self.SEASONAL_ORDERS):
                        try:
                            res = self._fit_once(z, o, so)
                        except Exception:  # noqa: BLE001 - try the next order
                            continue
                        if np.isfinite(res.aic) and (best is None or res.aic < best[0]):
                            best = (res.aic, o, so, res)
                    if best is None:
                        raise RuntimeError("no SARIMA order could be fitted")
                    _, self.order, self.seasonal_order, self._res = best
                else:
                    self._res = self._fit_once(z, self.order, self.seasonal_order)
                self.fallback_reason = None
            except Exception as exc:  # noqa: BLE001 - fall back, never crash a run
                self._res, self.fallback_reason = None, f"fit failed: {exc}"
        return self

    def predict_next(self, y_hist, x_row=None):
        arr = y_hist.to_numpy(dtype=float)
        if self._res is None:
            return _seasonal_naive(arr)
        with _quiet():
            try:
                res = self._res
                if len(arr) != self._n:  # history differs from the fit window (refit=False)
                    res = res.apply(arr / self._scale)
                pred = float(res.forecast(1)[0]) * self._scale
            except Exception:  # noqa: BLE001
                return _seasonal_naive(arr)
        return pred if np.isfinite(pred) else _seasonal_naive(arr)


class HoltWinters(Forecaster):
    """Holt-Winters exponential smoothing: level + damped trend + yearly seasonality.

    Like Holt's linear trend, recent quarters weigh most, but it also keeps a seasonal
    index per quarter. Additive seasonality (a fixed amount above/below the trend) and,
    for all-positive series, multiplicative seasonality (a fixed percentage) are both
    fitted; the one with the lower AIC on the training window is used. The trend is
    damped so long forecasts flatten instead of running away.
    """

    name = "holt_winters"

    def __init__(self, seasonal: str | None = None):
        self.seasonal = seasonal  # "add", "mul" or None (= choose by AIC)
        self.fallback_reason: str | None = None
        self._res = None
        self._params: dict | None = None
        self._kind = "add"
        self._scale = 1.0
        self._n = 0

    @staticmethod
    def _model(z: np.ndarray, kind: str):
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        return ExponentialSmoothing(
            z,
            trend="add",
            damped_trend=True,
            seasonal=kind,
            seasonal_periods=SEASON,
            initialization_method="estimated",
        )

    def fit(self, y, X=None):
        arr = y.to_numpy(dtype=float)
        self._scale, self._n, self._res = _scale_of(arr), len(arr), None
        z = arr / self._scale
        if len(arr) < 2 * SEASON + 2:
            self.fallback_reason = f"only {len(arr)} quarters; Holt-Winters needs {2 * SEASON + 2}"
            return self
        kinds = [self.seasonal] if self.seasonal else (["add", "mul"] if (z > 0).all() else ["add"])
        best = None
        with _quiet():
            for kind in kinds:
                try:
                    res = self._model(z, kind).fit(optimized=True)
                except Exception:  # noqa: BLE001
                    continue
                aic = getattr(res, "aic", np.nan)
                ok = np.all(np.isfinite(res.fittedvalues))
                if ok and (best is None or (np.isfinite(aic) and aic < best[0])):
                    best = (aic if np.isfinite(aic) else np.inf, kind, res)
        if best is None:
            self.fallback_reason = "fit failed"
            return self
        _, self._kind, self._res = best
        self._params = dict(self._res.params)
        self.fallback_reason = None
        return self

    def predict_next(self, y_hist, x_row=None):
        arr = y_hist.to_numpy(dtype=float)
        if self._res is None:
            return _seasonal_naive(arr)
        with _quiet():
            try:
                res = self._res
                if len(arr) != self._n:  # reuse fitted smoothing parameters on new history
                    p = self._params
                    res = self._model(arr / self._scale, self._kind).fit(
                        smoothing_level=p["smoothing_level"],
                        smoothing_trend=p["smoothing_trend"],
                        smoothing_seasonal=p["smoothing_seasonal"],
                        damping_trend=p["damping_trend"],
                        optimized=False,
                    )
                pred = float(np.asarray(res.forecast(1))[0]) * self._scale
            except Exception:  # noqa: BLE001
                return _seasonal_naive(arr)
        return pred if np.isfinite(pred) else _seasonal_naive(arr)


__all__ = ["SARIMA", "HoltWinters"]
