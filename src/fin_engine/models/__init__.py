"""Forecasting models behind one small interface (see base.Forecaster)."""

from fin_engine.models.baselines import (
    HoltLinear,
    MovingAverage,
    Naive,
    SeasonalNaive,
)
from fin_engine.models.ensemble import TopKEnsemble
from fin_engine.models.regression import LagRegression
from fin_engine.models.statistical import SARIMA, HoltWinters


def default_models() -> list:
    """The suite every run is compared on: simple benchmarks, then the 'smart' models."""
    return [
        Naive(),
        SeasonalNaive(season=4),
        MovingAverage(window=4),
        HoltLinear(),
        HoltWinters(),
        SARIMA(),
        LagRegression(),
    ]


def default_ensemble() -> TopKEnsemble:
    """Average of the 3 base models with the lowest past one-step error."""
    return TopKEnsemble(k=3, validation_size=4)


__all__ = [
    "SARIMA",
    "HoltLinear",
    "HoltWinters",
    "LagRegression",
    "MovingAverage",
    "Naive",
    "SeasonalNaive",
    "TopKEnsemble",
    "default_ensemble",
    "default_models",
]
