import numpy as np
import pandas as pd
import pytest

from fin_engine.evaluation.backtest import walk_forward
from fin_engine.evaluation.metrics import mae, mape, rmse
from fin_engine.evaluation.split import chronological_split
from fin_engine.models import Naive
from fin_engine.models.base import Forecaster


def _frame(n=24):
    idx = pd.date_range("2015-03-31", periods=n, freq="QE")
    y = np.arange(n, dtype=float)
    return pd.DataFrame({"y": y, "lag_1": np.r_[np.nan, y[:-1]]}, index=idx).dropna()


def test_metrics_known_values():
    a, p = [1, 2, 3], [2, 2, 5]
    assert mae(a, p) == 1.0
    assert rmse(a, p) == pytest.approx(np.sqrt(5 / 3))
    assert mape([0, 2], [1, 1]) == 50.0  # zero actual is skipped


def test_split_is_chronological_and_validated():
    f = _frame()
    train, test = chronological_split(f, test_size=4)
    assert train.index.max() < test.index.min()
    assert len(test) == 4
    with pytest.raises(ValueError):
        chronological_split(f.iloc[::-1], test_size=4)
    with pytest.raises(ValueError):
        chronological_split(f, test_size=20)


class Spy(Forecaster):
    """Records the latest date it was trained on and asked to predict from."""

    name = "spy"
    uses_features = True

    def __init__(self):
        self.seen = []

    def fit(self, y, X=None):
        self.last_fit_end = y.index.max()
        return self

    def predict_next(self, y_hist, x_row=None):
        self.seen.append((self.last_fit_end, y_hist.index.max(), x_row.name))
        return 0.0


def test_walk_forward_never_sees_the_quarter_it_predicts():
    spy = Spy()
    walk_forward(_frame(), [spy], test_size=5)
    assert len(spy.seen) == 5
    for fit_end, hist_end, target in spy.seen:
        assert fit_end < target and hist_end < target


def test_walk_forward_naive_on_linear_series():
    preds, metrics = walk_forward(_frame(), [Naive()], test_size=4)
    assert (preds["error"] == 1.0).all()  # y_t - y_{t-1} = 1
    assert metrics.loc[0, "MAE"] == 1.0
