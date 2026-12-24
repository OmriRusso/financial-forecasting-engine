"""SARIMA, Holt-Winters and the top-k ensemble."""

import numpy as np
import pandas as pd
import pytest

from fin_engine.evaluation.backtest import walk_forward
from fin_engine.models import SARIMA, HoltWinters, Naive, SeasonalNaive, TopKEnsemble
from fin_engine.models.base import Forecaster


def _seasonal(n=40, seed=0, level=1e9):
    """Growing series with a strong 4th quarter, in the billions like real revenue."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    season = np.tile([0.95, 0.97, 1.0, 1.15], n // 4 + 1)[:n]
    y = level * (1.02**t) * season * rng.normal(1, 0.005, n)
    return pd.Series(y, index=pd.date_range("2014-03-31", periods=n, freq="QE"))


@pytest.mark.parametrize("model_cls", [SARIMA, HoltWinters])
def test_seasonal_models_learn_the_strong_quarter(model_cls):
    y = _seasonal()
    hist, nxt = y.iloc[:-1], y.iloc[-1]  # last point is a strong Q4
    m = model_cls().fit(hist)
    pred = m.predict_next(hist)
    assert m.fallback_reason is None
    assert abs(pred / nxt - 1) < 0.03  # within 3% on a clean seasonal series
    # and much better than ignoring seasonality (last quarter = a weak Q3)
    assert abs(pred - nxt) < 0.5 * abs(hist.iloc[-1] - nxt)


@pytest.mark.parametrize("model_cls", [SARIMA, HoltWinters])
def test_seasonal_models_fall_back_on_short_history(model_cls):
    y = _seasonal(n=7)
    m = model_cls().fit(y)
    assert m.fallback_reason is not None
    assert m.predict_next(y) == y.iloc[-4]  # seasonal naive


def test_holt_winters_handles_negative_values():
    y = _seasonal(level=1.0) - 1.1  # mix of signs: multiplicative seasonality impossible
    m = HoltWinters().fit(y.iloc[:-1])
    assert m._kind == "add"
    assert np.isfinite(m.predict_next(y.iloc[:-1]))


def test_sarima_keeps_orders_chosen_on_first_window():
    y = _seasonal()
    m = SARIMA().fit(y.iloc[:30])
    chosen = (m.order, m.seasonal_order)
    m.fit(y.iloc[:31])
    assert (m.order, m.seasonal_order) == chosen


def test_models_predict_from_new_history_without_refit():
    y = _seasonal()
    for m in (SARIMA().fit(y.iloc[:30]), HoltWinters().fit(y.iloc[:30])):
        assert np.isfinite(m.predict_next(y.iloc[:32]))


class Constant(Forecaster):
    def __init__(self, name, value):
        self.name, self.value = name, value

    def predict_next(self, y_hist, x_row=None):
        return self.value


def _frame(n=30):
    idx = pd.date_range("2015-03-31", periods=n, freq="QE")
    return pd.DataFrame({"y": np.full(n, 10.0), "lag_1": np.full(n, 10.0)}, index=idx)


def test_ensemble_averages_the_best_past_models():
    models = [Constant("a", 10.0), Constant("b", 11.0), Constant("c", 13.0), Constant("d", 30.0)]
    ens = TopKEnsemble(k=3, validation_size=4)
    preds, metrics = walk_forward(_frame(), models, test_size=6, ensemble=ens)
    e = preds[preds["model"] == ens.name]
    assert len(e) == 6
    assert np.allclose(e["predicted"], (10 + 11 + 13) / 3)  # d is never chosen
    assert ens.members_ == ["a", "b", "c"]
    # scored like every other model, only on the test quarters
    assert set(metrics["model"]) == {"a", "b", "c", "d", ens.name}
    assert preds.groupby("model").size().eq(6).all()


def test_ensemble_only_uses_quarters_before_the_one_it_predicts():
    frame = _frame()
    ens = TopKEnsemble(k=1, validation_size=2)
    models = [Constant("a", 10.0), Constant("b", 12.0)]
    walk_forward(frame, models, test_size=4, ensemble=ens)
    test_index = frame.index[-4:]
    assert list(ens.selections) == list(test_index)
    assert all(m == ["a"] for m in ens.selections.values())

    base = pd.DataFrame(
        {
            "period_end": [frame.index[-2], frame.index[-2], frame.index[-1], frame.index[-1]],
            "model": ["a", "b", "a", "b"],
            "actual": [10.0, 10.0, 99.0, 99.0],  # b looks better only if t=-1 leaks in
            "predicted": [10.0, 12.0, 10.0, 98.0],
        }
    )
    out = TopKEnsemble(k=1).combine(base, [frame.index[-1]], ["a", "b"])
    assert out["predicted"].iloc[0] == 10.0  # chose "a" using only the earlier quarter


def test_ensemble_without_validation_room_uses_all_models_first():
    frame = _frame(n=20)
    ens = TopKEnsemble(k=1, validation_size=4)
    preds, _ = walk_forward(frame, [Constant("a", 10.0), Constant("b", 14.0)], test_size=8, min_train_size=12, ensemble=ens)
    first = preds[preds["model"] == ens.name].iloc[0]
    assert first["predicted"] == 12.0  # no past forecasts yet: average of both


def test_real_models_with_ensemble_on_seasonal_series():
    y = _seasonal(n=36)
    frame = pd.DataFrame({"y": y, "lag_1": y.shift(1)}).dropna()
    ens = TopKEnsemble(k=2)
    _, metrics = walk_forward(frame, [Naive(), SeasonalNaive(4), HoltWinters(), SARIMA()], test_size=6, ensemble=ens)
    rmse = metrics.set_index("model")["RMSE"]
    assert rmse["holt_winters"] < rmse["naive"]
    assert rmse["sarima"] < rmse["naive"]
    assert rmse[ens.name] < rmse["naive"]
