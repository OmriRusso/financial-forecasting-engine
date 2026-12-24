"""Walk-forward evaluation over the held-out test window.

For each test quarter t, the model is (re)fit on everything strictly before t and
asked for a one-step-ahead forecast. The test set is never used for fitting or
for choosing hyper-parameters, so the reported errors are genuinely out-of-sample.
"""

from __future__ import annotations

import logging

import pandas as pd

from fin_engine.evaluation.metrics import summarize
from fin_engine.evaluation.split import chronological_split
from fin_engine.models.base import Forecaster
from fin_engine.models.ensemble import TopKEnsemble

log = logging.getLogger(__name__)


def walk_forward(
    frame: pd.DataFrame,
    models: list[Forecaster],
    test_size: int,
    min_train_size: int = 12,
    refit: bool = True,
    ensemble: TopKEnsemble | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every model over the test window.

    frame: output of build_features (column `y` + feature columns), time-indexed.
    ensemble: optional combination of the base models. The base models then also
      forecast a short validation window just before the test window, which the
      ensemble uses (together with already-passed test quarters) to pick its members.
      Those validation forecasts are never scored.
    Returns (predictions, metrics):
      predictions: period_end, model, actual, predicted, error (test quarters only)
      metrics:     one row per model with MAE, RMSE, MAPE_% and rank by RMSE
    """
    train, test = chronological_split(frame, test_size, min_train_size)
    feature_cols = [c for c in frame.columns if c != "y"]

    # Forecast origins: the test quarters, preceded by the ensemble's validation quarters
    # (only as many as the minimum training size leaves room for).
    n_val = 0
    if ensemble is not None:
        n_val = max(0, min(ensemble.validation_size, len(train) - min_train_size))
    origins = frame.index[len(train) - n_val :]
    fit_window = frame.iloc[: len(train) - n_val]
    rows = []

    for model in models:
        if not refit:
            _fit(model, fit_window, feature_cols)
        for t in origins:
            history = frame.loc[frame.index < t]  # strictly before t
            if refit:
                _fit(model, history, feature_cols)
            pred = model.predict_next(history["y"], frame.loc[t, feature_cols])
            actual = float(frame.at[t, "y"])
            rows.append({"period_end": t, "model": model.name, "actual": actual, "predicted": pred, "error": actual - pred})

    all_preds = pd.DataFrame(rows)
    predictions = all_preds[all_preds["period_end"].isin(test.index)]
    if ensemble is not None:
        ens = ensemble.combine(all_preds, list(test.index), [m.name for m in models])
        predictions = pd.concat([predictions, ens], ignore_index=True)
    predictions = predictions.reset_index(drop=True)
    metrics = (
        predictions.groupby("model", sort=False)
        .apply(lambda g: pd.Series(summarize(g["actual"], g["predicted"])), include_groups=False)
        .sort_values("RMSE")
    )
    metrics["rank"] = range(1, len(metrics) + 1)
    naive = metrics["RMSE"].get("naive")
    if naive:
        # < 1 means the model beats the naive benchmark
        metrics["RMSE_vs_naive"] = metrics["RMSE"] / naive
    return predictions, metrics.reset_index()


def _fit(model: Forecaster, data: pd.DataFrame, feature_cols: list[str]) -> None:
    X = data[feature_cols] if model.uses_features else None
    model.fit(data["y"], X)
