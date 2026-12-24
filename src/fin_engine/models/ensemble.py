"""Forecast combination: the average of the models that have recently been most accurate.

Averaging forecasts from different models tends to cancel part of their errors, so a
combination is often more accurate, and almost always steadier, than any single member.

How the members are chosen without peeking at the future
* Before the test window, every base model also forecasts a short *validation* window
  (the few quarters just before the test window, again one step ahead, refit each time).
* For each test quarter t, the members are the `k` models with the lowest RMSE on all
  one-step forecasts made for quarters strictly before t (validation quarters plus the
  test quarters already passed, whose actual values are known by then).
* The forecast for t is the plain average of those members' forecasts for t.

So the choice is rolling-origin, uses only information available at the time, and the
ensemble is scored on exactly the same test quarters as every other model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class TopKEnsemble:
    """Equal-weight average of the k base models with the lowest past one-step RMSE."""

    def __init__(self, k: int = 3, validation_size: int = 4):
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k
        self.validation_size = validation_size
        self.name = f"ensemble_top{k}"
        self.selections: dict[pd.Timestamp, list[str]] = {}  # test quarter -> members used
        self.members_: list[str] = []  # members chosen on all history, for the next quarter

    def select(self, past: pd.DataFrame, candidates: list[str]) -> list[str]:
        """Best k of `candidates` by RMSE over `past` (rows: model, actual, predicted).

        With no past forecasts yet (no validation window), every candidate is used.
        """
        past = past[past["model"].isin(candidates)]
        if past.empty:
            return list(candidates)
        sq = (past["actual"] - past["predicted"]) ** 2
        rmse = np.sqrt(sq.groupby(past["model"]).mean())
        # stable order: ties keep the original candidate order
        ranked = sorted(rmse.index, key=lambda m: (rmse[m], candidates.index(m)))
        return ranked[: self.k]

    def combine(self, base_preds: pd.DataFrame, test_periods: list, candidates: list[str]) -> pd.DataFrame:
        """Ensemble rows for each test period, given every base one-step prediction.

        base_preds: period_end, model, actual, predicted (validation + test quarters).
        Returns rows in the same schema as the base predictions.
        """
        rows = []
        self.selections = {}
        for t in test_periods:
            members = self.select(base_preds[base_preds["period_end"] < t], candidates)
            at_t = base_preds[(base_preds["period_end"] == t) & base_preds["model"].isin(members)]
            pred = float(at_t["predicted"].mean())
            actual = float(at_t["actual"].iloc[0])
            self.selections[t] = members
            rows.append({"period_end": t, "model": self.name, "actual": actual, "predicted": pred, "error": actual - pred})
        self.members_ = self.select(base_preds, candidates)
        return pd.DataFrame(rows)


__all__ = ["TopKEnsemble"]
