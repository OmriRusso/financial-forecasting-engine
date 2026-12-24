import numpy as np
import pandas as pd

from fin_engine.features.engineering import build_features


def _panel(n=20):
    idx = pd.date_range("2015-03-31", periods=n, freq="QE", name="period_end")
    return pd.DataFrame({"revenue": np.arange(1, n + 1, dtype=float) * 100}, index=idx)


def test_features_only_use_past_information():
    """Changing the value at quarter t must not change any feature at t or earlier."""
    panel = _panel()
    base = build_features(panel, "revenue")
    t = base.index[5]
    shocked = panel.copy()
    shocked.loc[t, "revenue"] = 1e9
    after = build_features(shocked, "revenue")
    cols = [c for c in base.columns if c != "y"]
    pd.testing.assert_frame_equal(base.loc[:t, cols], after.loc[:t, cols])
    assert not base.loc[base.index > t, cols].equals(after.loc[after.index > t, cols])


def test_lag_values_and_rolling_mean():
    f = build_features(_panel(), "revenue", lags=(1, 4), rolling_windows=(4,))
    row = f.iloc[0]
    assert row["lag_1"] == row["y"] - 100
    assert row["lag_4"] == row["y"] - 400
    assert row["roll_mean_4"] == np.mean([row["y"] - k * 100 for k in (1, 2, 3, 4)])


def test_future_row_with_missing_target_is_kept():
    panel = _panel()
    nxt = pd.DataFrame(index=pd.DatetimeIndex([panel.index[-1] + pd.offsets.QuarterEnd(1)], name="period_end"))
    f = build_features(pd.concat([panel, nxt]), "revenue")
    assert np.isnan(f["y"].iloc[-1])
    assert f["lag_1"].iloc[-1] == panel["revenue"].iloc[-1]


def test_zero_a_year_earlier_gives_finite_growth():
    """A quarter of exactly 0 (possible for net income or cash flow) must not create infinities."""
    panel = _panel()
    panel.iloc[3, 0] = 0.0
    f = build_features(panel, "revenue")
    assert np.isfinite(f.drop(columns="y").to_numpy()).all()
    assert len(f) == len(build_features(_panel(), "revenue"))
