import pandas as pd
import pytest

from fin_engine.data.market import quarterly_market_features


def test_market_alignment_handles_mixed_datetime_units():
    """yfinance and SEC dates can arrive with different resolutions (s vs us) in pandas 3."""
    idx = pd.bdate_range("2020-01-01", "2020-12-31", name="date")
    prices = pd.DataFrame({"close": range(len(idx))}, index=idx.astype("datetime64[s]"))
    ends = pd.Series(pd.to_datetime(["2020-03-31", "2020-06-30"]).astype("datetime64[us]"))
    out = quarterly_market_features(prices, ends)
    assert out["px_close"].tolist() == [prices.loc["2020-03-31", "close"], prices.loc["2020-06-30", "close"]]


def test_market_never_uses_prices_after_period_end():
    idx = pd.to_datetime(["2020-03-27", "2020-04-02"])
    prices = pd.DataFrame({"close": [1.0, 99.0]}, index=pd.DatetimeIndex(idx, name="date"))
    out = quarterly_market_features(prices, pd.Series(pd.to_datetime(["2020-03-31"])))
    assert out["px_close"].iloc[0] == 1.0


def test_price_snapshot_from_daily_closes():
    from fin_engine.data.market import price_snapshot

    idx = pd.bdate_range("2025-01-01", periods=300, name="date")
    prices = pd.DataFrame({"close": [100.0] * 298 + [104.0, 102.0]}, index=idx)
    snap = price_snapshot(prices)
    assert snap["price"] == 102.0 and snap["change"] == -2.0
    assert round(snap["change_pct"], 3) == round((102 / 104 - 1) * 100, 3)
    assert snap["high_52w"] == 104.0 and snap["low_52w"] == 100.0
    assert snap["live"] is False and snap["as_of"] == idx[-1].date()


def test_price_snapshot_prefers_live_quote():
    from fin_engine.data.market import price_snapshot

    idx = pd.bdate_range("2025-01-01", periods=10, name="date")
    prices = pd.DataFrame({"close": [100.0] * 10}, index=idx)
    prices.attrs.update(live_price=110.0, previous_close=100.0)
    snap = price_snapshot(prices)
    assert snap["price"] == 110.0 and snap["change_pct"] == pytest.approx(10.0)
    assert snap["high_52w"] == 110.0 and snap["live"] is True
