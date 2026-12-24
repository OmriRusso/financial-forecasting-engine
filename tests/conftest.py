"""Shared test setup: never touch the real AI spending log or limit."""

import pytest


@pytest.fixture(autouse=True)
def isolated_spending_log(tmp_path, monkeypatch):
    from fin_engine import config

    monkeypatch.setattr(config, "SPENDING_LOG", tmp_path / "ai_spending.csv")
    monkeypatch.setattr(config, "ai_budget_usd", lambda: 5.0)
    return tmp_path / "ai_spending.csv"


@pytest.fixture(autouse=True)
def offline_share_price(monkeypatch):
    """The share-price panel fetches fresh prices; tests use the synthetic series instead."""
    from fin_engine.data import market, sample

    def fake(ticker, period="1y"):
        prices = sample.sample_prices().iloc[-260:].copy()
        prices.attrs.update(live_price=123.45, previous_close=120.00, currency="USD")
        return prices

    monkeypatch.setattr(market, "fetch_recent_prices", fake)


@pytest.fixture(autouse=True)
def offline_news(monkeypatch):
    """Tests never reach Yahoo, WSJ or Google News; test_news.py patches these itself."""
    from fin_engine.data import news

    def no_network(*a, **k):
        raise ConnectionError("network disabled in tests")

    monkeypatch.setattr(news, "_get", no_network)
    monkeypatch.setattr(news, "yahoo_news", lambda ticker, count=30: [])


@pytest.fixture(autouse=True)
def offline_consensus(monkeypatch):
    """Tests never reach Yahoo's analyst estimates; test_forecast_vs_street.py sets its own."""
    from fin_engine.data import consensus

    monkeypatch.setattr(consensus, "_download", lambda ticker: (_ for _ in ()).throw(ConnectionError("network disabled in tests")))


@pytest.fixture(autouse=True)
def default_owner_settings(monkeypatch):
    """No owner password and the default visitor limits, whatever the local .env says."""
    from fin_engine import config

    monkeypatch.setattr(config, "owner_password", lambda: "")
    monkeypatch.setattr(config, "ai_daily_limit", lambda: 5)
    monkeypatch.setattr(config, "ai_per_visitor_limit", lambda: 2)
