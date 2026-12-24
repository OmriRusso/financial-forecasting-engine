"""Daily market prices from Yahoo Finance via yfinance, plus quarterly aggregation."""

from __future__ import annotations

import pandas as pd

from fin_engine.data.cache import DataCache


def fetch_prices(ticker: str, start: str = "2009-01-01", cache: DataCache | None = None) -> pd.DataFrame:
    """Daily OHLCV prices since `start`, reused from the cache while fresh."""
    if cache is None:
        return _download_prices(ticker, start)
    return cache.frame("prices", f"{ticker.upper()}_{start}", lambda: _download_prices(ticker, start))


def _download_prices(ticker: str, start: str) -> pd.DataFrame:
    import yfinance as yf  # imported lazily so offline runs don't need it

    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No price data returned for {ticker!r}")
    if isinstance(df.columns, pd.MultiIndex):  # newer yfinance returns (field, ticker)
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    return df


def fetch_recent_prices(ticker: str, period: str = "1y") -> pd.DataFrame:
    """Fresh daily prices for the share-price panel (never cached on disk: the UI wants today's close)."""
    import yfinance as yf

    df = yf.download(ticker, period=period, interval="1d", auto_adjust=False, progress=False)
    if df.empty:
        raise ValueError(f"No price data returned for {ticker!r}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    try:  # during trading hours fast_info has the live price, ahead of the daily bars
        info = yf.Ticker(ticker).fast_info
        live, prev = float(info["last_price"]), float(info["previous_close"])
        if live > 0 and prev > 0:
            df.attrs["live_price"], df.attrs["previous_close"] = live, prev
            currency = info.get("currency")
            if currency:
                df.attrs["currency"] = str(currency)
    except Exception:  # fast_info is best effort; the daily closes are a fine fallback
        pass
    return df


def price_snapshot(prices: pd.DataFrame) -> dict:
    """Latest price, change on the previous close, and the 52-week range, from daily prices."""
    close = prices["close"].dropna()
    if len(close) < 2:
        raise ValueError("Need at least two days of prices")
    last = float(prices.attrs.get("live_price", close.iloc[-1]))
    prev = float(prices.attrs.get("previous_close", close.iloc[-2]))
    year = close[close.index >= close.index[-1] - pd.Timedelta(days=365)]
    return {
        "price": last,
        "change": last - prev,
        "change_pct": (last / prev - 1) * 100,
        "as_of": close.index[-1].date(),
        "high_52w": float(max(year.max(), last)),
        "low_52w": float(min(year.min(), last)),
        "currency": prices.attrs.get("currency", "USD"),
        "live": "live_price" in prices.attrs,
    }


def quarterly_market_features(prices: pd.DataFrame, period_ends: pd.Series) -> pd.DataFrame:
    """Price context aligned to each fiscal quarter end.

    Uses the last close on or before each period end (merge_asof backward), so a quarter
    never sees prices from after it closed.
    """
    daily = prices[["close"]].sort_index().reset_index()
    # pandas 3 keeps the resolution of the source (yfinance gives s, SEC dates give us);
    # merge_asof refuses mixed units, so both keys are normalised to ns.
    daily["date"] = daily["date"].astype("datetime64[ns]")
    daily["ret_63d"] = daily["close"].pct_change(63)
    daily["vol_63d"] = daily["close"].pct_change().rolling(63).std() * (252**0.5)
    ends = pd.DataFrame(
        {"period_end": pd.to_datetime(pd.Series(period_ends).to_numpy()).astype("datetime64[ns]")}
    ).sort_values("period_end")
    out = pd.merge_asof(ends, daily, left_on="period_end", right_on="date", direction="backward")
    return out.drop(columns="date").rename(
        columns={"close": "px_close", "ret_63d": "px_return_q", "vol_63d": "px_volatility_q"}
    )
