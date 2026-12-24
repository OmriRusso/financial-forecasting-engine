"""Wall Street consensus: the average analyst revenue estimate, from Yahoo Finance.

Sites such as TipRanks, Yahoo Finance and MarketBeat all show the same kind of number:
the average of the analysts who cover the stock. Yahoo publishes four of them for
revenue, which line up with what this engine forecasts:

    "0q"  current quarter  = the next quarter to be reported   (our next-quarter forecast)
    "+1q" the quarter after that
    "0y"  current fiscal year = the year the next quarter belongs to
    "+1y" next fiscal year

Showing them next to our forecast answers the obvious question "how does this compare
with the professionals?" without leaving the app. Analysts also use management's
guidance and their own channel checks, which a model of past numbers cannot see, so a
gap between the two is information, not necessarily an error.

Best effort: any failure returns an empty result and the rest of the run carries on.
"""

from __future__ import annotations

import logging
import math

from fin_engine.data.cache import DataCache

log = logging.getLogger(__name__)

PERIODS = ("0q", "+1q", "0y", "+1y")
PERIOD_NAMES = {"0q": "next quarter", "+1q": "quarter after", "0y": "current fiscal year", "+1y": "next fiscal year"}


def fetch_revenue_consensus(ticker: str, cache: DataCache | None = None) -> dict:
    """{'0q': {'avg', 'low', 'high', 'analysts'}, ...} in USD; {} if Yahoo has none."""
    try:
        if cache is None:
            return _download(ticker)
        return cache.json("consensus", f"{ticker.upper()}_revenue_estimate", lambda: _download(ticker))
    except Exception as e:  # noqa: BLE001 - consensus is optional context, never a reason to fail
        log.warning("No analyst consensus for %s: %s", ticker, e)
        return {}


def _download(ticker: str) -> dict:
    import yfinance as yf

    df = yf.Ticker(ticker).revenue_estimate
    if df is None or getattr(df, "empty", True):
        raise ValueError("Yahoo Finance has no revenue estimates for this ticker")
    out = {}
    for period in PERIODS:
        if period not in df.index:
            continue
        row = df.loc[period]
        entry = {
            "avg": _num(row.get("avg")),
            "low": _num(row.get("low")),
            "high": _num(row.get("high")),
            "analysts": _num(row.get("numberOfAnalysts")),
        }
        if entry["avg"]:
            out[period] = entry
    if not out:
        raise ValueError("Yahoo Finance returned an empty estimates table")
    return out


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


__all__ = ["PERIODS", "PERIOD_NAMES", "fetch_revenue_consensus"]
