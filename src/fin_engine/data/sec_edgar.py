"""Quarterly fundamentals from SEC EDGAR's free XBRL "companyfacts" API.

Pipeline: ticker -> CIK -> companyfacts JSON -> one tidy quarterly series per metric.

The hard part is that filings don't report clean quarters:
* 10-Qs often report cash-flow items year-to-date (6 or 9 months), not per quarter.
* Q4 is never filed on its own; it only exists inside the 10-K's full-year number.
* The same fact is repeated in later filings (comparatives, restatements).
`quarterize_facts` resolves all three by deduplicating on the period, keeping the
latest filing, and differencing cumulative periods that share a start date.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
import requests

from fin_engine.config import SEC_USER_AGENT, XBRL_TAGS
from fin_engine.data.cache import DataCache

log = logging.getLogger(__name__)

TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

QUARTER_DAYS = (80, 100)  # a reported duration within this range counts as one quarter


class DataAccessError(RuntimeError):
    """A data source refused or could not be reached; the message says what to do."""


CONTACT_HELP = (
    "Save your name and email once with:\n"
    '    fin-engine --set-contact "Your Name your.email@example.com"\n'
    "(in the web app: Advanced > SEC contact). The SEC only uses it to identify the tool."
)


def _download_json(url: str) -> Any:
    return _request(url).json()


def _download_text(url: str) -> str:
    """A filing document (HTML) as text."""
    resp = _request(url)
    resp.encoding = resp.encoding or "utf-8"
    return resp.text


def _request(url: str) -> requests.Response:
    if "@" not in SEC_USER_AGENT:
        raise DataAccessError("The SEC needs a contact name and email before it sends data.\n" + CONTACT_HELP)
    try:
        resp = requests.get(url, headers={"User-Agent": SEC_USER_AGENT}, timeout=30)
    except requests.RequestException as e:
        raise DataAccessError(f"Could not reach the SEC ({type(e).__name__}). Check your internet connection.") from e
    if resp.status_code == 403:
        raise DataAccessError(
            "The SEC refused the request (403 Forbidden). This usually means the contact is missing "
            "or not a real name and email, or too many requests were sent in a short time.\n" + CONTACT_HELP
        )
    resp.raise_for_status()
    return resp


def _get_json(url: str, kind: str, name: str, cache: DataCache | None) -> Any:
    if cache is None:
        return _download_json(url)
    return cache.json(kind, name, lambda: _download_json(url))


def ticker_to_cik(ticker: str, cache: DataCache | None = None) -> int:
    table = _get_json(TICKER_MAP_URL, "sec_tickers", "company_tickers", cache)
    for row in table.values():
        if row["ticker"].upper() == ticker.upper():
            return int(row["cik_str"])
    raise ValueError(f"Ticker {ticker!r} not found in SEC ticker list")


def company_title(ticker: str, cache: DataCache | None = None) -> str | None:
    """Company name as the SEC lists it, e.g. 'Apple Inc.' (None if the ticker is unknown)."""
    table = _get_json(TICKER_MAP_URL, "sec_tickers", "company_tickers", cache)
    for row in table.values():
        if row["ticker"].upper() == ticker.upper():
            return str(row["title"])
    return None


def fetch_companyfacts(ticker: str, cache: DataCache | None = None) -> dict:
    cik = ticker_to_cik(ticker, cache)
    return _get_json(COMPANYFACTS_URL.format(cik=cik), "sec_facts", f"companyfacts_CIK{cik:010d}", cache)


def _facts_frame(companyfacts: dict, tag: str) -> pd.DataFrame | None:
    """All USD duration facts for one us-gaap tag, as a DataFrame (or None)."""
    node = companyfacts.get("facts", {}).get("us-gaap", {}).get(tag)
    if not node or "USD" not in node.get("units", {}):
        return None
    df = pd.DataFrame(node["units"]["USD"])
    if "start" not in df.columns:  # instant (balance-sheet) facts have no start
        return None
    df = df[df["form"].isin(["10-Q", "10-K", "10-Q/A", "10-K/A"])].copy()
    if df.empty:
        return None
    df["start"] = pd.to_datetime(df["start"])
    df["end"] = pd.to_datetime(df["end"])
    df["filed"] = pd.to_datetime(df["filed"])
    df["tag"] = tag
    return df


def quarterize_facts(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw XBRL duration facts into one value per fiscal quarter.

    Returns columns: period_end, value, derived (True if computed by differencing),
    source_form, filed, accn, tag. Rows are sorted by period_end.
    """
    # Same (start, end) period appears in many filings: keep the most recently filed.
    df = (
        df.sort_values("filed")
        .drop_duplicates(subset=["start", "end"], keep="last")
        .assign(days=lambda d: (d["end"] - d["start"]).dt.days)
    )
    by_period = {(r.start, r.end): r for r in df.itertuples(index=False)}

    quarters: dict[pd.Timestamp, dict] = {}
    lo, hi = QUARTER_DAYS
    for r in df.itertuples(index=False):
        if lo <= r.days <= hi:
            quarters[r.end] = _row(r.end, r.val, False, r)

    # Cumulative facts (YTD or full year): subtract the shorter cumulative fact that
    # shares the same start date and ends roughly one quarter earlier.
    for r in df.itertuples(index=False):
        if r.days <= hi or r.end in quarters:
            continue
        for (start, end), prev in by_period.items():
            gap = (r.end - end).days
            if start == r.start and lo <= gap <= hi:
                quarters[r.end] = _row(r.end, r.val - prev.val, True, r)
                break

    out = pd.DataFrame(quarters.values())
    if out.empty:
        return out
    return out.sort_values("period_end").reset_index(drop=True)


def _row(end, value, derived, r) -> dict:
    return {
        "period_end": end,
        "value": float(value),
        "derived": derived,
        "source_form": r.form,
        "filed": r.filed,
        "accn": r.accn,
        "tag": r.tag,
    }


def extract_metric(companyfacts: dict, metric: str) -> pd.DataFrame:
    """Quarterly series for one metric, merging across its candidate tags.

    Companies change tags over time, so we take each quarter from the highest-priority
    tag that reports it rather than picking a single tag for the whole history.
    """
    frames = []
    for priority, tag in enumerate(XBRL_TAGS[metric]):
        raw = _facts_frame(companyfacts, tag)
        if raw is None:
            continue
        q = quarterize_facts(raw)
        if not q.empty:
            frames.append(q.assign(priority=priority))
    if not frames:
        log.warning("No XBRL data found for metric %s", metric)
        return pd.DataFrame(columns=["period_end", "value", "derived", "source_form", "filed", "accn", "tag"])
    merged = (
        pd.concat(frames)
        .sort_values(["period_end", "priority"])
        .drop_duplicates("period_end", keep="first")
        .drop(columns="priority")
    )
    return merged.assign(metric=metric).reset_index(drop=True)


def fetch_fundamentals(ticker: str, cache: DataCache | None = None) -> pd.DataFrame:
    """Long-format audit table: one row per (metric, quarter) with its source filing."""
    facts = fetch_companyfacts(ticker, cache)
    tables = [extract_metric(facts, m) for m in XBRL_TAGS]
    out = pd.concat([t for t in tables if not t.empty], ignore_index=True)
    out["cik"] = facts.get("cik")
    return out
