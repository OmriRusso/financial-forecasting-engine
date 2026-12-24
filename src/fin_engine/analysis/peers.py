"""Side-by-side numbers for a company and its peers, computed from SEC filings.

The numbers come from the same quarterly data the forecasting engine uses, so the
comparison is exact and reproducible; the LLM only writes the commentary on top.
Trailing-twelve-month (TTM) figures sum the last 4 quarters, which evens out
seasonality and the different fiscal calendars (Apple's year ends in September,
Microsoft's in June, Google's in December).
"""

from __future__ import annotations

import pandas as pd

from fin_engine.data import sec_edgar
from fin_engine.data.cache import DataCache
from fin_engine.features.normalize import to_quarterly_panel

# Suggested peers for well-known tickers; any ticker can be typed in the app instead.
DEFAULT_PEERS = {
    "AAPL": ["MSFT", "GOOGL"],
    "MSFT": ["AAPL", "GOOGL"],
    "GOOGL": ["MSFT", "META"],
    "GOOG": ["MSFT", "META"],
    "META": ["GOOGL", "SNAP"],
    "AMZN": ["WMT", "MSFT"],
    "NVDA": ["AMD", "INTC"],
    "AMD": ["NVDA", "INTC"],
    "INTC": ["AMD", "NVDA"],
    "TSLA": ["GM", "F"],
    "NFLX": ["DIS", "WBD"],
    "KO": ["PEP", "KDP"],
    "PEP": ["KO", "KDP"],
    "JPM": ["BAC", "WFC"],
    "WMT": ["COST", "TGT"],
}

COLUMNS = {
    "latest_quarter_end": "Latest quarter end",
    "revenue_q": "Revenue (latest quarter)",
    "revenue_yoy": "Revenue growth vs same quarter last year",
    "revenue_ttm": "Revenue (last 12 months)",
    "operating_margin_ttm": "Operating margin (last 12 months)",
    "net_margin_ttm": "Net margin (last 12 months)",
    "fcf_margin_ttm": "Free cash flow margin (last 12 months)",
}


def suggested_peers(ticker: str) -> list[str]:
    return DEFAULT_PEERS.get(ticker.upper(), [])


def company_snapshot(panel: pd.DataFrame) -> dict:
    """Latest-quarter and TTM figures from one company's quarterly panel."""
    last4 = panel.tail(4)
    rev = panel.get("revenue")
    out: dict = {"latest_quarter_end": str(panel.index[-1].date())}
    if rev is None or rev.dropna().empty:
        return out
    out["revenue_q"] = float(rev.iloc[-1])
    if len(panel) >= 5:
        gap = (panel.index[-1] - panel.index[-5]).days
        prev = rev.iloc[-5]
        if 330 <= gap <= 400 and prev and not pd.isna(prev):
            out["revenue_yoy"] = float(rev.iloc[-1] / prev - 1)
    if len(last4) == 4 and last4["revenue"].notna().all():
        ttm_rev = float(last4["revenue"].sum())
        out["revenue_ttm"] = ttm_rev
        for col, name in [("operating_income", "operating_margin_ttm"), ("net_income", "net_margin_ttm"), ("free_cash_flow", "fcf_margin_ttm")]:
            if col in last4 and last4[col].notna().all() and ttm_rev:
                out[name] = float(last4[col].sum() / ttm_rev)
    return out


def peer_table(tickers: list[str], cache: DataCache | None = None) -> tuple[pd.DataFrame, list[str]]:
    """One row per ticker (index) with the COLUMNS above, plus problems found per ticker."""
    cache = cache if cache is not None else DataCache()
    rows, problems = {}, []
    for t in dict.fromkeys(x.strip().upper() for x in tickers if x.strip()):
        try:
            panel = to_quarterly_panel(sec_edgar.fetch_fundamentals(t, cache))
            rows[t] = company_snapshot(panel)
        except sec_edgar.DataAccessError:
            raise  # missing SEC contact or no internet: same fix for every ticker
        except Exception as e:  # unknown ticker or no usable data: skip it, say why
            problems.append(f"{t}: {e}")
    table = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=list(COLUMNS))
    table.index.name = "ticker"
    return table, problems


def table_as_text(table: pd.DataFrame) -> str:
    """Readable table for the prompt: $ in billions, ratios in %."""

    def fmt(col: str, v) -> str:
        if v is None or pd.isna(v):
            return "n/a"
        if col == "latest_quarter_end":
            return str(v)
        if col.endswith(("_yoy", "margin_ttm")):
            return f"{v:.1%}"
        return f"${v / 1e9:,.2f}B"

    header = "| Ticker | " + " | ".join(COLUMNS.values()) + " |"
    lines = [header, "|" + "---|" * (len(COLUMNS) + 1)]
    for t, row in table.iterrows():
        lines.append(f"| {t} | " + " | ".join(fmt(c, row[c]) for c in COLUMNS) + " |")
    return "\n".join(lines)
