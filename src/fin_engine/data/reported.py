"""The headline figures one filing reports: revenue, profit, EPS and cash flow.

The AI reads the filing's text sections (MD&A, risk factors, business), but the totals often
sit only in the financial statements, which are a separate part of the filing. The SEC
publishes those statements as structured data (XBRL "companyfacts"), tagged with the filing
each number came from, so this module picks the figures of *that* filing: the period it
covers and the same period a year earlier, exactly as filed.

Each figure is written as a full sentence with its period, so a quote of it makes sense alone.
"""

from __future__ import annotations

import logging

import pandas as pd

from fin_engine.config import XBRL_TAGS
from fin_engine.data import sec_edgar
from fin_engine.data.cache import DataCache
from fin_engine.data.filings import Filing

log = logging.getLogger(__name__)

# (label, unit, candidate tags in order of preference). "Revenues" goes first: it is the
# income statement's total where a company also reports revenue from contracts, a part of it.
FIGURES: list[tuple[str, str, list[str]]] = [
    ("Total revenue", "USD", ["Revenues", *(t for t in XBRL_TAGS["revenue"] if t != "Revenues")]),
    ("Gross profit", "USD", ["GrossProfit"]),
    ("Operating income", "USD", XBRL_TAGS["operating_income"]),
    ("Net income", "USD", XBRL_TAGS["net_income"]),
    ("Diluted earnings per share", "USD/shares", ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"]),
    ("Operating cash flow", "USD", XBRL_TAGS["operating_cash_flow"]),
    ("Capital expenditure", "USD", XBRL_TAGS["capex"]),
]
PERIODS = {3: "three months", 6: "six months", 9: "nine months", 12: "fiscal year"}
DATE_TOLERANCE_DAYS = 10  # 52/53-week years: period ends move by up to a week


def reported_figures(filing: Filing, cache: DataCache | None = None) -> str:
    """The filing's headline figures as text, or "" when the SEC data has none for it.

    Best effort: the SEC's structured data can lag a new filing by a short while, and the
    analysis still works from the filing's text without it.
    """
    try:
        return figures_text(sec_edgar.fetch_companyfacts(filing.ticker, cache), filing)
    except Exception as e:  # noqa: BLE001
        log.warning("No reported figures for %s: %s", filing.label, e)
        return ""


def figures_text(companyfacts: dict, filing: Filing) -> str:
    """One sentence per figure and period, e.g. "Total revenue for the three months ended
    2026-09-30 was $77.67 billion, up 18.4% from $65.59 billion a year earlier."."""
    found: dict[int, dict[str, tuple[float, float | None]]] = {}  # months -> label -> (now, a year earlier)
    for label, unit, tags in FIGURES:
        for tag in tags:
            for months, values in _filing_values(companyfacts, tag, unit, filing).items():
                found.setdefault(months, {}).setdefault(label, values)

    lines = []
    for months in sorted(found):
        figures = found[months]
        period = f"{PERIODS[months]} ended {filing.report_date}"
        lines += [_sentence(label, period, *figures[label]) for label, _, _ in FIGURES if label in figures]
        if "Operating cash flow" in figures and "Capital expenditure" in figures:
            (ocf, ocf_before), (capex, capex_before) = figures["Operating cash flow"], figures["Capital expenditure"]
            before = None if ocf_before is None or capex_before is None else ocf_before - capex_before
            lines.append(_sentence("Free cash flow (calculated: operating cash flow minus capital expenditure)", period, ocf - capex, before))
    return "\n".join(lines)


def _filing_values(companyfacts: dict, tag: str, unit: str, filing: Filing) -> dict[int, tuple[float, float | None]]:
    """{months covered: (value, value a year earlier or None)} for one tag, from this filing only."""
    node = companyfacts.get("facts", {}).get("us-gaap", {}).get(tag, {})
    facts = [f for f in node.get("units", {}).get(unit, []) if f.get("accn") == filing.accession and "start" in f]
    report_end = pd.Timestamp(filing.report_date)
    now: dict[int, float] = {}
    before: dict[int, float] = {}
    for f in facts:
        start, end = pd.Timestamp(f["start"]), pd.Timestamp(f["end"])
        months = round((end - start).days / 30.4)
        if months not in PERIODS:
            continue
        if abs((report_end - end).days) <= DATE_TOLERANCE_DAYS:
            now[months] = float(f["val"])
        elif abs((report_end - end).days - 365) <= DATE_TOLERANCE_DAYS:
            before[months] = float(f["val"])
    return {m: (v, before.get(m)) for m, v in now.items()}


def _sentence(label: str, period: str, value: float, before: float | None) -> str:
    per_share = "per share" in label
    text = f"{label} for the {period} was {_money(value, per_share)}"
    if before is None:
        return text + "."
    if before > 0 and value > 0:  # a % change from or to a loss means nothing
        change = value / before - 1
        move = "unchanged" if abs(change) < 0.0005 else f"{'up' if change > 0 else 'down'} {abs(change):.1%}"
        return f"{text}, {move} from {_money(before, per_share)} a year earlier."
    return f"{text}, compared with {_money(before, per_share)} a year earlier."


def _money(v: float, per_share: bool = False) -> str:
    sign, a = "-" if v < 0 else "", abs(v)
    if per_share:
        return f"{sign}${a:.2f}"
    return f"{sign}${a / 1e9:,.2f} billion" if a >= 1e9 else f"{sign}${a / 1e6:,.1f} million"
