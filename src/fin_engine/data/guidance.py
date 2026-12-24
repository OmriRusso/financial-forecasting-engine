"""Management's revenue guidance, read from the earnings press releases filed with the SEC.

Why: analysts start their next-quarter estimate from what management said to expect
("Revenue is expected to be $130.0 billion, plus or minus 3%"), then adjust it. A
model that only sees past revenue cannot know about a slowdown management announced,
which is the main reason pure time-series forecasts drift away from the consensus for
fast-changing companies such as Nvidia.

Where it is: each quarterly results announcement is filed as an 8-K with Item 2.02
("Results of Operations and Financial Condition"); the press release itself is exhibit
99.1. The "Outlook" paragraph of that release holds the guidance for the quarter that
is under way when the release comes out.

Pipeline: SEC filing list -> the latest 8-Ks with Item 2.02 -> the filing index page ->
exhibit 99.1 -> plain text -> the sentence that guides revenue -> low / high / midpoint.
Everything goes through the disk cache (a filed document never changes).

Limits, stated in the app: some companies (Apple, Microsoft) give guidance only on the
earnings call, not in the release, so nothing is found for them. Only revenue guidance
for the next quarter is read; full-year and segment guidance are ignored.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass

import pandas as pd

from fin_engine.data import sec_edgar
from fin_engine.data.cache import DataCache
from fin_engine.data.filings import SUBMISSIONS_URL, html_to_text

log = logging.getLogger(__name__)

INDEX_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accn_nodash}/{accn}-index.htm"
DOC_URL = "https://www.sec.gov{href}"
MAX_RELEASES = 16  # 4 years of quarters: enough for the test window, the ensemble's validation window and the next quarter

_NUM = r"(\d[\d,]*(?:\.\d+)?)"
_UNIT = r"(billion|million|bn|mn)"
_MONEY = rf"\$\s?{_NUM}\s*{_UNIT}"
_RANGE = re.compile(rf"\$\s?{_NUM}\s*{_UNIT}?\s*(?:to|and|-|–|—|through)\s*\$\s?{_NUM}\s*{_UNIT}", re.I)
_PLUS_MINUS = re.compile(rf"{_MONEY}[^.$%]{{0,40}}?(?:plus\s+or\s+minus|\+/-|±)\s*(?:\$\s?{_NUM}\s*{_UNIT}?|{_NUM}\s*%)", re.I)
_SINGLE = re.compile(rf"(?:approximately|about|of|be|to)\s+{_MONEY}", re.I)
_SUBJECT = re.compile(r"\b(revenue|revenues|net sales|total sales|sales)\b", re.I)
_VERB = re.compile(r"\b(expect|expects|expected|anticipate|anticipates|outlook|guidance|forecast|project|projects|projected)\b", re.I)
_NOT_QUARTER = re.compile(r"full[\s-]year|fiscal year|for the year|annual|\bsegment\b|data center revenue", re.I)
_PAST = re.compile(r"\b(was|were|grew|increased|decreased|declined|rose|compared|exceeded|above|below)\b", re.I)
_SCALE = {"billion": 1e9, "bn": 1e9, "million": 1e6, "mn": 1e6}


@dataclass
class Guidance:
    """One company's revenue outlook from one press release (USD)."""

    filed: str  # filing date of the 8-K (YYYY-MM-DD)
    accession: str
    url: str  # the press release, for the Data tab
    low: float
    high: float
    sentence: str  # the sentence the numbers were read from

    @property
    def mid(self) -> float:
        return (self.low + self.high) / 2


def _to_usd(num: str, unit: str | None) -> float:
    return float(num.replace(",", "")) * _SCALE[(unit or "billion").lower()]


def parse_revenue_guidance(text: str) -> tuple[float, float, str] | None:
    """(low, high, sentence) of the next-quarter revenue guidance in a press release, or None."""
    # One paragraph per line (html_to_text); sentences end at ". " so "$130.0" stays whole.
    sentences = [s.strip() for line in text.splitlines() for s in re.split(r"(?<=[.;])\s+", line)]
    sentences = [
        s
        for s in sentences
        if len(s) <= 400 and _SUBJECT.search(s) and _VERB.search(s) and not _NOT_QUARTER.search(s) and not _PAST.search(s)
    ]  # drops full-year / segment outlooks and past results
    # A sentence with a range ("plus or minus 2%", "$X to $Y") beats a bare number such as a
    # headline "revenue outlook of $11.00 billion" that repeats it without the range.
    for s in sentences:
        m = _RANGE.search(s)
        if m:
            unit = m.group(4)
            lo, hi = _to_usd(m.group(1), m.group(2) or unit), _to_usd(m.group(3), unit)
            if 0 < lo <= hi:
                return lo, hi, s
        m = _PLUS_MINUS.search(s)
        if m:
            mid = _to_usd(m.group(1), m.group(2))
            if m.group(5):  # plus or minus N%
                band = mid * float(m.group(5)) / 100
            else:  # plus or minus $N million
                band = _to_usd(m.group(3), m.group(4) or m.group(2))
            if mid > 0 and band < mid:
                return mid - band, mid + band, s
    for s in sentences:
        m = _SINGLE.search(s)
        if m:
            v = _to_usd(m.group(1), m.group(2))
            if v > 0:
                return v, v, s
    return None


def exhibit_href(index_html: str) -> str | None:
    """Link to exhibit 99.1 (else the first EX-99) in a filing's index page."""
    best = None
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", index_html, re.I | re.S):
        kind = re.search(r">\s*(EX-99[.\d]*)\s*<", row, re.I)
        href = re.search(r'href="(/Archives/[^"]+\.html?)"', row, re.I)
        if not (kind and href):
            continue
        if kind.group(1).upper() in ("EX-99.1", "EX-99.01"):
            return href.group(1)
        best = best or href.group(1)
    return best


def earnings_releases(ticker: str, cache: DataCache, limit: int = MAX_RELEASES) -> list[dict]:
    """The newest 8-Ks that announce quarterly results (Item 2.02), newest first."""
    cik = sec_edgar.ticker_to_cik(ticker, cache)
    url = SUBMISSIONS_URL.format(cik=cik)
    data = cache.json("sec_submissions", f"submissions_CIK{cik:010d}", lambda: sec_edgar._download_json(url))
    recent = data.get("filings", {}).get("recent", {})
    items = recent.get("items") or []
    out = []
    for i, form in enumerate(recent.get("form", [])):
        if form != "8-K" or i >= len(items) or "2.02" not in str(items[i]):
            continue
        out.append({"cik": cik, "accession": recent["accessionNumber"][i], "filed": recent["filingDate"][i]})
    out.sort(key=lambda r: r["filed"], reverse=True)
    return out[:limit]


def fetch_guidance(ticker: str, cache: DataCache | None = None, limit: int = MAX_RELEASES) -> list[Guidance]:
    """Revenue guidance from the company's recent earnings releases (oldest first).

    Releases without a readable revenue outlook are skipped; a download problem stops the
    search but keeps what was found so far.
    """
    cache = cache if cache is not None else DataCache()
    found = []
    for rel in earnings_releases(ticker, cache, limit):
        accn = rel["accession"]
        try:
            index_url = INDEX_URL.format(cik=rel["cik"], accn_nodash=accn.replace("-", ""), accn=accn)
            index_html = cache.text("sec_8k", f"{ticker.upper()}_{accn}_index", lambda u=index_url: sec_edgar._download_text(u))
            href = exhibit_href(index_html)
            if not href:
                continue
            doc_url = DOC_URL.format(href=href)
            text = cache.text("sec_8k", f"{ticker.upper()}_{accn}_ex99", lambda u=doc_url: html_to_text(sec_edgar._download_text(u)))
        except Exception as e:  # noqa: BLE001 - guidance is optional
            log.warning("Stopped reading %s earnings releases at %s: %s", ticker, accn, e)
            break
        parsed = parse_revenue_guidance(text)
        if parsed:
            lo, hi, sentence = parsed
            found.append(Guidance(rel["filed"], accn, doc_url, lo, hi, sentence))
    return sorted(found, key=lambda g: g.filed)


def guidance_by_quarter(guidance: list[Guidance], period_ends: list[pd.Timestamp], actuals: pd.Series | None = None) -> pd.DataFrame:
    """Assign each release's outlook to the quarter it guides.

    A release published on date d guides the quarter that is under way on d: the first
    quarter end after d (and no more than ~4 months after it). A value far from the
    company's revenue in the quarter before (below half or over twice) is treated as a
    misread and dropped. Returns columns period_end, low, high, mid, filed, url, sentence.
    """
    ends = sorted(pd.Timestamp(p) for p in period_ends)
    rows = []
    for g in guidance:
        filed = pd.Timestamp(g.filed)
        target = next((p for p in ends if p > filed), None)
        if target is None or (target - filed).days > 125:
            continue
        before = actuals[actuals.index < target].dropna() if actuals is not None else pd.Series(dtype=float)
        if len(before) and not (before.iloc[-1] / 2 <= g.mid <= before.iloc[-1] * 2):
            log.warning("Ignoring guidance %s from %s: far from recent revenue", g.mid, g.filed)
            continue
        rows.append({"period_end": target, **asdict(g), "mid": g.mid})
    cols = ["period_end", "low", "high", "mid", "filed", "url", "sentence"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows).drop_duplicates("period_end", keep="last")
    return df[cols].sort_values("period_end").reset_index(drop=True)


__all__ = ["Guidance", "exhibit_href", "fetch_guidance", "guidance_by_quarter", "parse_revenue_guidance"]
