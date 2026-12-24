"""The text of a company's 10-Q / 10-K filings, split into the sections worth reading.

Pipeline: ticker -> CIK -> list of filings (SEC "submissions" API) -> the filing's main
HTML document -> plain text -> sections:

    10-K: Item 1 Business, Item 1A Risk Factors, Item 7 Management's Discussion (MD&A)
    10-Q: Part I Item 2 MD&A, Part II Item 1A Risk Factors

Finding a section: every filing repeats its headings in the table of contents, so a
heading such as "Item 1A. Risk Factors" appears at least twice. For each heading we
take every place it starts a line, measure how much text follows until the next
"Item ..." heading, and keep the longest one: the real section, not the contents line.

Everything downloaded goes through the disk cache, so a filing is fetched only once.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

from fin_engine.data import sec_edgar
from fin_engine.data.cache import DataCache

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accn}/{doc}"
FILING_INDEX_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accn}/"

FORMS = ("10-K", "10-Q")

# Separators that may sit between "Item 1A" and its title: dots, colons, dashes, table cells.
_SEP = r"[\s.:|\-–—]+"
_HEADINGS = {
    "business": rf"item\s*1{_SEP}business\b",
    "risk_factors": rf"item\s*1a{_SEP}risk\s+factors",
    "mdna_10k": rf"item\s*7{_SEP}management.{{0,3}}s\s+discussion",
    "mdna_10q": rf"item\s*2{_SEP}management.{{0,3}}s\s+discussion",
}
_ANY_ITEM = re.compile(r"^[\W_]*(part\s+[iv]+\W+)?item\s*\d{1,2}[a-c]?\b", re.I)
MAX_HEADING_CHARS = 160  # a heading line is short; longer lines are body text that mentions an Item
MIN_SECTION_CHARS = 200  # shorter "sections" are table-of-contents entries

SECTION_TITLES = {
    "business": "Business overview",
    "risk_factors": "Risk factors",
    "mdna": "Management's discussion and analysis (MD&A)",
}
SECTIONS_BY_FORM = {
    "10-K": [("business", "business"), ("risk_factors", "risk_factors"), ("mdna", "mdna_10k")],
    "10-Q": [("mdna", "mdna_10q"), ("risk_factors", "risk_factors")],
}


@dataclass
class Filing:
    """One 10-K or 10-Q, with the text of its key sections once loaded."""

    ticker: str
    company: str
    cik: int
    form: str  # "10-K" or "10-Q" (amendments are skipped)
    accession: str  # e.g. 0000320193-26-000105
    filing_date: str
    report_date: str  # end of the period the filing covers
    primary_document: str
    sections: dict[str, str] = field(default_factory=dict)  # key -> plain text

    @property
    def url(self) -> str:
        return ARCHIVE_URL.format(cik=self.cik, accn=self.accession.replace("-", ""), doc=self.primary_document)

    @property
    def label(self) -> str:
        """Short human name, e.g. 'AAPL 10-K for period ending 2026-09-26'."""
        return f"{self.ticker} {self.form} for period ending {self.report_date}"

    def section_chars(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.sections.items()}


# --------------------------------------------------------------------------- filing list
def list_filings(ticker: str, cache: DataCache | None = None, forms: tuple[str, ...] = FORMS) -> list[Filing]:
    """The company's 10-K and 10-Q filings, newest first (from the SEC submissions API)."""
    cache = cache if cache is not None else DataCache()
    cik = sec_edgar.ticker_to_cik(ticker, cache)
    url = SUBMISSIONS_URL.format(cik=cik)
    data = cache.json("sec_submissions", f"submissions_CIK{cik:010d}", lambda: sec_edgar._download_json(url))
    recent = data.get("filings", {}).get("recent", {})
    out = []
    for i, form in enumerate(recent.get("form", [])):
        if form not in forms:
            continue
        out.append(
            Filing(
                ticker=ticker.upper(),
                company=data.get("name", ticker.upper()),
                cik=cik,
                form=form,
                accession=recent["accessionNumber"][i],
                filing_date=recent["filingDate"][i],
                report_date=recent.get("reportDate", [""] * (i + 1))[i] or recent["filingDate"][i],
                primary_document=recent["primaryDocument"][i],
            )
        )
    out.sort(key=lambda f: f.filing_date, reverse=True)
    return out


def latest_filing(ticker: str, form: str | None = None, cache: DataCache | None = None) -> Filing:
    """Newest 10-K or 10-Q (or the newest of one `form`)."""
    filings = [f for f in list_filings(ticker, cache) if form is None or f.form == form]
    if not filings:
        raise ValueError(f"No {form or '10-K or 10-Q'} filings found for {ticker.upper()} at the SEC.")
    return filings[0]


def previous_filing(filing: Filing, cache: DataCache | None = None) -> Filing | None:
    """The filing of the same form just before `filing` (None if there is none)."""
    same = [f for f in list_filings(filing.ticker, cache) if f.form == filing.form and f.filing_date < filing.filing_date]
    return same[0] if same else None


# --------------------------------------------------------------------------- text
def load_sections(filing: Filing, cache: DataCache | None = None) -> Filing:
    """Download the filing (once; cached), convert it to text and fill `filing.sections`."""
    cache = cache if cache is not None else DataCache()
    name = f"{filing.ticker}_{filing.accession}"
    text = cache.text("sec_filings", name, lambda: html_to_text(sec_edgar._download_text(filing.url)))
    filing.sections = extract_sections(text, filing.form)
    if not filing.sections:
        raise ValueError(
            f"Could not find the Risk Factors or MD&A sections in {filing.label}. "
            f"You can read it at {filing.url}"
        )
    return filing


class _TextExtractor(HTMLParser):
    """HTML -> text with one line per paragraph/row. Table cells are joined with ' | '."""

    BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "section", "ul", "ol"}
    SKIP = {"script", "style", "head", "title", "ix:header"}  # ix:header holds hidden XBRL data

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    lines = []
    for raw in "".join(parser.parts).replace("\xa0", " ").splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        line = re.sub(r"^(\|\s*)+|(\s*\|)+$", "", line).strip()  # empty cells at the ends
        line = re.sub(r"(\|\s*){2,}", "| ", line)  # runs of empty cells
        if line:
            lines.append(line)
    return "\n".join(lines)


def extract_sections(text: str, form: str) -> dict[str, str]:
    """{section key: text} for the sections of `form` that could be found."""
    lines = text.splitlines()
    out = {}
    for key, heading in SECTIONS_BY_FORM.get(form, []):
        body = _longest_section(lines, re.compile(r"^[\W_]*" + _HEADINGS[heading], re.I))
        if body and len(body) >= MIN_SECTION_CHARS:
            out[key] = body
    return out


def _longest_section(lines: list[str], start: re.Pattern) -> str:
    best = ""
    for i, line in enumerate(lines):
        if len(line) > MAX_HEADING_CHARS:
            continue
        # A heading may be split over two lines: "Item 7." then "Management's Discussion ..."
        joined = line + " " + lines[i + 1] if len(line) < 20 and i + 1 < len(lines) else line
        if not (start.search(line) or start.search(joined)):
            continue
        end = len(lines)
        for j in range(i + 1, len(lines)):
            if len(lines[j]) <= MAX_HEADING_CHARS and _ANY_ITEM.search(lines[j]):
                end = j
                break
        body = "\n".join(lines[i:end])
        if len(body) > len(best):
            best = body
    return best
