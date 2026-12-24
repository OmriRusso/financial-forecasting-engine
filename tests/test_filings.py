"""Filing text: HTML -> plain text -> the right sections, without network access."""

import pytest

from fin_engine.data import filings, sec_edgar
from fin_engine.data.cache import DataCache

FILLER = "The Company designs, manufactures and markets smartphones and services. " * 8

# Shaped like a real inline-XBRL 10-K: hidden XBRL header, a table of contents whose rows
# repeat every heading, headings inside table cells, and one heading split over two lines.
TEN_K = f"""<html><head><title>aapl-20260926</title><style>p {{color: red}}</style></head><body>
<div style="display:none"><ix:header><ix:hidden>HIDDEN-XBRL-FACT 320193</ix:hidden></ix:header></div>
<table>
<tr><td>Item 1.</td><td>Business</td><td>1</td></tr>
<tr><td>Item 1A.</td><td>Risk Factors</td><td>5</td></tr>
<tr><td>Item 7.</td><td>Management&#8217;s Discussion and Analysis of Financial Condition</td><td>21</td></tr>
<tr><td>Item 7A.</td><td>Quantitative and Qualitative Disclosures About Market Risk</td><td>29</td></tr>
</table>
<div><span>PART I</span></div>
<div><span>Item 1.&#160;&#160;&#160;&#160;Business</span></div>
<p>{FILLER}</p>
<div><span>Item 1A.&#160;&#160;&#160;&#160;Risk Factors</span></div>
<p>The Company's operations and performance depend significantly on global and regional economic conditions. {FILLER}</p>
<p>See Item 7 of this Form 10-K for more on how these risks affected results, which is a long sentence that mentions another item in the middle of body text and should not end the section early.</p>
<div><span>Item 1B.&#160;&#160;&#160;&#160;Unresolved Staff Comments</span></div>
<p>None.</p>
<div><span>Item 7.</span></div>
<div><span>Management&#8217;s Discussion and Analysis of Financial Condition and Results of Operations</span></div>
<p>Total net sales increased 8% or $30.1 billion during 2026 compared to 2025. {FILLER}</p>
<table><tr><td>Net sales</td><td>$</td><td>416,161</td><td></td><td>$</td><td>391,035</td></tr></table>
<div><span>Item 7A.&#160;&#160;&#160;&#160;Quantitative and Qualitative Disclosures About Market Risk</span></div>
<p>Interest rate risk text.</p>
<script>var x = 1;</script>
</body></html>"""

TEN_Q = f"""<html><body>
<p>PART I &#8212; FINANCIAL INFORMATION</p>
<p>Item 1. Financial Statements</p><p>Tables.</p>
<p>Item 2. Management's Discussion and Analysis of Financial Condition and Results of Operations</p>
<p>Total net sales increased 6% compared to the same quarter in 2025. {FILLER}</p>
<p>Item 3. Quantitative and Qualitative Disclosures About Market Risk</p><p>None.</p>
<p>PART II &#8212; OTHER INFORMATION</p>
<p>Item 1A. Risk Factors</p>
<p>There have been no material changes to the Company's risk factors since the 2026 Form 10-K. {FILLER}</p>
<p>Item 2. Unregistered Sales of Equity Securities and Use of Proceeds</p><p>Buybacks.</p>
</body></html>"""


def test_html_to_text_drops_hidden_xbrl_scripts_and_styles():
    text = filings.html_to_text(TEN_K)
    assert "HIDDEN-XBRL-FACT" not in text
    assert "var x" not in text and "color: red" not in text
    assert "Item 1A. Risk Factors" in text  # &nbsp; runs become single spaces
    assert "Net sales | $ | 416,161 | $ | 391,035" in text  # table cells kept readable


def test_10k_sections_skip_the_table_of_contents():
    secs = filings.extract_sections(filings.html_to_text(TEN_K), "10-K")
    assert set(secs) == {"business", "risk_factors", "mdna"}
    assert secs["risk_factors"].startswith("Item 1A. Risk Factors")
    assert "global and regional economic conditions" in secs["risk_factors"]
    assert "mentions another item" in secs["risk_factors"]  # body text does not end a section
    assert "Unresolved Staff Comments" not in secs["risk_factors"]
    assert "Total net sales increased 8%" in secs["mdna"]  # heading split over two lines
    assert "Interest rate risk" not in secs["mdna"]
    assert "Risk Factors" not in secs["business"]


def test_10q_sections():
    secs = filings.extract_sections(filings.html_to_text(TEN_Q), "10-Q")
    assert set(secs) == {"mdna", "risk_factors"}
    assert "increased 6%" in secs["mdna"] and "Quantitative" not in secs["mdna"]
    assert "no material changes" in secs["risk_factors"] and "Buybacks" not in secs["risk_factors"]


SUBMISSIONS = {
    "name": "Apple Inc.",
    "filings": {
        "recent": {
            "form": ["8-K", "10-K", "10-Q", "10-K/A", "10-Q", "10-K"],
            "accessionNumber": ["a-8k", "0000320193-26-000105", "0000320193-26-000080", "a-10ka", "0000320193-26-000060", "0000320193-25-000100"],
            "filingDate": ["2026-11-20", "2026-10-31", "2026-08-01", "2026-07-01", "2026-05-02", "2025-11-01"],
            "reportDate": ["2026-11-20", "2026-09-26", "2026-06-27", "2025-09-27", "2026-03-28", "2025-09-27"],
            "primaryDocument": ["x.htm", "aapl-20260926.htm", "q3.htm", "a.htm", "q2.htm", "aapl-20250927.htm"],
        }
    },
}


@pytest.fixture
def fake_sec(monkeypatch):
    calls = {"html": 0}

    def fake_json(url):
        if url == sec_edgar.TICKER_MAP_URL:
            return {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}}
        assert "submissions/CIK0000320193.json" in url
        return SUBMISSIONS

    def fake_text(url):
        calls["html"] += 1
        return TEN_K if "aapl-2026" in url or "aapl-2025" in url else TEN_Q

    monkeypatch.setattr(sec_edgar, "_download_json", fake_json)
    monkeypatch.setattr(sec_edgar, "_download_text", fake_text)
    return calls


def test_list_latest_and_previous_filing(tmp_path, fake_sec):
    cache = DataCache(root=tmp_path)
    fs = filings.list_filings("aapl", cache)
    assert [f.form for f in fs] == ["10-K", "10-Q", "10-Q", "10-K"]  # 8-K and amendment skipped
    latest = filings.latest_filing("AAPL", cache=cache)
    assert latest.form == "10-K" and latest.report_date == "2026-09-26"
    assert latest.url == "https://www.sec.gov/Archives/edgar/data/320193/000032019326000105/aapl-20260926.htm"
    assert filings.previous_filing(latest, cache).accession == "0000320193-25-000100"
    assert filings.latest_filing("AAPL", "10-Q", cache).report_date == "2026-06-27"


def test_filing_is_downloaded_once_then_cached(tmp_path, fake_sec):
    cache = DataCache(root=tmp_path)
    f = filings.load_sections(filings.latest_filing("AAPL", cache=cache), cache)
    assert set(f.sections) == {"business", "risk_factors", "mdna"}
    again = filings.load_sections(filings.latest_filing("AAPL", cache=DataCache(root=tmp_path)), DataCache(root=tmp_path))
    assert again.sections == f.sections
    assert fake_sec["html"] == 1
    assert (tmp_path / "sec" / "AAPL_0000320193-26-000105.txt").exists()


def test_filing_without_sections_gives_a_clear_error(tmp_path, monkeypatch, fake_sec):
    monkeypatch.setattr(sec_edgar, "_download_text", lambda url: "<html><p>Nothing here</p></html>")
    cache = DataCache(root=tmp_path)
    with pytest.raises(ValueError, match="Could not find"):
        filings.load_sections(filings.latest_filing("AAPL", cache=cache), cache)


def test_cli_show_filing(tmp_path, monkeypatch, capsys, fake_sec):
    from fin_engine import cli

    monkeypatch.setattr("fin_engine.data.cache.CACHE_DIR", tmp_path)
    cli.main(["AAPL", "--show-filing"])
    out = capsys.readouterr().out
    assert "AAPL 10-K for period ending 2026-09-26" in out and "Risk factors" in out
    assert "previous 10-Q: AAPL 10-Q for period ending 2026-03-28" in out
