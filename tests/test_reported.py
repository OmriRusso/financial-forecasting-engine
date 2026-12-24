"""Headline figures of one filing, taken from the SEC's structured data."""

from fin_engine.analysis.llm import FilingAnalyst
from fin_engine.data import sec_edgar
from fin_engine.data.cache import DataCache
from fin_engine.data.filings import Filing
from fin_engine.data.reported import figures_text, reported_figures
from test_llm import FakeClient

ACCN = "0000789019-27-000010"


def _filing(form="10-Q", report="2026-12-31", accession=ACCN):
    return Filing("MSFT", "Microsoft", 789019, form, accession, "2027-01-28", report, "msft.htm", sections={"mdna": "Cloud grew."})


def _fact(start, end, val, accn=ACCN):
    return {"start": start, "end": end, "val": val, "accn": accn, "form": "10-Q", "filed": "2027-01-28"}


def _facts(tags, unit="USD"):
    return {"facts": {"us-gaap": {t: {"units": {("USD/shares" if "PerShare" in t else unit): f}} for t, f in tags.items()}}}


Q, Q_BEFORE = ("2026-10-01", "2026-12-31"), ("2025-10-01", "2025-12-31")
H1, H1_BEFORE = ("2026-07-01", "2026-12-31"), ("2025-07-01", "2025-12-31")


def test_quarter_and_year_to_date_figures_with_last_years():
    text = figures_text(
        _facts({
            "RevenueFromContractWithCustomerExcludingAssessedTax": [_fact(*Q, 80e9), _fact(*Q_BEFORE, 64e9), _fact(*H1, 150e9)],
            "NetIncomeLoss": [_fact(*Q, 24e9), _fact(*Q_BEFORE, 25e9)],
            "EarningsPerShareDiluted": [_fact(*Q, 3.2), _fact(*Q_BEFORE, 3.2)],
            "NetCashProvidedByUsedInOperatingActivities": [_fact(*H1, 60e9), _fact(*H1_BEFORE, 50e9)],
            "PaymentsToAcquirePropertyPlantAndEquipment": [_fact(*H1, 40e9), _fact(*H1_BEFORE, 30e9)],
        }),
        _filing(),
    )
    assert text.splitlines() == [
        "Total revenue for the three months ended 2026-12-31 was $80.00 billion, up 25.0% from $64.00 billion a year earlier.",
        "Net income for the three months ended 2026-12-31 was $24.00 billion, down 4.0% from $25.00 billion a year earlier.",
        "Diluted earnings per share for the three months ended 2026-12-31 was $3.20, unchanged from $3.20 a year earlier.",
        "Total revenue for the six months ended 2026-12-31 was $150.00 billion.",
        "Operating cash flow for the six months ended 2026-12-31 was $60.00 billion, up 20.0% from $50.00 billion a year earlier.",
        "Capital expenditure for the six months ended 2026-12-31 was $40.00 billion, up 33.3% from $30.00 billion a year earlier.",
        "Free cash flow (calculated: operating cash flow minus capital expenditure) for the six months ended 2026-12-31 "
        "was $20.00 billion, unchanged from $20.00 billion a year earlier.",
    ]


def test_only_this_filings_numbers_are_used():
    text = figures_text(_facts({"NetIncomeLoss": [_fact(*Q, 1e9, accn="another"), _fact(*Q_BEFORE, 2e9)]}), _filing())
    assert text == ""  # another filing's quarter, and this filing's comparative alone, say nothing about the period


def test_total_revenues_win_over_contract_revenue_alone():
    tags = {"RevenueFromContractWithCustomerExcludingAssessedTax": [_fact(*Q, 70e9)], "Revenues": [_fact(*Q, 80e9)]}
    assert figures_text(_facts(tags), _filing()) == "Total revenue for the three months ended 2026-12-31 was $80.00 billion."


def test_52_53_week_year_and_losses():
    # 53 weeks this year against 52 last year; a loss gets no percentage.
    facts = _facts({"NetIncomeLoss": [_fact("2026-09-27", "2027-10-02", -5e6), _fact("2025-09-28", "2026-09-26", 3e6)]})
    text = figures_text(facts, _filing("10-K", "2027-10-02"))
    assert text == "Net income for the fiscal year ended 2027-10-02 was -$5.0 million, compared with $3.0 million a year earlier."


def test_missing_sec_data_leaves_the_summary_working(tmp_path, monkeypatch):
    def refuse(ticker, cache=None):
        raise sec_edgar.DataAccessError("refused")

    monkeypatch.setattr(sec_edgar, "fetch_companyfacts", refuse)
    assert reported_figures(_filing()) == ""


def test_summary_sends_figures_after_the_cached_filing(tmp_path):
    fake = FakeClient()
    a = FilingAnalyst(client=fake, cache=DataCache(root=tmp_path))
    figures = "Total revenue for the three months ended 2026-12-31 was $80.00 billion."
    a.summarize(_filing(), figures=figures)
    mdna, reported, task = fake.calls[0]["messages"][0]["content"]
    assert mdna["cache_control"] == {"type": "ephemeral"} and "cache_control" not in reported
    assert reported["source"]["data"] == figures and reported["citations"] == {"enabled": True}
    assert "Reported figures" in reported["title"] and "'Reported figures'" in task["text"]
    a.summarize(_filing())  # without figures: a different request, so a new answer
    assert len(fake.calls) == 2 and "Reported figures" not in fake.calls[1]["messages"][0]["content"][-1]["text"]
