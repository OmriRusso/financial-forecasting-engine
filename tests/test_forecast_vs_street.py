"""Fiscal quarter names, the next-year horizon, management guidance and the analyst consensus."""

import sys
import types

import numpy as np
import pandas as pd
import pytest

from fin_engine import pipeline
from fin_engine.config import RunConfig
from fin_engine.data import consensus, guidance, sample, sec_edgar
from fin_engine.data.cache import DataCache
from fin_engine.fiscal import FiscalCalendar

REAL_CONSENSUS_DOWNLOAD = consensus._download  # captured before conftest swaps it for an offline stub

APPLE, NVIDIA, MICROSOFT, CALENDAR = FiscalCalendar(9, 26), FiscalCalendar(1, 25), FiscalCalendar(6, 30), FiscalCalendar()


# --------------------------------------------------------------------------- fiscal calendar
@pytest.mark.parametrize(
    "cal, end, label",
    [
        (APPLE, "2026-12-26", "FY Q1 2027 (Oct–Dec 2026)"),  # Apple's holiday quarter opens its fiscal year
        (APPLE, "2026-09-26", "FY Q4 2026 (Jul–Sep 2026)"),
        (APPLE, "2022-09-24", "FY Q4 2022 (Jul–Sep 2022)"),  # 52/53-week year ending a few days early
        (NVIDIA, "2027-01-24", "FY Q4 2027 (Nov 2026–Jan 2027)"),
        (NVIDIA, "2027-01-31", "FY Q4 2027 (Nov 2026–Jan 2027)"),  # 14-week quarter
        (NVIDIA, "2026-10-25", "FY Q3 2027 (Aug–Oct 2026)"),
        (MICROSOFT, "2026-12-31", "FY Q2 2027 (Oct–Dec 2026)"),
        (CALENDAR, "2026-03-31", "FY Q1 2026 (Jan–Mar 2026)"),
    ],
)
def test_fiscal_labels_match_how_companies_name_quarters(cal, end, label):
    assert cal.long_label(end) == label


def test_fiscal_year_end_is_read_from_10k_quarters():
    f = pd.DataFrame(
        {
            "period_end": pd.to_datetime(["2025-09-27", "2025-12-27", "2026-03-28", "2026-09-26"]),
            "source_form": ["10-K", "10-Q", "10-Q", "10-K"],
        }
    )
    assert FiscalCalendar.from_fundamentals(f) == APPLE
    assert FiscalCalendar.from_fundamentals(sample.sample_fundamentals()).is_calendar  # no 10-K rows: calendar year


# --------------------------------------------------------------------------- reading guidance
@pytest.mark.parametrize(
    "text, low, high",
    [
        ("Outlook\nNVIDIA's outlook for the fourth quarter of fiscal 2027 is as follows:\nRevenue is expected to be $130.0 billion, plus or minus 3%.", 126.1e9, 133.9e9),
        ("For the fourth quarter of 2026, AMD expects revenue to be approximately $9.6 billion, plus or minus $300 million.", 9.3e9, 9.9e9),
        ("Net sales are expected to be between $206.0 billion and $213.0 billion, or to grow between 10% and 14%.", 206e9, 213e9),
        ("For the first quarter, the company expects revenue of $11.7 to $12.7 billion.", 11.7e9, 12.7e9),
        # Nvidia May 2023: a headline bullet repeats the number without the range; the range wins
        ("•Second quarter fiscal 2024 revenue outlook of $11.00 billion\nOutlook\n•Revenue is expected to be $11.00 billion, plus or minus 2%.", 10.78e9, 11.22e9),
    ],
)
def test_parse_revenue_guidance(text, low, high):
    lo, hi, sentence = guidance.parse_revenue_guidance(text)
    assert lo == pytest.approx(low) and hi == pytest.approx(high)
    assert "$" in sentence


@pytest.mark.parametrize(
    "text",
    [
        "Revenue for the third quarter was a record $115.8 billion, above the outlook of $110.0 billion.",  # a past result
        "For the full year, we expect revenue of approximately $420 billion.",  # annual, not next quarter
        "Gross margins are expected to be 71.0% to 72.0%.",  # no revenue number
        "Data Center revenue is expected to be $110 billion.",  # segment only
    ],
)
def test_parse_revenue_guidance_ignores_other_numbers(text):
    assert guidance.parse_revenue_guidance(text) is None


INDEX_HTML = """<table class="tableFile">
<tr><th>Seq</th><th>Description</th><th>Document</th><th>Type</th></tr>
<tr><td>1</td><td>8-K</td><td><a href="/Archives/edgar/data/1045810/000104581026000101/nvda-20261119.htm">nvda-20261119.htm</a></td><td>8-K</td></tr>
<tr><td>2</td><td>PRESS RELEASE</td><td><a href="/Archives/edgar/data/1045810/000104581026000101/q3fy27pr.htm">q3fy27pr.htm</a></td><td>EX-99.1</td></tr>
<tr><td>3</td><td>CFO COMMENTARY</td><td><a href="/Archives/edgar/data/1045810/000104581026000101/q3fy27cfo.htm">q3fy27cfo.htm</a></td><td>EX-99.2</td></tr>
</table>"""


def test_exhibit_991_is_found_in_the_filing_index():
    assert guidance.exhibit_href(INDEX_HTML) == "/Archives/edgar/data/1045810/000104581026000101/q3fy27pr.htm"


def _release(mid_bn: float) -> str:
    return f"<html><body><p>Outlook</p><ul><li>Revenue is expected to be ${mid_bn:.1f} billion, plus or minus 2%.</li></ul></body></html>"


def test_fetch_guidance_reads_each_earnings_release(tmp_path, monkeypatch):
    submissions = {
        "name": "NVIDIA",
        "filings": {
            "recent": {
                "form": ["8-K", "10-Q", "8-K", "8-K"],
                "items": ["2.02,9.01", "", "5.07", "2.02,9.01"],
                "accessionNumber": ["0001-26-000101", "q", "0001-26-000090", "0001-26-000075"],
                "filingDate": ["2026-11-19", "2026-11-19", "2026-06-30", "2026-08-27"],
                "reportDate": ["2026-11-19", "2026-10-25", "2026-06-30", "2026-08-27"],
                "primaryDocument": ["a.htm", "b.htm", "c.htm", "d.htm"],
            }
        },
    }
    fetched = []

    def fake_json(url):
        if url == sec_edgar.TICKER_MAP_URL:
            return {"0": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"}}
        return submissions

    def fake_text(url):
        fetched.append(url)
        if url.endswith("-index.htm"):
            return INDEX_HTML
        return _release(130.0 if "0001-26-000101-index" in fetched[-2] else 110.0)  # fetched[-2]: this release's index

    monkeypatch.setattr(sec_edgar, "_download_json", fake_json)
    monkeypatch.setattr(sec_edgar, "_download_text", fake_text)
    found = guidance.fetch_guidance("NVDA", DataCache(root=tmp_path))
    assert [g.filed for g in found] == ["2026-08-27", "2026-11-19"]  # Item 5.07 (a vote) skipped, oldest first
    assert found[-1].mid == pytest.approx(130e9) and found[-1].low == pytest.approx(127.4e9)
    assert "0001-26-000101-index.htm" in fetched[0]
    n = len(fetched)
    guidance.fetch_guidance("NVDA", DataCache(root=tmp_path))
    assert len(fetched) == n  # second time everything comes from the cache


def test_guidance_goes_to_the_quarter_under_way_and_misreads_are_dropped():
    ends = list(pd.to_datetime(["2026-07-26", "2026-10-25", "2027-01-24"]))
    actual = pd.Series([46.7e9, 57.0e9], index=ends[:2])
    g = [
        guidance.Guidance("2026-08-27", "a", "u", 53.9e9, 56.1e9, "s"),  # after Q2 results -> guides Q3 (Oct)
        guidance.Guidance("2026-11-19", "b", "u", 126.1e9, 133.9e9, "s"),  # after Q3 -> Q4 (Jan); 130 vs 57 is > 2x: misread
        guidance.Guidance("2026-11-20", "c", "u", 62e9, 64e9, "s"),
    ]
    out = guidance.guidance_by_quarter(g, ends, actual)
    assert list(out["period_end"]) == [ends[1], ends[2]]
    assert out["mid"].iloc[1] == pytest.approx(63e9)


# --------------------------------------------------------------------------- engine
def _sample_with_guidance(beat: float = 1.03, quarters: int = 14):
    f, p = sample.sample_fundamentals(), sample.sample_prices()
    panel = pipeline.build_panel(f, p)
    rev = panel["revenue"]
    rows = [
        guidance.Guidance(str((end - pd.Timedelta(days=60)).date()), f"a{i}", "u", val / beat * 0.98, val / beat * 1.02, "Revenue is expected...")
        for i, (end, val) in enumerate(rev.tail(quarters).items())
    ]
    nxt = pipeline.next_period_end(rev.index[-1])
    mid = float(rev.iloc[-4])  # same quarter last year: a plausible outlook
    rows.append(guidance.Guidance(str((nxt - pd.Timedelta(days=60)).date()), "next", "u", mid * 0.98, mid * 1.02, "Revenue is expected to be ..."))
    return f, p, rows


def test_guidance_models_join_the_backtest_and_learn_the_typical_beat():
    f, p, g = _sample_with_guidance(beat=1.03)
    r = pipeline.run(RunConfig(ticker="DEMO", source="sample"), f, p, [], {"guidance": g})
    models = list(r.metrics["model"])
    assert "guidance_midpoint" in models and "guidance_adjusted" in models
    m = r.metrics.set_index("model")
    assert m.loc["guidance_adjusted", "MAPE_%"] < 0.5  # actual = guide x 1.03 exactly, and it learns the 1.03
    assert m.loc["guidance_midpoint", "MAPE_%"] == pytest.approx(100 * 0.03 / 1.03, rel=1e-3)
    assert r.next_quarter["model"] == "guidance_adjusted"
    mid = float(r.panel["revenue"].iloc[-4])
    assert r.next_quarter["forecast"] == pytest.approx(mid * 1.03, rel=1e-6)
    assert r.comparison["guidance_low"].iloc[0] == pytest.approx(mid * 0.98)


def test_year_ahead_backtest_never_uses_guidance_published_later():
    """Guidance exists for every test quarter, but a 4-quarter forecast may only use the first one."""
    f, p, g = _sample_with_guidance(beat=1.03)
    r = pipeline.run(RunConfig(ticker="DEMO", source="sample", horizon="year"), f, p, [], {"guidance": g})
    assert r.year_ahead["by_model"]["guidance_adjusted"] > 0.5  # would be ~0 if quarters 2-4 used their guidance


def test_few_guided_quarters_leave_the_guidance_models_out():
    f, p, g = _sample_with_guidance(quarters=2)
    r = pipeline.run(RunConfig(ticker="DEMO", source="sample"), f, p, [], {"guidance": g})
    assert "guidance_adjusted" not in set(r.metrics["model"])
    assert any("too few to score" in n for n in r.notes)


def test_next_year_horizon_forecasts_to_end_of_next_fiscal_year():
    r = pipeline.run(RunConfig(ticker="DEMO", source="sample", horizon="year"))
    path, years = r.forecast_path, r.fiscal_years
    # sample data: calendar quarters to 2024-12-31 -> 2025 Q1 .. 2026 Q4
    assert path["fiscal_label"].iloc[0] == "FY Q1 2025 (Jan–Mar 2025)"
    assert path["fiscal_label"].iloc[-1] == "FY Q4 2026 (Oct–Dec 2026)"
    assert list(years["label"]) == ["FY2025", "FY2026"] and years["complete"].all()
    assert years["total"].iloc[1] == pytest.approx(path["forecast"].iloc[4:].sum())
    assert r.year_ahead["origins"] >= 1 and r.year_ahead["model"] in r.year_ahead["by_model"]
    assert path["model"].iloc[0] == r.year_ahead["model"]


def test_year_mid_fiscal_year_adds_reported_quarters():
    f = sample.sample_fundamentals()
    f = f[f["period_end"] < "2024-07-01"]  # last reported: Q2 2024
    r = pipeline.run(RunConfig(ticker="DEMO", source="sample", horizon="year"), f, sample.sample_prices())
    y = r.fiscal_years.iloc[0]
    assert y["label"] == "FY2024" and y["reported_quarters"] == 2 and y["forecast_quarters"] == 2
    assert len(r.forecast_path) == 6


def test_quarter_horizon_is_unchanged_and_named():
    r = pipeline.run(RunConfig(ticker="DEMO", source="sample"))
    assert r.forecast_path.empty and r.fiscal_years.empty
    assert r.next_quarter["fiscal_label"] == "FY Q1 2025 (Jan–Mar 2025)"


def test_comparison_with_consensus():
    cons = {"0q": {"avg": 1.40e9, "low": 1.3e9, "high": 1.5e9, "analysts": 30}, "0y": {"avg": 6.0e9}, "+1y": {"avg": 6.5e9}}
    f, p = sample.sample_fundamentals(), sample.sample_prices()
    r = pipeline.run(RunConfig(ticker="DEMO", source="sample", horizon="year"), f, p, [], {"consensus": cons})
    c = r.comparison.set_index("period")
    first = c.iloc[0]
    assert first["consensus"] == 1.40e9 and first["analysts"] == 30
    assert first["ours"] == pytest.approx(r.forecast_path["forecast"].iloc[0])  # year view: one model throughout
    assert first["gap_vs_consensus_%"] == pytest.approx((first["ours"] / 1.40e9 - 1) * 100)
    assert c.loc["FY2026 full year", "consensus"] == 6.5e9
    assert pd.isna(c.iloc[1]["consensus"])  # no "+1q" estimate given


def test_consensus_reads_yahoo_estimates_table(monkeypatch):
    table = pd.DataFrame(
        {"avg": [130.5e9, 150e9, 425e9, 640e9], "low": [127e9, 140e9, 420e9, 560e9], "high": [136e9, 165e9, 432e9, 720e9], "numberOfAnalysts": [41, 40, 55, 52]},
        index=pd.Index(["0q", "+1q", "0y", "+1y"], name="period"),
    )
    fake_yf = types.SimpleNamespace(Ticker=lambda t: types.SimpleNamespace(revenue_estimate=table))
    monkeypatch.setitem(sys.modules, "yfinance", fake_yf)
    monkeypatch.setattr(consensus, "_download", REAL_CONSENSUS_DOWNLOAD)
    out = consensus.fetch_revenue_consensus("NVDA")
    assert out["0q"] == {"avg": 130.5e9, "low": 127e9, "high": 136e9, "analysts": 41.0}
    assert out["+1y"]["avg"] == 640e9


def test_consensus_failure_is_quiet():
    assert consensus.fetch_revenue_consensus("NVDA") == {}  # network disabled in tests


def test_excel_has_year_and_comparison_blocks(tmp_path):
    from openpyxl import load_workbook

    from fin_engine.report.excel import export_workbook

    cons = {"0q": {"avg": 1.40e9, "analysts": 30}, "+1y": {"avg": 6.5e9}}
    r = pipeline.run(RunConfig(ticker="DEMO", source="sample", horizon="year"), sample.sample_fundamentals(), sample.sample_prices(), [], {"consensus": cons})
    ws = load_workbook(export_workbook(r, tmp_path / "r.xlsx"))["Dashboard"]
    texts = [c.value for row in ws.iter_rows() for c in row if isinstance(c.value, str)]
    assert any(t.startswith("Next year forecast, quarter by quarter") for t in texts)
    assert any(t.startswith("Forecast vs company guidance") for t in texts)
    assert "FY Q1 2025 (Jan–Mar 2025)" in texts
    assert any(isinstance(t, str) and t.startswith("=B") and "/E" in t for t in texts)  # gap is a live formula


def test_cli_year_horizon(capsys, monkeypatch, tmp_path):
    from fin_engine import cli

    cli.main(["DEMO", "--source", "sample", "--horizon", "year", "--out", str(tmp_path), "--no-excel"])
    out = capsys.readouterr().out
    assert "Next year, quarter by quarter" in out and "FY2026 full year" in out
    assert "FY Q1 2025" in out
