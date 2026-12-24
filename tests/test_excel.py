import pandas as pd
import pytest
from openpyxl import load_workbook

from fin_engine.config import RunConfig
from fin_engine.pipeline import run
from fin_engine.report.excel import _edgar_link, export_workbook


@pytest.fixture(scope="module")
def workbook(tmp_path_factory):
    result = run(RunConfig(ticker="demo", source="sample"))
    path = export_workbook(result, tmp_path_factory.mktemp("xl") / "report.xlsx")
    return result, load_workbook(path)


def _find(ws, text):
    for row in ws.iter_rows():
        for c in row:
            if c.value == text:
                return c
    raise AssertionError(f"{text!r} not found")


def test_two_tabs_in_order(workbook):
    _, wb = workbook
    assert wb.sheetnames == ["Dashboard", "Raw Data"]


def test_metrics_are_formulas_over_the_prediction_table(workbook):
    result, wb = workbook
    ws = wb["Dashboard"]
    hdr = _find(ws, "Model")
    first = hdr.row + 1
    models = [ws.cell(first + i, 1).value for i in range(len(result.metrics))]
    assert models == list(result.metrics["model"])  # ranked, best first
    assert ws.cell(first, 2).value.startswith("=SUMPRODUCT(ABS(")
    assert ws.cell(first, 3).value.startswith("=SQRT(SUMXMY2(")


def test_prediction_table_matches_engine(workbook):
    result, wb = workbook
    ws = wb["Dashboard"]
    hdr = _find(ws, "Quarter end")  # first occurrence = test-window table
    n = result.config.test_size
    actuals = [ws.cell(hdr.row + 1 + i, 2).value for i in range(n)]
    expected = result.predictions.drop_duplicates("period_end").sort_values("period_end")["actual"].tolist()
    assert actuals == pytest.approx(expected)


def test_raw_data_has_every_source_record(workbook):
    result, wb = workbook
    ws = wb["Raw Data"]
    assert ws.cell(4, 1).value == "Metric"
    assert ws.max_row - 4 >= len(result.raw_fundamentals)
    assert ws.auto_filter.ref.startswith("A4:")


def test_synthetic_warning_on_dashboard(workbook):
    _, wb = workbook
    assert any("SYNTHETIC" in str(c.value) for row in wb["Dashboard"].iter_rows(max_row=5) for c in row)


def test_edgar_link():
    assert _edgar_link(320193, "0000320193-26-000024") == (
        "https://www.sec.gov/Archives/edgar/data/320193/000032019326000024/0000320193-26-000024-index.htm"
    )
    assert _edgar_link(None, "x") is None
    assert _edgar_link(1, "synthetic") is None
