import pandas as pd
import pytest

from fin_engine.data.sec_edgar import extract_metric, quarterize_facts


def _fact(start, end, val, form="10-Q", filed="2024-01-01", accn="a1"):
    return {"start": start, "end": end, "val": val, "form": form, "filed": filed, "accn": accn, "fy": 2023, "fp": "Q"}


def _companyfacts(tag, facts):
    return {"facts": {"us-gaap": {tag: {"units": {"USD": facts}}}}}


def test_ytd_cash_flow_is_differenced_into_quarters():
    # Cash-flow style reporting: Q1 discrete, then 6M and 9M year-to-date, then full year.
    facts = [
        _fact("2023-01-01", "2023-03-31", 100),
        _fact("2023-01-01", "2023-06-30", 250),
        _fact("2023-01-01", "2023-09-30", 330),
        _fact("2023-01-01", "2023-12-31", 500, form="10-K"),
    ]
    out = extract_metric(_companyfacts("NetCashProvidedByUsedInOperatingActivities", facts), "operating_cash_flow")
    assert out["value"].tolist() == [100, 150, 80, 170]
    assert out["derived"].tolist() == [False, True, True, True]


def test_q4_derived_from_annual_minus_nine_months():
    facts = [
        _fact("2023-01-01", "2023-03-31", 10),
        _fact("2023-04-01", "2023-06-30", 20),
        _fact("2023-07-01", "2023-09-30", 30),
        _fact("2023-01-01", "2023-09-30", 60),
        _fact("2023-01-01", "2023-12-31", 100, form="10-K"),
    ]
    out = extract_metric(_companyfacts("Revenues", facts), "revenue")
    assert out.set_index("period_end")["value"].loc[pd.Timestamp("2023-12-31")] == 40


def test_latest_filing_wins_for_restated_period():
    df = pd.DataFrame(
        [
            _fact("2023-01-01", "2023-03-31", 100, filed="2023-05-01", accn="orig"),
            _fact("2023-01-01", "2023-03-31", 95, filed="2024-05-01", accn="restated"),
        ]
    )
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c])
    df["tag"] = "Revenues"
    out = quarterize_facts(df)
    assert out["value"].tolist() == [95]
    assert out["accn"].tolist() == ["restated"]


def test_tag_priority_merges_across_tag_changes():
    # Older quarters only under 'Revenues', newer under the ASC 606 tag.
    cf = {
        "facts": {
            "us-gaap": {
                "Revenues": {"units": {"USD": [_fact("2017-01-01", "2017-03-31", 5)]}},
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {"USD": [_fact("2018-01-01", "2018-03-31", 7)]}
                },
            }
        }
    }
    out = extract_metric(cf, "revenue")
    assert out["value"].tolist() == [5, 7]


def test_missing_metric_returns_empty_frame():
    assert extract_metric({"facts": {"us-gaap": {}}}, "capex").empty
