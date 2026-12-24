"""The disk cache: reuse while fresh, re-download when expired, survive outages.

No network: every "download" is a small function that counts how often it was called.
Time is simulated with a fake clock, so "7 hours later" takes no real time.
"""

import pandas as pd
import pytest

from fin_engine.config import RunConfig
from fin_engine.data import market, sec_edgar
from fin_engine.data.cache import DataCache
from fin_engine.pipeline import run

HOUR = 3600.0


class FakeClock:
    def __init__(self, t=1_700_000_000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, hours):
        self.t += hours * HOUR


class Counter:
    """A fake download that returns `value` and counts calls (or raises if `fail`)."""

    def __init__(self, value):
        self.value, self.calls, self.fail = value, 0, False

    def __call__(self):
        self.calls += 1
        if self.fail:
            raise ConnectionError("SEC unreachable")
        return self.value


@pytest.fixture
def clock():
    return FakeClock()


def make_cache(tmp_path, clock, **kw):
    return DataCache(root=tmp_path, clock=clock, ttl_hours={"sec_facts": 24, "prices": 6}, **kw)


def test_second_call_is_served_from_disk(tmp_path, clock):
    dl = Counter({"cik": 320193})
    cache = make_cache(tmp_path, clock)
    assert cache.json("sec_facts", "companyfacts_X", dl) == {"cik": 320193}
    clock.advance(1)
    # A new cache object (= a new run of the program) still finds the saved file.
    again = make_cache(tmp_path, clock)
    assert again.json("sec_facts", "companyfacts_X", dl) == {"cik": 320193}
    assert dl.calls == 1
    assert [e.status for e in again.log] == ["hit"]
    assert (tmp_path / "sec" / "companyfacts_X.json").exists()


def test_expired_entry_is_downloaded_again(tmp_path, clock):
    dl = Counter([1, 2, 3])
    make_cache(tmp_path, clock).json("sec_facts", "f", dl)
    clock.advance(25)  # filings TTL is 24 h
    cache = make_cache(tmp_path, clock)
    cache.json("sec_facts", "f", dl)
    assert dl.calls == 2
    assert cache.log[0].status == "download"


def test_each_kind_has_its_own_expiry(tmp_path, clock):
    facts, prices = Counter({"a": 1}), Counter(_prices())
    first = make_cache(tmp_path, clock)
    first.json("sec_facts", "f", facts)
    first.frame("prices", "AAPL", prices)
    clock.advance(7)  # past the 6 h price TTL, well within the 24 h filings TTL
    second = make_cache(tmp_path, clock)
    second.json("sec_facts", "f", facts)
    second.frame("prices", "AAPL", prices)
    assert (facts.calls, prices.calls) == (1, 2)


def test_refresh_ignores_a_fresh_copy(tmp_path, clock):
    dl = Counter({"v": 1})
    make_cache(tmp_path, clock).json("sec_facts", "f", dl)
    cache = make_cache(tmp_path, clock, refresh=True)
    cache.json("sec_facts", "f", dl)
    assert dl.calls == 2
    assert cache.log[0].status == "refresh"


def test_outage_falls_back_to_expired_copy(tmp_path, clock):
    dl = Counter({"v": 1})
    make_cache(tmp_path, clock).json("sec_facts", "f", dl)
    clock.advance(48)
    dl.fail = True
    cache = make_cache(tmp_path, clock)
    assert cache.json("sec_facts", "f", dl) == {"v": 1}
    assert cache.log[0].status == "stale"
    assert "download failed" in cache.summary()[0]


def test_outage_without_any_copy_raises(tmp_path, clock):
    dl = Counter(None)
    dl.fail = True
    with pytest.raises(ConnectionError):
        make_cache(tmp_path, clock).json("sec_facts", "f", dl)


def test_corrupted_file_is_replaced(tmp_path, clock):
    path = tmp_path / "sec" / "f.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    dl = Counter({"ok": True})
    assert make_cache(tmp_path, clock).json("sec_facts", "f", dl) == {"ok": True}
    assert dl.calls == 1


def test_price_frame_round_trips_through_csv(tmp_path, clock):
    df = _prices()
    make_cache(tmp_path, clock).frame("prices", "BRK.B_2020-01-01", Counter(df))
    back = make_cache(tmp_path, clock).frame("prices", "BRK.B_2020-01-01", Counter(None))
    pd.testing.assert_frame_equal(back, df, check_freq=False, check_index_type=False)
    assert isinstance(back.index, pd.DatetimeIndex)


def test_clear_removes_cached_files(tmp_path, clock):
    cache = make_cache(tmp_path, clock)
    cache.json("sec_facts", "a", Counter(1))
    cache.frame("prices", "b", Counter(_prices()))
    assert cache.clear() == 2
    assert not list((tmp_path / "sec").iterdir())


def test_live_pipeline_downloads_once_then_uses_cache(tmp_path, monkeypatch):
    """Two live runs for different metrics: SEC and Yahoo are each called only once."""
    from fin_engine.data import sample

    facts = _companyfacts_from_sample(sample.sample_fundamentals())
    calls = {"sec": 0, "yahoo": 0}

    def fake_sec(url):
        calls["sec"] += 1
        if url == sec_edgar.TICKER_MAP_URL:
            return {"0": {"cik_str": 1, "ticker": "DEMO", "title": "Demo Corp"}}
        return facts

    def fake_yahoo(ticker, start):
        calls["yahoo"] += 1
        return sample.sample_prices()

    monkeypatch.setattr(sec_edgar, "_download_json", fake_sec)
    monkeypatch.setattr(market, "_download_prices", fake_yahoo)
    monkeypatch.setattr("fin_engine.data.cache.CACHE_DIR", tmp_path)

    first = run(RunConfig(ticker="DEMO", target="revenue"))
    assert calls == {"sec": 3, "yahoo": 1}  # ticker list + company facts + filing list (guidance), then prices
    assert all("downloaded now" in s for s in first.data_sources)

    second = run(RunConfig(ticker="DEMO", target="net_income"))
    assert calls == {"sec": 3, "yahoo": 1}  # nothing downloaded the second time
    assert all("from cache" in s for s in second.data_sources)

    run(RunConfig(ticker="DEMO", target="revenue", refresh=True))
    assert calls == {"sec": 6, "yahoo": 2}  # each SEC file once more, even though two steps use the ticker list


# ----------------------------------------------------------------------------- helpers
def _prices():
    idx = pd.DatetimeIndex(pd.bdate_range("2024-01-01", periods=5), name="date")
    return pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5, "close": [1.0, 1.1, 1.2, 1.3, 1.4], "volume": 100}, index=idx)


def _companyfacts_from_sample(fund: pd.DataFrame) -> dict:
    """Turn the sample long table back into SEC companyfacts JSON (discrete quarters)."""
    from fin_engine.config import XBRL_TAGS

    us_gaap = {}
    for metric, rows in fund.groupby("metric"):
        facts = [
            {
                "start": str((end - pd.Timedelta(days=90)).date()),
                "end": str(end.date()),
                "val": float(v),
                "form": "10-Q",
                "filed": str((end + pd.Timedelta(days=30)).date()),
                "accn": f"a{i}",
            }
            for i, (end, v) in enumerate(zip(pd.to_datetime(rows["period_end"]), rows["value"]))
        ]
        us_gaap[XBRL_TAGS[metric][0]] = {"units": {"USD": facts}}
    return {"cik": 1, "facts": {"us-gaap": us_gaap}}
