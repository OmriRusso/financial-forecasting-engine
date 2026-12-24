"""Smoke test for the Streamlit UI on the offline demo data."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")
CONTACT = "Test Runner test@example.com"  # the owner's private SEC contact in these tests


@pytest.mark.parametrize("target", ["revenue", "operating_margin"])
def test_app_runs_on_demo_data(target):
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.radio[1].set_value("Demo (synthetic, offline)")
    at.sidebar.selectbox[0].set_value(target)
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert not at.error
    labels = [m.label for m in at.metric]
    assert "Best model" in labels and "Test RMSE" in labels
    assert "Share price (synthetic)" in labels


def test_live_run_shows_share_price_without_a_click(live_fakes):
    at = live_fakes
    at.sidebar.button[0].click().run()
    assert not at.exception and not at.error
    price = next(m for m in at.metric if m.label == "DEMO share price")
    assert price.value == "$123.45"
    assert "+3.45 (+2.88%) today" in price.delta


def test_refresh_button_downloads_again(tmp_path, monkeypatch):
    """Live mode with fake SEC/Yahoo: Run uses one download, Refresh forces a second."""
    import streamlit as st

    from fin_engine.data import market, sample, sec_edgar
    from test_cache import _companyfacts_from_sample

    facts = _companyfacts_from_sample(sample.sample_fundamentals())
    calls = {"yahoo": 0}

    def fake_sec(url):
        if url == sec_edgar.TICKER_MAP_URL:
            return {"0": {"cik_str": 1, "ticker": "DEMO", "title": "Demo Corp"}}
        return facts

    def fake_yahoo(ticker, start):
        calls["yahoo"] += 1
        return sample.sample_prices()

    monkeypatch.setattr(sec_edgar, "_download_json", fake_sec)
    monkeypatch.setattr(market, "_download_prices", fake_yahoo)
    monkeypatch.setattr("fin_engine.data.cache.CACHE_DIR", tmp_path)
    monkeypatch.setattr(sec_edgar, "SEC_USER_AGENT", CONTACT)  # restored after the test
    st.cache_data.clear()

    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.text_input[0].set_value("DEMO")
    at.sidebar.button[0].click().run()
    assert not at.exception and not at.error
    assert calls["yahoo"] == 1
    assert any("downloaded now" in c.value for c in at.caption)

    at.sidebar.selectbox[0].set_value("net_income")
    at.sidebar.button[0].click().run()
    assert calls["yahoo"] == 1  # switching metric reuses the data already in memory

    at.sidebar.button[1].click().run()  # Refresh data
    assert not at.exception and not at.error
    assert calls["yahoo"] == 2
    assert any("Downloaded fresh data" in s.value for s in at.success)


def test_live_run_without_contact_asks_for_it(monkeypatch):
    import streamlit as st

    from fin_engine.data import sec_edgar

    monkeypatch.setattr(sec_edgar, "SEC_USER_AGENT", "")
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.button[0].click().run()
    assert not at.exception and not at.error
    assert any("Live data isn't available" in w.value for w in at.warning)  # visitors: no mention of the contact
    assert not any("SEC contact" in w.value for w in at.warning)


def test_filing_tab_needs_live_data():
    import streamlit as st

    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.radio[1].set_value("Demo (synthetic, offline)")
    at.sidebar.button[0].click().run()
    assert not at.exception and not at.error
    assert any("needs **Live** data" in i.value for i in at.info)


@pytest.fixture
def live_fakes(tmp_path, monkeypatch):
    """Fake SEC (facts, filing list, filing HTML) and Yahoo, with the cache in tmp_path."""
    import streamlit as st

    from fin_engine.data import market, sample, sec_edgar
    from test_cache import _companyfacts_from_sample
    from test_filings import SUBMISSIONS, TEN_K

    facts = _companyfacts_from_sample(sample.sample_fundamentals())

    def fake_json(url):
        if url == sec_edgar.TICKER_MAP_URL:
            return {"0": {"cik_str": 1, "ticker": "DEMO", "title": "Demo Corp"}, "1": {"cik_str": 2, "ticker": "PEER", "title": "Peer Inc"}}
        if "submissions" in url:
            return SUBMISSIONS
        return facts

    monkeypatch.setattr(sec_edgar, "_download_json", fake_json)
    monkeypatch.setattr(sec_edgar, "_download_text", lambda url: TEN_K)
    monkeypatch.setattr(market, "_download_prices", lambda t, start: sample.sample_prices())
    monkeypatch.setattr("fin_engine.data.cache.CACHE_DIR", tmp_path)
    monkeypatch.setattr(sec_edgar, "SEC_USER_AGENT", CONTACT)
    st.cache_data.clear()

    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.text_input[0].set_value("DEMO")
    return at


def test_filing_tab_without_key_still_compares_peer_numbers(live_fakes, monkeypatch):
    from fin_engine import config

    monkeypatch.setattr(config, "anthropic_api_key", lambda: "")
    at = sign_in_as_owner(live_fakes, monkeypatch)  # the owner is told how to add a key
    at.sidebar.button[0].click().run()
    assert not at.exception and not at.error
    assert any("needs an Anthropic API key" in i.value for i in at.info)
    assert at.button(key="btn_summary").disabled
    at.text_input(key="peers_DEMO").set_value("PEER")
    at.button(key="btn_peers").click().run()
    assert not at.exception and not at.error
    assert any("Revenue (last 12 months)" in df.value.columns for df in at.dataframe)


def test_filing_tab_summary_and_question_with_fake_claude(live_fakes, monkeypatch):
    import anthropic

    from fin_engine import config
    from test_llm import FakeClient

    fake = FakeClient()
    fake.message.content[1].text = "### Results\n- Revenue grew 8%, $80B vs $74B"
    monkeypatch.setattr(config, "anthropic_api_key", lambda: "sk-ant-test")
    monkeypatch.setattr(anthropic, "Anthropic", lambda api_key: fake)
    monkeypatch.setattr("fin_engine.data.reported.figures_text", lambda facts, filing: "Total revenue was $80.00 billion.")
    at = live_fakes
    at.sidebar.button[0].click().run()
    at.button(key="btn_summary").click().run()
    assert not at.exception and not at.error
    assert any("driven by iPhone [1]" in m.value for m in at.markdown)
    assert any("Supply chains are concentrated in Asia." in m.value for m in at.markdown)  # quote listed
    sent = fake.calls[0]["messages"][0]["content"]
    assert any("Engine forecast" in b.get("text", "") for b in sent)  # forecast passed in
    assert any(b["type"] == "document" and b["source"]["data"] == "Total revenue was $80.00 billion." for b in sent)  # totals too
    assert any(r"\$80B vs \$74B" in m.value for m in at.markdown)  # shown as dollars, not maths

    q = [t for t in at.text_input if t.label == "Your question"][0]
    q.set_value("What about China?")
    [b for b in at.button if b.label == "Ask"][0].click().run()
    assert not at.exception and not at.error
    assert any("Q: What about China?" in m.value for m in at.markdown)
    assert len(fake.calls) == 2


def test_ai_never_runs_without_a_button_press(live_fakes, monkeypatch):
    import anthropic

    from fin_engine import config
    from test_llm import FakeClient

    fake = FakeClient()
    monkeypatch.setattr(config, "anthropic_api_key", lambda: "sk-ant-test")
    monkeypatch.setattr(anthropic, "Anthropic", lambda api_key: fake)
    at = live_fakes
    at.sidebar.button[0].click().run()
    at.sidebar.selectbox[0].set_value("net_income")
    at.sidebar.button[0].click().run()
    assert not at.exception and not at.error
    assert fake.calls == []  # running forecasts never calls the AI
    assert any("Runs only when you press the button" in c.value for c in at.caption)


@pytest.mark.parametrize("spent, expect", [(4.5, "warning"), (5.0, "error")])
def test_spending_warning_and_block_in_app(live_fakes, monkeypatch, spent, expect):
    import anthropic

    from fin_engine import config
    from fin_engine.analysis.spending import SpendingTracker
    from test_llm import FakeClient

    fake = FakeClient()
    monkeypatch.setattr(config, "anthropic_api_key", lambda: "sk-ant-test")
    monkeypatch.setattr(anthropic, "Anthropic", lambda api_key: fake)
    SpendingTracker().record("summary", "m", {}, spent)
    at = sign_in_as_owner(live_fakes, monkeypatch)
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert any(f"${spent:.2f} of $5.00 used" in (b.proto.text or "") for b in at.get("progress"))
    if expect == "warning":
        assert any("90% of your AI spending limit" in w.value for w in at.warning)
        assert not at.button(key="btn_summary").disabled
    else:
        assert any("limit reached" in e.value for e in at.error)
        assert at.button(key="btn_summary").disabled and at.button(key="btn_changes").disabled
    assert fake.calls == []


def test_news_tab_shows_one_card_per_source(live_fakes, monkeypatch):
    import pandas as pd

    from fin_engine.data import news

    now = pd.Timestamp.now(tz="UTC")
    yahoo = news.Article("Demo Corp beats on revenue, costs $5 more", "Yahoo Finance", "Reuters", now - pd.Timedelta(hours=2),
                         "https://finance.yahoo.com/x", "Demo Corp grew sales 9%.", "Yahoo Finance")
    barrons = news.Article("Demo Corp stock: what's next", "Barron's", "Barron's", now - pd.Timedelta(days=3),
                           "https://news.google.com/y", None, "Google News")
    monkeypatch.setattr(news, "latest_by_source",
                        lambda t, c=None, days=30: ({"Yahoo Finance": yahoo, "WSJ": None, "Barron's": barrons},
                                                     {"WSJ feeds": "ConnectionError", "Google News (WSJ)": "ConnectionError"}))
    at = live_fakes
    at.sidebar.button[0].click().run()
    assert not at.exception and not at.error
    text = " ".join(m.value for m in at.markdown)
    assert "Demo Corp beats on revenue, costs \\$5 more" in text  # '$' escaped, not maths
    assert "- Demo Corp grew sales 9%." in text
    captions = " ".join(c.value for c in at.caption)
    assert "Could not reach WSJ right now" in captions
    assert "no free summary" in captions
    assert "Reuters" in captions and "2 h ago" in captions


def test_next_year_horizon_on_demo_data():
    import streamlit as st

    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.sidebar.radio[1].set_value("Demo (synthetic, offline)")
    at.sidebar.radio[0].set_value("Next year (to the end of next fiscal year)")
    at.sidebar.button[0].click().run()
    assert not at.exception and not at.error
    assert any(m.label == "FY2026 forecast (full year)" for m in at.metric)
    assert any("Next year, quarter by quarter" in md.value for md in at.markdown)
    assert any("needs **Live** data" in c.value for c in at.caption)  # comparison with analysts needs live data


def test_live_revenue_shows_consensus_next_to_forecast(live_fakes, monkeypatch):
    from fin_engine.data import consensus

    monkeypatch.setattr(consensus, "_download", lambda t: {"0q": {"avg": 3.0e9, "low": 2.8e9, "high": 3.2e9, "analysts": 25}})
    at = live_fakes
    at.sidebar.button[0].click().run()
    assert not at.exception and not at.error
    kpi = next(m for m in at.metric if m.label.startswith("Next quarter: FY Q1 2025"))
    assert "vs Wall Street" in kpi.delta
    table = next(df for df in at.dataframe if "Wall Street consensus" in df.value.columns).value
    assert table["Wall Street consensus"].iloc[0] == "$3.00B" and table["Analysts"].iloc[0] == "25"


# ----------------------------------------------------------------------------- public visitors vs the owner
OWNER_PW = "owner-secret-1"


def sign_in_as_owner(at, monkeypatch, password=OWNER_PW):
    """Open the page with ?owner and type the owner password, as the owner would."""
    from fin_engine import config

    monkeypatch.setattr(config, "owner_password", lambda: OWNER_PW)
    at.query_params["owner"] = ""
    at.run()
    at.text_input(key="owner_password").set_value(password)
    next(b for b in at.button if b.label == "Open owner panel").click().run()
    at.sidebar.text_input[0].set_value("DEMO")  # the sidebar gains the owner's SEC contact field, so type the ticker again
    return at


def _all_text(at) -> str:
    """Every piece of text on the page (main area and sidebar), widget labels and values included."""
    parts = []
    for kind in ("markdown", "caption", "info", "warning", "error", "success", "metric", "text_input", "expander", "button", "checkbox", "title", "subheader"):
        for el in at.get(kind):
            for attr in ("value", "label", "body", "delta"):
                v = getattr(el, attr, None)
                if isinstance(v, str):
                    parts.append(v)
            proto = getattr(el, "proto", None)
            for attr in ("body", "label", "value", "help"):
                v = getattr(proto, attr, None) if proto is not None else None
                if isinstance(v, str):
                    parts.append(v)
    for p in at.get("progress"):
        parts.append(p.proto.text or "")
    for df in at.dataframe:
        parts.append(df.value.to_string())
    return "\n".join(parts)


def _fake_claude(monkeypatch):
    import anthropic

    from fin_engine import config
    from test_llm import FakeClient

    fake = FakeClient()
    monkeypatch.setattr(config, "anthropic_api_key", lambda: "sk-ant-test")
    monkeypatch.setattr(anthropic, "Anthropic", lambda api_key: fake)
    return fake


def test_visitor_never_sees_the_sec_contact_or_any_cost(live_fakes, monkeypatch):
    fake = _fake_claude(monkeypatch)
    at = live_fakes
    at.sidebar.button[0].click().run()
    at.button(key="btn_summary").click().run()
    assert not at.exception and not at.error
    assert len(fake.calls) == 1
    assert any("driven by iPhone [1]" in m.value for m in at.markdown)  # the analysis itself is shown
    text = _all_text(at)
    assert "test@example.com" not in text
    assert "SEC contact" not in text
    for word in ("cost", "credit", "spending", "budget", "API key", "fin-engine", "limit", "Owner"):
        assert word.lower() not in text.lower(), word
    assert not at.get("progress")


def test_visitor_without_key_or_over_budget_gets_a_neutral_message(live_fakes, monkeypatch):
    from fin_engine import config
    from fin_engine.analysis.spending import SpendingTracker

    monkeypatch.setattr(config, "anthropic_api_key", lambda: "")
    at = live_fakes
    at.sidebar.button[0].click().run()
    assert any("AI analysis isn't available right now" in i.value for i in at.info)
    assert "api key" not in _all_text(at).lower()

    _fake_claude(monkeypatch)
    SpendingTracker().record("summary", "m", {}, 5.0)
    at.run()
    assert at.button(key="btn_summary").disabled
    assert any("AI analysis isn't available right now" in i.value for i in at.info)
    assert "$" not in " ".join(i.value for i in at.info) and not at.get("progress")


def test_each_visitor_gets_a_few_paid_analyses(live_fakes, monkeypatch):
    from fin_engine import config

    monkeypatch.setattr(config, "ai_per_visitor_limit", lambda: 1)
    fake = _fake_claude(monkeypatch)
    at = live_fakes
    at.sidebar.button[0].click().run()
    at.button(key="btn_summary").click().run()
    assert len(fake.calls) == 1
    at.button(key="btn_changes").click().run()  # a second paid analysis: over this visitor's limit
    assert not at.exception and not at.error
    assert len(fake.calls) == 1
    assert any("come back tomorrow" in i.value for i in at.info)
    at.button(key="btn_summary").click().run()  # a saved answer is still free and shown
    assert not at.error and len(fake.calls) == 1


def test_whole_site_daily_limit_stops_visitors_but_not_the_owner(live_fakes, monkeypatch):
    from fin_engine.analysis.spending import SpendingTracker

    for _ in range(5):  # the site's 5 paid analyses for today are used up
        SpendingTracker().record("qa", "m", {}, 0.01)
    fake = _fake_claude(monkeypatch)
    at = live_fakes
    at.sidebar.button[0].click().run()
    at.button(key="btn_summary").click().run()
    assert fake.calls == [] and any("come back tomorrow" in i.value for i in at.info)

    at = sign_in_as_owner(at, monkeypatch)
    at.button(key="btn_summary").click().run()
    assert not at.exception and not at.error
    assert len(fake.calls) == 1


def test_owner_sign_in_is_hidden_without_owner_in_the_address(live_fakes, monkeypatch):
    from fin_engine import config

    monkeypatch.setattr(config, "owner_password", lambda: OWNER_PW)
    at = live_fakes
    at.run()
    assert not any(t.key == "owner_password" for t in at.text_input)
    assert "owner" not in _all_text(at).lower()


def test_wrong_password_keeps_the_owner_panel_closed(live_fakes, monkeypatch):
    at = sign_in_as_owner(live_fakes, monkeypatch, password="guess")
    assert any("Wrong password" in e.value for e in at.error)
    assert not any(m.label == "AI credit left (estimate)" for m in at.metric)


def test_owner_panel_shows_credit_left_and_the_contact(live_fakes, monkeypatch):
    from fin_engine.analysis.spending import SpendingTracker

    _fake_claude(monkeypatch)
    SpendingTracker().record("summary", "claude-opus-5-5", {}, 0.5)
    at = sign_in_as_owner(live_fakes, monkeypatch)
    assert not at.exception and not at.error
    credit = next(m for m in at.metric if m.label == "AI credit left (estimate)")
    assert credit.value == "$4.50" and "$0.50 of $5.00 used" in credit.delta
    captions = " ".join(c.value for c in at.caption)
    assert "Today: 1 paid AI analyses" in captions and "5 a day in total and 2 each" in captions
    assert CONTACT in captions
    assert any(t.label == "SEC contact (name + email)" for t in at.sidebar.text_input)  # only the owner can edit it
    at.sidebar.button[0].click().run()
    assert any("Estimated cost" in c.value for c in at.caption)  # owner sees the cost notes
    next(b for b in at.button if b.label == "Lock owner panel").click().run()
    assert not any(m.label == "AI credit left (estimate)" for m in at.metric)


def test_owner_password_from_streamlit_secrets(live_fakes, monkeypatch):
    """On Streamlit Community Cloud the password lives in the app's Secrets, not in .env."""
    from fin_engine import config

    monkeypatch.setenv("OWNER_PASSWORD", "")  # removed again after the test
    monkeypatch.setattr(config, "owner_password", lambda: config.setting("OWNER_PASSWORD"))
    at = live_fakes
    at.secrets["OWNER_PASSWORD"] = "from-secrets-9"
    at.query_params["owner"] = ""
    at.run()
    at.text_input(key="owner_password").set_value("from-secrets-9")
    next(b for b in at.button if b.label == "Open owner panel").click().run()
    assert any(m.label == "AI credit left (estimate)" for m in at.metric)


def test_updated_files_replace_the_engine_in_memory(monkeypatch):
    """After an update on Streamlit Cloud, Python keeps running with the old modules."""
    import sys

    import fin_engine

    before = {n: m for n, m in sys.modules.items() if n == "fin_engine" or n.startswith("fin_engine.")}
    try:
        AppTest.from_file(APP, default_timeout=120).run()
        assert sys.modules["fin_engine"] is fin_engine  # up to date: kept
        monkeypatch.delattr(fin_engine, "LOADED_AT")  # as if loaded from an older version
        at = AppTest.from_file(APP, default_timeout=120).run()
        assert not at.exception
        assert sys.modules["fin_engine"] is not fin_engine
    finally:  # the other tests patch the original modules
        for n in [n for n in sys.modules if n == "fin_engine" or n.startswith("fin_engine.")]:
            del sys.modules[n]
        sys.modules.update(before)
