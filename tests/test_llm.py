"""AI filing analysis with a fake Claude client: no API key, no network, no cost."""

from types import SimpleNamespace

import anthropic
import httpx2 as httpx
import pytest
from openpyxl import load_workbook

from fin_engine import config
from fin_engine.analysis import llm
from fin_engine.analysis.llm import FilingAnalyst, LLMError
from fin_engine.analysis.peers import company_snapshot, peer_table, table_as_text
from fin_engine.config import RunConfig, save_env_value
from fin_engine.data import sample, sec_edgar
from fin_engine.data.cache import DataCache
from fin_engine.data.filings import Filing
from fin_engine.features.normalize import to_quarterly_panel
from fin_engine.pipeline import run
from fin_engine.report.excel import export_workbook


def _filing(accession="0000320193-26-000105", form="10-K", report="2026-09-26"):
    return Filing(
        "AAPL", "Apple Inc.", 320193, form, accession, "2026-10-31", report, "aapl.htm",
        sections={"risk_factors": "Risk text. Supply chains are concentrated in Asia.", "mdna": "Total net sales increased 8%."},
    )


def _message(stop_reason="end_turn"):
    cite = lambda text, title: SimpleNamespace(cited_text=text, document_title=title)  # noqa: E731
    return SimpleNamespace(
        model="claude-opus-5-5",
        stop_reason=stop_reason,
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text="### Results\n- Revenue grew 8%", citations=None),
            SimpleNamespace(type="text", text=", driven by iPhone", citations=[cite("Total net sales increased 8%.", "AAPL 10-K - MD&A")]),
            SimpleNamespace(type="text", text=".\n### Risks\n- Supply chain in Asia", citations=[
                cite("Supply chains are  concentrated in Asia.", "AAPL 10-K - Risk factors"),
                cite("Total net sales increased 8%.", "AAPL 10-K - MD&A"),
            ]),
        ],
        usage=SimpleNamespace(input_tokens=10_000, output_tokens=1_000, cache_creation_input_tokens=20_000, cache_read_input_tokens=0),
    )


class FakeClient:
    """Mimics client.beta.messages.stream(...) -> context manager -> get_final_message()."""

    def __init__(self, message=None, error=None):
        self.message, self.error, self.calls = message or _message(), error, []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **params):
        self.calls.append(params)
        if self.error:
            raise self.error
        client = self

        class _S:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def get_final_message(self):
                return client.message

        return _S()


@pytest.fixture
def analyst(tmp_path):
    fake = FakeClient()
    return FilingAnalyst(client=fake, cache=DataCache(root=tmp_path)), fake


def test_summary_request_is_grounded_cached_and_has_fallback(analyst):
    a, fake = analyst
    out = a.summarize(_filing(), "Metric: revenue\n- Engine forecast: $120B")
    params = fake.calls[0]
    assert params["model"] == "claude-opus-5-5"
    assert params["output_config"] == {"effort": config.LLM_EFFORT}
    assert params["fallbacks"] == "default" and params["betas"] == [llm.FALLBACK_BETA]
    content = params["messages"][0]["content"]
    docs = [b for b in content if b["type"] == "document"]
    assert len(docs) == 2 and all(d["citations"] == {"enabled": True} for d in docs)
    assert docs[-1]["cache_control"] == {"type": "ephemeral"}  # filing cached for follow-ups
    assert "cache_control" not in docs[0]
    assert content[-1]["type"] == "text" and "Engine forecast: $120B" in content[-1]["text"]
    assert "Risk factors" in docs[0]["title"] and "AAPL 10-K" in docs[0]["title"]

    # Quotes are numbered once each and the markers follow the text they support.
    assert [q.text for q in out.quotes] == ["Total net sales increased 8%.", "Supply chains are concentrated in Asia."]
    assert "driven by iPhone [1]" in out.text and "Supply chain in Asia [2][1]" in out.text
    assert out.plain_text().startswith("Results\n- Revenue grew 8%, driven by iPhone.")
    assert "[1]" not in out.plain_text()
    assert out.cost_usd == pytest.approx((10_000 * 4 + 1_000 * 20 + 20_000 * 5) / 1e6)
    assert not out.from_cache and not out.truncated


def test_same_request_twice_is_served_from_disk(analyst, tmp_path):
    a, fake = analyst
    first = a.ask(_filing(), "What about China?")
    again = FilingAnalyst(client=fake, cache=DataCache(root=tmp_path)).ask(_filing(), "  what about china?  ")
    assert len(fake.calls) == 1
    assert again.from_cache and again.text == first.text and again.quotes == first.quotes
    a.ask(_filing(), "Another question")
    assert len(fake.calls) == 2


def test_material_changes_sends_both_filings(analyst):
    a, fake = analyst
    out = a.material_changes(_filing(), _filing("0000320193-25-000100", report="2025-09-27"))
    titles = [b["title"] for b in fake.calls[0]["messages"][0]["content"] if b["type"] == "document"]
    assert sum(t.startswith("CURRENT: ") for t in titles) == 2 and sum(t.startswith("PREVIOUS: ") for t in titles) == 2
    assert out.kind == "changes" and "2025-09-27" in out.title


def test_peer_commentary_has_no_documents(analyst):
    a, fake = analyst
    a.compare_peers("AAPL", "| Ticker | Revenue |\n| AAPL | $1B |")
    content = fake.calls[0]["messages"][0]["content"]
    assert [b["type"] for b in content] == ["text"] and "| AAPL | $1B |" in content[0]["text"]


def test_refusal_and_truncation(tmp_path):
    with pytest.raises(LLMError, match="declined"):
        FilingAnalyst(client=FakeClient(_message("refusal")), cache=DataCache(root=tmp_path)).ask(_filing(), "q")
    out = FilingAnalyst(client=FakeClient(_message("max_tokens")), cache=DataCache(root=tmp_path / "b")).ask(_filing(), "q")
    assert out.truncated


def test_api_errors_become_readable_messages(tmp_path):
    resp = httpx.Response(401, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    err = anthropic.AuthenticationError("invalid x-api-key", response=resp, body=None)
    with pytest.raises(LLMError, match="not accepted"):
        FilingAnalyst(client=FakeClient(error=err), cache=DataCache(root=tmp_path)).ask(_filing(), "q")
    resp = httpx.Response(400, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    err = anthropic.BadRequestError("Your credit balance is too low", response=resp, body=None)
    with pytest.raises(LLMError, match="no credit"):
        FilingAnalyst(client=FakeClient(error=err), cache=DataCache(root=tmp_path)).ask(_filing(), "q2")


def test_without_a_key_it_explains_how_to_add_one(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "anthropic_api_key", lambda: "")
    assert not llm.llm_available()
    with pytest.raises(LLMError, match="--set-api-key"):
        FilingAnalyst(cache=DataCache(root=tmp_path)).ask(_filing(), "q")


def test_api_key_saved_next_to_the_sec_contact(tmp_path):
    env = tmp_path / ".env"
    save_env_value("SEC_USER_AGENT", "Jane Doe jane@example.com", env)
    save_env_value("ANTHROPIC_API_KEY", "sk-ant-test", env)
    assert config.read_env_file(env) == {"SEC_USER_AGENT": "Jane Doe jane@example.com", "ANTHROPIC_API_KEY": "sk-ant-test"}
    assert oct(env.stat().st_mode)[-3:] == "600"


def test_engine_context_and_excel_summary(tmp_path):
    result = run(RunConfig(ticker="DEMO", source="sample", output_dir=tmp_path))
    ctx = llm.engine_context(result)
    assert "Engine forecast for the quarter ending" in ctx and ctx.count("- Actual") == 4
    result.llm_summary = "Results\n- Revenue grew 8%, driven by iPhone."
    ws = load_workbook(export_workbook(result, tmp_path / "r.xlsx"))["Dashboard"]
    texts = [c.value for row in ws.iter_rows() for c in row if isinstance(c.value, str)]
    assert any("driven by iPhone" in t for t in texts)
    assert not any("No AI summary yet" in t for t in texts)


def test_peer_table_from_sec_data(tmp_path, monkeypatch):
    fund = sample.sample_fundamentals()

    def fake_fetch(ticker, cache=None):
        if ticker == "NOPE":
            raise ValueError("Ticker 'NOPE' not found in SEC ticker list")
        return fund

    monkeypatch.setattr(sec_edgar, "fetch_fundamentals", fake_fetch)
    table, problems = peer_table(["aapl", "MSFT", "nope", "AAPL"], DataCache(root=tmp_path))
    assert list(table.index) == ["AAPL", "MSFT"] and problems == ["NOPE: Ticker 'NOPE' not found in SEC ticker list"]

    panel = to_quarterly_panel(fund)
    snap = company_snapshot(panel)
    last4 = panel.tail(4)
    assert snap["revenue_ttm"] == pytest.approx(last4["revenue"].sum())
    assert snap["operating_margin_ttm"] == pytest.approx(last4["operating_income"].sum() / last4["revenue"].sum())
    assert snap["revenue_yoy"] == pytest.approx(panel["revenue"].iloc[-1] / panel["revenue"].iloc[-5] - 1)
    text = table_as_text(table)
    assert text.splitlines()[2].startswith("| AAPL | ") and "%" in text and "B" in text
