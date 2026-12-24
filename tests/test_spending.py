"""AI spending limit: log every paid request, warn at 80%, block at the limit."""

import pytest

from fin_engine import cli
from fin_engine.analysis.llm import FilingAnalyst, LLMError
from fin_engine.analysis.spending import BudgetExceeded, SpendingTracker, estimate_request_cost
from fin_engine.data.cache import DataCache
from test_llm import FakeClient, _filing

USAGE = {"input_tokens": 1000, "output_tokens": 100, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}


def test_status_levels(tmp_path):
    t = SpendingTracker(tmp_path / "log.csv", limit=5.0)
    assert t.status().spent == 0 and t.status().level == "ok"
    t.record("summary", "claude-opus-5-5", USAGE, 3.9)
    assert t.status().level == "ok"
    st = t.record("qa", "claude-opus-5-5", USAGE, 0.2)
    assert st.spent == pytest.approx(4.1) and st.requests == 2 and st.level == "warn"
    assert st.describe() == "$4.10 of $5.00 used on AI requests (2 so far)"
    t.record("qa", "claude-opus-5-5", USAGE, 0.9)
    assert t.status().level == "blocked"


def test_check_blocks_at_limit_and_before_overshooting(tmp_path):
    t = SpendingTracker(tmp_path / "log.csv", limit=1.0)
    t.check(0.5)
    t.record("summary", "m", USAGE, 0.8)
    with pytest.raises(BudgetExceeded, match="could pass"):
        t.check(0.3)
    t.check(0.1)
    t.record("summary", "m", USAGE, 0.2)
    with pytest.raises(BudgetExceeded, match="(?s)limit reached.*--set-budget"):
        t.check(0.0)


def test_damaged_log_lines_are_skipped(tmp_path):
    log = tmp_path / "log.csv"
    t = SpendingTracker(log, limit=5.0)
    t.record("qa", "m", USAGE, 0.5)
    with log.open("a") as f:
        f.write("garbage,line\n")
    assert t.status().spent == pytest.approx(0.5)


def test_estimate_grows_with_filing_length():
    assert estimate_request_cost(400_000) > estimate_request_cost(40_000) > 0
    assert estimate_request_cost(145_000) == pytest.approx(0.24, abs=0.02)  # a long 10-K


def test_analyst_logs_paid_requests_only(tmp_path, isolated_spending_log):
    fake = FakeClient()
    a = FilingAnalyst(client=fake, cache=DataCache(root=tmp_path / "c"))
    first = a.ask(_filing(), "What about China?")
    a.ask(_filing(), "What about China?")  # saved answer: free, not logged
    st = SpendingTracker().status()
    assert st.requests == 1 and st.spent == pytest.approx(first.cost_usd)
    assert isolated_spending_log.read_text().splitlines()[0].startswith("time,task,model")


def test_blocked_analyst_sends_nothing_but_saved_answers_still_work(tmp_path):
    fake = FakeClient()
    a = FilingAnalyst(client=fake, cache=DataCache(root=tmp_path / "c"))
    a.ask(_filing(), "Saved question")
    SpendingTracker().record("summary", "m", USAGE, 10.0)  # over the $5 test limit
    with pytest.raises(LLMError, match="--set-budget"):
        a.summarize(_filing())
    assert len(fake.calls) == 1  # the blocked request never reached the API
    assert a.ask(_filing(), "Saved question").from_cache


def test_cli_spending_and_set_budget(monkeypatch, capsys):
    saved = {}
    monkeypatch.setattr(cli, "save_env_value", lambda k, v: saved.update({k: v}))
    SpendingTracker().record("qa", "m", USAGE, 4.5)
    cli.main(["--spending"])
    out = capsys.readouterr().out
    assert "$4.50 of $5.00 used" in out and "WARNING: 90%" in out
    cli.main(["--set-budget", "10"])
    assert saved == {"AI_BUDGET_USD": "10"}
    with pytest.raises(SystemExit):
        cli.main(["--set-budget", "-1"])


def test_daily_limit_counts_todays_paid_requests(tmp_path):
    from fin_engine.analysis.spending import DailyLimitReached

    t = SpendingTracker(tmp_path / "log.csv", limit=5.0, daily_limit=2)
    t.record("qa", "m", USAGE, 0.1)
    st = t.record("qa", "m", USAGE, 0.2)
    assert st.today == 2 and st.spent_today == pytest.approx(0.3) and st.left == pytest.approx(4.7)
    with pytest.raises(DailyLimitReached):
        t.check(0.01)
    SpendingTracker(tmp_path / "log.csv", limit=5.0).check(0.01)  # no daily limit in the Terminal


def test_daily_limit_becomes_a_limit_reached_error(tmp_path):
    from fin_engine.analysis.llm import LimitReached

    tracker = SpendingTracker(tmp_path / "log.csv", limit=5.0, daily_limit=0)
    a = FilingAnalyst(client=FakeClient(), cache=DataCache(root=tmp_path), spending=tracker)
    with pytest.raises(LimitReached) as e:
        a.ask(_filing(), "q")
    assert e.value.daily


def test_cli_set_owner_password(monkeypatch, capsys):
    saved = {}
    monkeypatch.setattr(cli, "save_env_value", lambda k, v: saved.update({k: v}))
    answers = iter(["long-enough-pw", "long-enough-pw"])
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt="": next(answers))
    cli.main(["--set-owner-password"])
    assert saved == {"OWNER_PASSWORD": "long-enough-pw"} and "?owner" in capsys.readouterr().out
    answers = iter(["short"])
    with pytest.raises(SystemExit):
        cli.main(["--set-owner-password"])
