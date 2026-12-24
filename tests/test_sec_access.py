"""Friendly errors when the SEC refuses a request, and saving the SEC contact once."""

import pytest

from fin_engine import cli, config
from fin_engine.data import sec_edgar
from fin_engine.data.sec_edgar import DataAccessError


class FakeResponse:
    def __init__(self, status):
        self.status_code = status

    def raise_for_status(self):
        pass

    def json(self):
        return {}


def test_missing_contact_gives_clear_message_without_calling_sec(monkeypatch):
    monkeypatch.setattr(sec_edgar, "SEC_USER_AGENT", "")
    monkeypatch.setattr(sec_edgar.requests, "get", lambda *a, **k: pytest.fail("should not call the SEC"))
    with pytest.raises(DataAccessError, match="--set-contact"):
        sec_edgar._download_json(sec_edgar.TICKER_MAP_URL)


def test_403_is_explained(monkeypatch):
    monkeypatch.setattr(sec_edgar, "SEC_USER_AGENT", "Jane Doe jane@example.com")
    monkeypatch.setattr(sec_edgar.requests, "get", lambda *a, **k: FakeResponse(403))
    with pytest.raises(DataAccessError, match="403 Forbidden"):
        sec_edgar._download_json(sec_edgar.TICKER_MAP_URL)


def test_set_contact_is_saved_and_read_back(tmp_path):
    env = tmp_path / ".env"
    env.write_text("OTHER=1\n")
    config.save_sec_contact("Jane Doe jane@example.com", env)
    assert config.read_env_file(env) == {"OTHER": "1", "SEC_USER_AGENT": "Jane Doe jane@example.com"}


def test_cli_set_contact_writes_env(tmp_path, monkeypatch, capsys):
    env = tmp_path / ".env"
    monkeypatch.setattr(cli, "save_sec_contact", lambda c: config.save_sec_contact(c, env))
    cli.main(["--set-contact", "Jane Doe jane@example.com"])
    assert "Saved" in capsys.readouterr().out
    assert config.read_env_file(env)["SEC_USER_AGENT"] == "Jane Doe jane@example.com"


def test_cli_prints_message_instead_of_traceback(monkeypatch, tmp_path):
    monkeypatch.setattr(sec_edgar, "SEC_USER_AGENT", "")
    monkeypatch.setattr("fin_engine.data.cache.CACHE_DIR", tmp_path)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["AAPL", "--out", str(tmp_path)])
    assert "Could not run AAPL" in str(exit_info.value.code)
    assert "--set-contact" in str(exit_info.value.code)
