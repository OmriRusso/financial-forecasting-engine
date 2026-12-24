"""Central configuration. Every tunable lives here so runs are reproducible."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # folder holding pyproject.toml
ENV_FILE = PROJECT_ROOT / ".env"  # local settings, ignored by git


def read_env_file(path: Path = ENV_FILE) -> dict[str, str]:
    """KEY=value lines from a .env file (no extra dependency needed)."""
    out: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def save_env_value(key: str, value: str, path: Path = ENV_FILE) -> Path:
    """Store KEY=value in .env (keeping the other lines) so it is remembered for every run."""
    values = read_env_file(path)
    values[key] = value.strip()
    path.write_text("".join(f'{k}="{v}"\n' for k, v in values.items()))
    try:
        path.chmod(0o600)  # the file holds private keys: readable by this user only
    except OSError:
        pass
    return path


def save_sec_contact(contact: str, path: Path = ENV_FILE) -> Path:
    """Store the SEC contact in .env so it is remembered for every later run."""
    return save_env_value("SEC_USER_AGENT", contact, path)


def setting(name: str, default: str = "") -> str:
    """A private setting: from the environment first (on Streamlit Community Cloud the app copies
    its Secrets there), else from the project's .env file, else `default`."""
    return os.environ.get(name) or read_env_file().get(name, default)


def anthropic_api_key() -> str:
    """The Claude API key, from the environment or the project's .env ("" if none).

    Save it once with:  fin-engine --set-api-key   (asks for the key without showing it)
    """
    return setting("ANTHROPIC_API_KEY")


def owner_password() -> str:
    """Password that unlocks the owner panel in the web app ("" = owner panel switched off).

    Save it once with:  fin-engine --set-owner-password   (on Streamlit Cloud: OWNER_PASSWORD in Secrets)
    """
    return setting("OWNER_PASSWORD")


# --------------------------------------------------------------------------- AI spending limit
# Every paid AI request is logged here (date, task, tokens, cost). Kept outside .cache/ so
# clearing the cache never resets the spending total. Ignored by git.
SPENDING_LOG = Path(os.environ.get("FIN_ENGINE_SPENDING_LOG", PROJECT_ROOT / "ai_spending.csv"))
DEFAULT_AI_BUDGET_USD = 5.0
AI_WARN_SHARE = 0.8  # warn once 80% of the budget is used


def ai_budget_usd() -> float:
    """Most the app may spend on AI requests in total (USD). Change with: fin-engine --set-budget 10"""
    raw = setting("AI_BUDGET_USD")
    try:
        return float(raw) if raw else DEFAULT_AI_BUDGET_USD
    except ValueError:
        return DEFAULT_AI_BUDGET_USD


# Visitors of the public web app share these limits; the owner (unlocked with OWNER_PASSWORD)
# is never limited by them. Saved answers are free and never count.
DEFAULT_AI_DAILY_LIMIT = 5  # paid AI analyses per day for the whole site
DEFAULT_AI_PER_VISITOR_LIMIT = 2  # paid AI analyses per visitor (per browser session)


def _int_setting(name: str, default: int) -> int:
    try:
        return max(0, int(float(setting(name) or default)))
    except ValueError:
        return default


def ai_daily_limit() -> int:
    return _int_setting("AI_DAILY_LIMIT", DEFAULT_AI_DAILY_LIMIT)


def ai_per_visitor_limit() -> int:
    return _int_setting("AI_PER_VISITOR_LIMIT", DEFAULT_AI_PER_VISITOR_LIMIT)


# --------------------------------------------------------------------------- LLM settings
# Model used for the filing analysis. Prices (USD per million tokens) are used only to
# show an approximate cost next to each answer.
LLM_MODEL = os.environ.get("FIN_ENGINE_LLM_MODEL", "claude-opus-5-5")
LLM_EFFORT = "medium"  # low | medium | high | xhigh | max: how hard the model thinks
LLM_PRICE_PER_MTOK = {"input": 4.00, "output": 20.00, "cache_write": 5.00, "cache_read": 0.20}


# The SEC asks automated clients to identify themselves with a name and email, and
# answers "403 Forbidden" without one. Read from the environment, else from .env.
# Save it once with:  fin-engine --set-contact "Your Name your.email@example.com"
SEC_USER_AGENT = setting("SEC_USER_AGENT")

CACHE_DIR = Path(os.environ.get("FIN_ENGINE_CACHE", ".cache"))

# How long downloaded data is reused before it is fetched again (hours).
# Filings change once a quarter, prices once a trading day, the ticker list rarely.
CACHE_TTL_HOURS: dict[str, float] = {
    "sec_tickers": 7 * 24,
    "sec_facts": 24,
    "prices": 6,
    "sec_submissions": 24,  # list of a company's filings
    "sec_filings": 24 * 365,  # a filed document never changes
    "llm": 24 * 30,  # saved AI answers: the same question on the same filing costs nothing
    "sec_8k": 24 * 365,  # earnings press releases (management guidance): never change once filed
    "consensus": 12,  # analyst estimates from Yahoo Finance: move after every earnings report
}

# Core metrics we model. Each maps to an ordered list of us-gaap XBRL tags; the
# first tag that has data for a company wins (companies switch tags over time,
# e.g. Revenues -> RevenueFromContractWithCustomerExcludingAssessedTax after ASC 606).
XBRL_TAGS: dict[str, list[str]] = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "operating_cash_flow": [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ],
    "capex": [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
    ],
}


@dataclass(frozen=True)
class RunConfig:
    """Settings for one end-to-end run."""

    ticker: str
    target: str = "revenue"
    test_size: int = 8  # quarters held out at the end of the series
    lags: tuple[int, ...] = (1, 2, 4)
    rolling_windows: tuple[int, ...] = (4,)
    min_train_size: int = 12
    refit: bool = True  # expanding-window refit before each test step
    source: str = "live"  # "live" (yfinance + SEC EDGAR) or "sample" (offline synthetic)
    refresh: bool = False  # True ignores cached downloads and fetches fresh data
    output_dir: Path = field(default_factory=lambda: Path("outputs"))
    horizon: str = "quarter"  # "quarter": the next quarter; "year": every quarter to the end of the next fiscal year
    use_guidance: bool = True  # add the management-guidance models when the earnings releases give revenue guidance
