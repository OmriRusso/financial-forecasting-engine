"""A local spending limit for AI requests.

Every paid request to the Claude API is written to a small CSV file (config.SPENDING_LOG)
with its date, task, token counts and cost. Before each new request the total is checked:

* below 80% of the budget: the request runs;
* from 80%: it still runs, and the app and terminal show a warning;
* if the request could take the total over the budget: it is blocked, with a message
  saying how to raise the limit (fin-engine --set-budget 10).

Answers served from the disk cache are free and are not logged. The costs are estimates
from the token counts; the Anthropic Console's own spend limit is the hard backstop.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from fin_engine import config

FIELDS = ["time", "task", "model", "input_tokens", "output_tokens", "cache_write_tokens", "cache_read_tokens", "cost_usd"]


class BudgetExceeded(RuntimeError):
    """The AI spending limit would be passed; the message says how to raise it."""


class DailyLimitReached(BudgetExceeded):
    """The public site has used its paid AI analyses for today (web app visitors only)."""


@dataclass
class SpendingStatus:
    spent: float
    limit: float
    requests: int
    today: int = 0  # paid requests made today
    spent_today: float = 0.0

    @property
    def left(self) -> float:
        return max(self.limit - self.spent, 0.0)

    @property
    def share(self) -> float:
        return self.spent / self.limit if self.limit > 0 else 1.0

    @property
    def level(self) -> str:
        """'ok', 'warn' (80% or more used) or 'blocked' (limit reached)."""
        if self.spent >= self.limit:
            return "blocked"
        return "warn" if self.share >= config.AI_WARN_SHARE else "ok"

    def describe(self) -> str:
        return f"${self.spent:.2f} of ${self.limit:.2f} used on AI requests ({self.requests} so far)"


class SpendingTracker:
    """Reads and appends the spending log. Path and limit are read when used, so tests can change them."""

    def __init__(self, path: Path | None = None, limit: float | None = None, daily_limit: int | None = None):
        """daily_limit: most paid requests per day (None = no daily limit, as in the Terminal)."""
        self._path, self._limit, self.daily_limit = path, limit, daily_limit

    @property
    def path(self) -> Path:
        return Path(self._path or config.SPENDING_LOG)

    @property
    def limit(self) -> float:
        return self._limit if self._limit is not None else config.ai_budget_usd()

    def rows(self) -> list[dict]:
        """Every logged request, oldest first, with cost_usd as a number (damaged lines skipped)."""
        out: list[dict] = []
        if self.path.exists():
            with self.path.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    try:
                        row["cost_usd"] = float(row["cost_usd"])
                    except (KeyError, TypeError, ValueError):
                        continue  # a damaged line never stops the app
                    out.append(row)
        return out

    def status(self) -> SpendingStatus:
        rows = self.rows()
        today = date.today().isoformat()
        todays = [r for r in rows if str(r.get("time", "")).startswith(today)]
        return SpendingStatus(
            spent=sum(r["cost_usd"] for r in rows),
            limit=self.limit,
            requests=len(rows),
            today=len(todays),
            spent_today=sum(r["cost_usd"] for r in todays),
        )

    def check(self, estimated_cost: float = 0.0) -> SpendingStatus:
        """Raise BudgetExceeded if this request could take the total over the limit."""
        st = self.status()
        if self.daily_limit is not None and st.today >= self.daily_limit:
            raise DailyLimitReached(f"Today's {self.daily_limit} AI analyses for the website are used up ({st.today} so far).")
        if st.spent >= st.limit:
            raise BudgetExceeded(
                f"AI spending limit reached: {st.describe()}. AI requests are paused.\n"
                "To allow more, raise the limit in the Terminal, e.g.: fin-engine --set-budget 10"
            )
        if st.spent + estimated_cost > st.limit:
            raise BudgetExceeded(
                f"This request (about ${estimated_cost:.2f}) could pass your AI spending limit: {st.describe()}.\n"
                "To allow it, raise the limit in the Terminal, e.g.: fin-engine --set-budget 10"
            )
        return st

    def record(self, task: str, model: str, usage: dict, cost_usd: float) -> SpendingStatus:
        new = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(FIELDS)
            w.writerow(
                [
                    datetime.now().isoformat(timespec="seconds"),
                    task,
                    model,
                    usage.get("input_tokens", 0),
                    usage.get("output_tokens", 0),
                    usage.get("cache_creation_input_tokens", 0),
                    usage.get("cache_read_input_tokens", 0),
                    f"{cost_usd:.6f}",
                ]
            )
        return self.status()


def estimate_request_cost(input_chars: int, output_tokens: int = 3000) -> float:
    """Upper-end guess before sending: ~4 characters per token, documents written to the prompt cache."""
    p = config.LLM_PRICE_PER_MTOK
    return (input_chars / 4 * p["cache_write"] + output_tokens * p["output"]) / 1e6
