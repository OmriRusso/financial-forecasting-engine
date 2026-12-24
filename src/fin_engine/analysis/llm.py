"""Filing analysis with Claude: executive summary, material changes, peers and Q&A.

How it stays grounded:
* The filing sections are sent as documents with citations switched on. Claude then
  returns, for each statement, the exact sentences of the filing it relies on, and the
  app shows them as numbered quotes, so every claim can be checked.
* The filing's headline figures (revenue, profit, cash flow) come from the SEC's structured
  data as one more citable document, because the text sections often leave out the totals.
* The engine's own numbers (history and forecast) go in as clearly labelled context,
  so the model can relate the story to the forecast without inventing figures.

How it stays cheap:
* Every answer is saved in the disk cache (.cache/llm/), keyed by filing, task and
  question: asking the same thing twice costs nothing.
* The filing is placed first in the request and marked for prompt caching, so follow-up
  questions about the same filing within a few minutes reuse it at a tenth of the price.
* Every paid request is logged with its cost (analysis/spending.py); requests that could
  pass the spending limit (default $5) are blocked before they are sent.

Without an API key nothing here runs; the rest of the engine is unaffected.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from fin_engine import config
from fin_engine.data.cache import DataCache
from fin_engine.analysis.spending import BudgetExceeded, DailyLimitReached, SpendingTracker, estimate_request_cost
from fin_engine.data.filings import SECTION_TITLES, Filing

# Models that accept the server-side refusal fallback ("default" picks the fallback model).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-fable-5-2", "claude-fable-5-1", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_TOKENS = 16000

SYSTEM_PROMPT = """You are a careful equity research analyst. You read SEC filings and explain them in plain English to a student analyst.

Rules:
- Use only the filing documents and the numbers given to you. Do not use outside knowledge about the company; when the documents don't answer something, say so.
- Back every statement taken from a filing with a citation of the exact sentences it comes from.
- Numbers from the forecasting engine are labelled as such. Call them the engine's forecast, never company guidance. The engine is a statistical model of past quarterly figures only: it has not read the filing, so never say it "reflects" or "expects" anything from the filing. You may say where the filing supports or contradicts its number.
- Be concise and specific: figures, percentages, products, segments and regions. No filler and no investment advice.
- Format with short Markdown headings (###) and bullet points."""

KEY_HELP = (
    "Add your Anthropic API key once with:\n"
    "    fin-engine --set-api-key\n"
    "(get a key at https://console.anthropic.com/settings/keys)."
)


class LLMError(RuntimeError):
    """The AI step could not run; the message says why and what to do."""


class ServiceUnavailable(LLMError):
    """A problem for the app's owner (key, credit, spending limit), not for the person asking.

    The web app shows its message to the owner only; visitors get a neutral "try again later".
    """


class LimitReached(ServiceUnavailable):
    """The spending limit, or the site's daily number of AI analyses, is reached."""

    def __init__(self, message: str, daily: bool = False):
        super().__init__(message)
        self.daily = daily


def llm_available() -> bool:
    return bool(config.anthropic_api_key())


@dataclass
class Quote:
    text: str  # exact sentences from the filing
    source: str  # which document/section they come from


@dataclass
class Analysis:
    """One AI answer: Markdown text with [n] markers, and the quotes they point to."""

    kind: str  # "summary", "changes", "peers" or "qa"
    title: str
    text: str
    quotes: list[Quote] = field(default_factory=list)
    model: str = ""
    usage: dict = field(default_factory=dict)
    cost_usd: float = 0.0
    truncated: bool = False  # the answer hit the length limit
    from_cache: bool = False

    def plain_text(self) -> str:
        """The answer without citation markers or Markdown, for the Excel box."""
        t = re.sub(r"\s?\[\d+\]", "", self.text)
        t = re.sub(r"^#+\s*", "", t, flags=re.M)
        t = t.replace("**", "")
        return re.sub(r"\n{3,}", "\n\n", t).strip()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Analysis":
        d = dict(d)
        d["quotes"] = [Quote(**q) for q in d.get("quotes", [])]
        return cls(**d)


# --------------------------------------------------------------------------- context
def engine_context(result: Any) -> str:
    """The engine's numbers for one run, as plain text for the prompt."""
    from fin_engine.report.excel import RATIO_TARGETS

    target = result.config.target

    def fmt(v: float) -> str:
        if v is None or pd.isna(v):
            return "n/a"
        return f"{v:.1%}" if target in RATIO_TARGETS else f"${v / 1e9:,.2f}B"

    y = result.features["y"].dropna().tail(4)
    lines = [f"Metric: {target.replace('_', ' ')} (quarterly)"]
    lines += [f"- Actual, quarter ending {d.date()}: {fmt(v)}" for d, v in y.items()]
    nq = result.next_quarter
    if nq:
        lines.append(f"- Engine forecast for the quarter ending {nq['period_end']}: {fmt(nq['forecast'])} (model: {nq['model']})")
    best = result.metrics.iloc[0]
    mape = best.get("MAPE_%")
    if mape is not None and not pd.isna(mape):
        lines.append(f"- Best model's average error on the {result.config.test_size} held-out quarters: {mape:.1f}%")
    return "\n".join(lines)


def _figures_document(filing: Filing, figures: str) -> dict:
    """The filing's headline figures (fin_engine.data.reported) as a citable document."""
    return {
        "type": "document",
        "source": {"type": "text", "media_type": "text/plain", "data": figures},
        "title": f"{filing.label} - Reported figures (SEC structured data)",
        "citations": {"enabled": True},
    }


def _documents(filing: Filing, tag: str = "") -> list[dict]:
    """One citable document per section of the filing."""
    docs = []
    for key, text in filing.sections.items():
        title = f"{tag}{filing.label} - {SECTION_TITLES.get(key, key)}"
        docs.append(
            {
                "type": "document",
                "source": {"type": "text", "media_type": "text/plain", "data": text},
                "title": title,
                "citations": {"enabled": True},
            }
        )
    return docs


# --------------------------------------------------------------------------- analyst
class FilingAnalyst:
    """Runs the four analyses. `client` can be replaced by a fake in tests."""

    def __init__(
        self,
        client: Any = None,
        model: str = config.LLM_MODEL,
        cache: DataCache | None = None,
        refresh: bool = False,
        spending: SpendingTracker | None = None,
    ):
        self._client = client
        self.model = model
        self.cache = cache if cache is not None else DataCache(refresh=refresh)
        self.spending = spending if spending is not None else SpendingTracker()

    @property
    def client(self) -> Any:
        if self._client is None:
            key = config.anthropic_api_key()
            if not key:
                raise ServiceUnavailable("The AI analysis needs an Anthropic API key.\n" + KEY_HELP)
            import anthropic  # imported here so the engine runs without the package

            self._client = anthropic.Anthropic(api_key=key)
        return self._client

    # ---------------------------------------------------------------- the four tasks
    def summarize(self, filing: Filing, context: str = "", figures: str = "") -> Analysis:
        """`context`: the engine's numbers (engine_context). `figures`: the totals the filing reports (reported_figures)."""
        task = (
            f"Write an executive summary of this {filing.form} ({filing.label}). Use these headings:\n"
            "### Results: revenue, profit and cash flow for the period and what drove them.\n"
            "### Risks: the 3 to 5 risks that matter most now.\n"
            "### Outlook: what management says about coming periods (guidance, plans, trends). If they give none, say so.\n"
        )
        docs, key = _documents(filing), [filing.accession, context]
        if figures:
            # After the filing's sections, so follow-up questions still reuse the cached filing.
            docs[-1]["cache_control"] = {"type": "ephemeral"}
            docs.append(_figures_document(filing, figures))
            key.append(figures)
        if context:
            task += (
                "### How this relates to the forecast: 2 or 3 bullets comparing the filing's story with the engine's numbers below.\n"
                f"\nForecasting engine output (computed from SEC data, not stated in the filing):\n{context}\n"
            )
        if figures:
            task += (
                "\nThe document titled 'Reported figures' holds the totals this filing reports, from its financial statements. "
                "Start Results with revenue, net income and operating cash flow from it, naming the period each one covers "
                "(cash flow is often year to date), then use the other documents for what drove them.\n"
            )
        task += "\nKeep it under 350 words."
        return self._run("summary", f"Executive summary: {filing.label}", docs, task, key)

    def material_changes(self, current: Filing, previous: Filing) -> Analysis:
        task = (
            f"Compare the CURRENT filing ({current.label}) with the PREVIOUS one ({previous.label}). "
            "List only the material changes: new or removed risk factors, wording that signals a different level of risk, "
            "shifts in revenue mix, margins, costs or cash flow and their stated causes, and changed guidance or plans. "
            "Group them under ### Risks, ### Results and drivers and ### Outlook. For each change say what it was before "
            "and what it is now, citing both filings where possible. Skip boilerplate that did not change; if nothing "
            "material changed in an area, say so in one line. Keep it under 400 words."
        )
        docs = _documents(current, "CURRENT: ") + _documents(previous, "PREVIOUS: ")
        title = f"Material changes: {current.label} vs {previous.form} for period ending {previous.report_date}"
        return self._run("changes", title, docs, task, [current.accession, previous.accession])

    def compare_peers(self, ticker: str, table_text: str, context: str = "") -> Analysis:
        task = (
            f"Compare {ticker} with its peers using only the table below, which the forecasting engine computed from "
            "each company's SEC filings. Fiscal calendars differ, so the latest quarters end on different dates; the "
            "last-12-months figures are the fairest comparison.\n"
            f"### Where {ticker} stands: 3 or 4 bullets on growth, profitability and cash generation versus the peers, quoting the numbers.\n"
            "### What stands out: 2 bullets on the biggest differences and what they could mean for the forecast.\n"
            "Keep it under 250 words and use no numbers that are not in the table or the engine output.\n\n"
            f"{table_text}\n"
        )
        if context:
            task += f"\nForecasting engine output for {ticker}:\n{context}\n"
        return self._run("peers", f"Peer comparison: {ticker}", [], task, [ticker, table_text, context])

    def ask(self, filing: Filing, question: str) -> Analysis:
        question = question.strip()
        if not question:
            raise LLMError("Please type a question first.")
        task = (
            f"Answer this question about {filing.label}: {question}\n\n"
            "Answer only from the filing documents, quoting them. If they don't cover it, say "
            "\"The filing does not say.\" and suggest where else to look. Keep it under 200 words."
        )
        return self._run("qa", f"Q: {question}", _documents(filing), task, [filing.accession, question.lower()])

    # ---------------------------------------------------------------- plumbing
    def _run(self, kind: str, title: str, docs: list[dict], task: str, key_parts: list[str]) -> Analysis:
        # The prompt text is part of the key, so improving a prompt never serves an old answer.
        digest = hashlib.sha256(json.dumps([kind, self.model, SYSTEM_PROMPT, re.sub(r"\s+", " ", task.lower()), *key_parts]).encode()).hexdigest()[:16]
        before = len(self.cache.log)
        data = self.cache.json("llm", f"{kind}_{digest}", lambda: self._call(kind, title, docs, task).to_dict())
        result = Analysis.from_dict(data)
        result.from_cache = any(e.status in ("hit", "stale") for e in self.cache.log[before:])
        return result

    def _call(self, kind: str, title: str, docs: list[dict], task: str) -> Analysis:
        import anthropic

        chars = sum(len(d["source"]["data"]) for d in docs) + len(task) + len(SYSTEM_PROMPT)
        try:
            self.spending.check(estimate_request_cost(chars))
        except BudgetExceeded as e:
            raise LimitReached(str(e), daily=isinstance(e, DailyLimitReached)) from e

        content: list[dict] = [dict(d) for d in docs]
        if content and not any("cache_control" in d for d in content):
            # Cache the documents (the long, stable part) so follow-up questions reuse them.
            content[-1]["cache_control"] = {"type": "ephemeral"}
        content.append({"type": "text", "text": task})
        params: dict[str, Any] = dict(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": content}],
            output_config={"effort": config.LLM_EFFORT},
        )
        if self.model in FALLBACK_MODELS:
            # If a safety filter declines by mistake, the API retries on a fallback model.
            params.update(betas=[FALLBACK_BETA], fallbacks="default")
        try:
            with self.client.beta.messages.stream(**params) as stream:
                msg = stream.get_final_message()
        except anthropic.AuthenticationError as e:
            raise ServiceUnavailable("The Anthropic API key was not accepted. Check it, then save it again.\n" + KEY_HELP) from e
        except anthropic.PermissionDeniedError as e:
            raise ServiceUnavailable(f"The API key is not allowed to use {self.model}: {e.message}") from e
        except anthropic.RateLimitError as e:
            raise LLMError("Too many requests to the Anthropic API right now. Wait a minute and try again.") from e
        except anthropic.BadRequestError as e:
            if "credit" in str(e.message).lower():
                raise ServiceUnavailable("Your Anthropic account has no credit left. Add credit at https://console.anthropic.com/settings/billing") from e
            raise LLMError(f"The Anthropic API rejected the request: {e.message}") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"The Anthropic API returned an error ({e.status_code}). Try again in a moment.") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("Could not reach the Anthropic API. Check your internet connection.") from e

        result = _to_analysis(kind, title, msg, self.model)
        self.spending.record(kind, result.model, result.usage, result.cost_usd)
        if msg.stop_reason == "refusal":
            raise LLMError("The AI model declined to answer this request. Try rephrasing the question.")
        return result


def _to_analysis(kind: str, title: str, msg: Any, model: str) -> Analysis:
    """Join the text blocks, number each distinct quote and put [n] after the text it supports."""
    parts: list[str] = []
    quotes: list[Quote] = []
    index: dict[str, int] = {}
    for block in msg.content:
        if getattr(block, "type", None) != "text":
            continue
        parts.append(block.text)
        marks = []
        for c in getattr(block, "citations", None) or []:
            cited = re.sub(r"\s+", " ", getattr(c, "cited_text", "") or "").strip()
            if not cited:
                continue
            if cited not in index:
                quotes.append(Quote(cited, getattr(c, "document_title", "") or "filing"))
                index[cited] = len(quotes)
            if index[cited] not in marks:
                marks.append(index[cited])
        if marks:
            parts.append(" " + "".join(f"[{n}]" for n in marks))
    usage = _usage(msg)
    return Analysis(
        kind=kind,
        title=title,
        text="".join(parts).strip(),
        quotes=quotes,
        model=getattr(msg, "model", model) or model,
        usage=usage,
        cost_usd=estimate_cost(usage),
        truncated=msg.stop_reason == "max_tokens",
    )


def _usage(msg: Any) -> dict:
    u = getattr(msg, "usage", None)
    fields = ["input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"]
    return {f: int(getattr(u, f, 0) or 0) for f in fields}


def estimate_cost(usage: dict) -> float:
    """Approximate price of one answer in USD, from the token counts."""
    p = config.LLM_PRICE_PER_MTOK
    return (
        usage.get("input_tokens", 0) * p["input"]
        + usage.get("output_tokens", 0) * p["output"]
        + usage.get("cache_creation_input_tokens", 0) * p["cache_write"]
        + usage.get("cache_read_input_tokens", 0) * p["cache_read"]
    ) / 1e6
