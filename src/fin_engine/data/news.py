"""The latest article about a company on Yahoo Finance, in The Wall Street Journal and in Barron's.

No AI and no API key: every bullet is the publisher's own one-line summary (the teaser
it gives away for free), cut to its first sentence. Article bodies are never fetched;
WSJ and Barron's are paywalled and their teasers are all that is public.

Where the articles come from:
* Yahoo Finance  - the ticker's news list (yfinance). Yahoo also syndicates many Barron's
                   and some WSJ stories with their summaries; those are filed under
                   Barron's / WSJ.
* WSJ            - Dow Jones' public RSS feeds (Markets, Business, Tech), filtered to the
                   company, plus a Google News search limited to wsj.com.
* Barron's       - Barron's has no RSS feed any more, so a Google News search limited
                   to barrons.com. Google News gives headlines only, no summary.
"""

from __future__ import annotations

import html
import logging
import re
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus
from xml.etree import ElementTree

import pandas as pd
import requests

log = logging.getLogger(__name__)

SOURCES = ("Yahoo Finance", "WSJ", "Barron's")
# Where each card looks (besides Yahoo, which also carries some WSJ and Barron's stories)
CARD_FEEDS = {
    "Yahoo Finance": ("Yahoo Finance",),
    "WSJ": ("WSJ feeds", "Google News (WSJ)"),
    "Barron's": ("Google News (Barron's)",),
}

WSJ_FEEDS = [
    "https://feeds.content.dowjones.io/public/rss/RSSMarketsMain",
    "https://feeds.content.dowjones.io/public/rss/WSJcomUSBusiness",
    "https://feeds.content.dowjones.io/public/rss/RSSWSJD",
]
GOOGLE_NEWS = "https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; fin-engine news reader)"}

# Publisher names as Yahoo / Google spell them -> our three groups
PUBLISHER_GROUP = {
    "barron's": "Barron's",
    "barrons.com": "Barron's",
    "barrons": "Barron's",
    "the wall street journal": "WSJ",
    "wall street journal": "WSJ",
    "wsj": "WSJ",
}
NAME_SUFFIXES = re.compile(
    r"[,.]?\s+(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|holdings?|group|sa|nv|ag|the)\.?$",
    re.IGNORECASE,
)


@dataclass
class Article:
    title: str
    source: str  # publisher group: "WSJ", "Barron's", or "Yahoo Finance" for everyone else
    publisher: str  # who wrote it, e.g. "Reuters" for a Yahoo item
    published: pd.Timestamp | None  # UTC
    url: str
    bullet: str | None  # publisher's own summary, first sentence; None if it gives none
    found_on: str = ""  # "Yahoo Finance", "WSJ feed" or "Google News"


# ----------------------------------------------------------------------------- text helpers
def clean_text(text: str | None) -> str:
    """Strip HTML tags and entities and collapse whitespace."""
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", html.unescape(text))
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def one_bullet(text: str | None, max_chars: int = 240) -> str | None:
    """First sentence of a summary, at most `max_chars` long."""
    text = clean_text(text)
    if not text:
        return None
    m = re.search(r"^(.+?[.!?])(\s+[A-Z\"“]|$)", text)
    sentence = m.group(1) if m else text
    if len(sentence) > max_chars:
        sentence = sentence[: max_chars - 1].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return sentence


def short_name(company: str) -> str:
    """'Apple Inc.' -> 'Apple', 'NVIDIA CORP' -> 'NVIDIA', 'Microsoft Corporation' -> 'Microsoft'."""
    name = company.strip()
    for _ in range(3):  # "Alphabet Inc. Class A" style tails are rare in the SEC list; suffixes can stack
        new = NAME_SUFFIXES.sub("", name).strip()
        if new == name:
            break
        name = new
    name = re.sub(r"\.com$", "", name, flags=re.IGNORECASE)
    if name.isupper() and len(name) > 4:  # SEC titles are often all caps: "NVIDIA CORP" keeps NVIDIA
        name = name.title() if " " in name else name
    return name


def mentions(text: str, ticker: str, name: str) -> bool:
    """True if a headline or summary is about the company (its short name, or its ticker)."""
    if name and re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE):
        return True
    # Tickers like A or ON are ordinary words, so only match 3+ letters, written in capitals.
    return len(ticker) >= 3 and re.search(rf"\b{re.escape(ticker.upper())}\b", text) is not None


def _time(value) -> pd.Timestamp | None:
    if value is None or value == "":
        return None
    try:
        if isinstance(value, (int, float)):
            return pd.Timestamp(value, unit="s", tz="UTC")
        if isinstance(value, str) and value[:4].isdigit():
            ts = pd.Timestamp(value)
        else:
            ts = pd.Timestamp(parsedate_to_datetime(value))
        return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    except (ValueError, TypeError):
        return None


def _group(publisher: str, default: str) -> str:
    return PUBLISHER_GROUP.get(publisher.strip().lower(), default)


# ----------------------------------------------------------------------------- Yahoo
def parse_yahoo(items: list[dict]) -> list[Article]:
    """yfinance news items -> Articles. Handles the new {'content': {...}} and the old flat format."""
    out = []
    for item in items or []:
        c = item.get("content", item)
        title = clean_text(c.get("title"))
        if not title:
            continue
        provider = c.get("provider")
        publisher = (provider.get("displayName") if isinstance(provider, dict) else None) or c.get("publisher") or "Yahoo Finance"
        url = (
            (c.get("canonicalUrl") or {}).get("url")
            or (c.get("clickThroughUrl") or {}).get("url")
            or c.get("link")
            or ""
        )
        out.append(
            Article(
                title=title,
                source=_group(publisher, "Yahoo Finance"),
                publisher=publisher,
                published=_time(c.get("pubDate") or c.get("displayTime") or c.get("providerPublishTime")),
                url=url,
                bullet=one_bullet(c.get("summary") or c.get("description")),
                found_on="Yahoo Finance",
            )
        )
    return out


def yahoo_news(ticker: str, count: int = 30) -> list[Article]:
    import yfinance as yf  # imported lazily so offline runs don't need it

    t = yf.Ticker(ticker)
    items = t.get_news(count=count) if hasattr(t, "get_news") else t.news
    return parse_yahoo(items)


# ----------------------------------------------------------------------------- RSS (WSJ, Google News)
def _get(url: str) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    return resp.text


def parse_rss(xml_text: str, source: str, found_on: str = "RSS") -> list[Article]:
    """Items of an RSS 2.0 feed. Google News titles end in ' - Publisher', which is removed."""
    root = ElementTree.fromstring(xml_text.encode("utf-8") if isinstance(xml_text, str) else xml_text)
    out = []
    for item in root.iter("item"):
        title = clean_text(item.findtext("title"))
        publisher = clean_text(item.findtext("source")) or source
        if not title:
            continue
        if publisher and title.endswith(f" - {publisher}"):
            title = title[: -len(publisher) - 3].strip()
        desc = clean_text(item.findtext("description"))
        # Google News descriptions only repeat the headline and the publisher: not a summary.
        bullet = None if not desc or desc.startswith(title[:40]) else one_bullet(desc)
        out.append(
            Article(
                title=title,
                source=_group(publisher, source),
                publisher=publisher,
                published=_time(item.findtext("pubDate")),
                url=clean_text(item.findtext("link")),
                bullet=bullet,
                found_on=found_on,
            )
        )
    return out


def google_news(name: str, site: str, source: str, days: int = 30) -> list[Article]:
    q = quote_plus(f'"{name}" site:{site} when:{days}d')
    return parse_rss(_get(GOOGLE_NEWS.format(q=q)), source, "Google News")


def wsj_feed_news(ticker: str, name: str) -> list[Article]:
    found = []
    for url in WSJ_FEEDS:
        for a in parse_rss(_get(url), "WSJ", "WSJ feed"):
            if mentions(f"{a.title} {a.bullet or ''}", ticker, name):
                found.append(a)
    return found


# ----------------------------------------------------------------------------- latest per source
def _key(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", title.lower())[:60]


def latest(articles: list[Article], days: int = 30, now: pd.Timestamp | None = None) -> Article | None:
    """Newest article published in the last `days` days. If the same story appears twice
    (e.g. a Barron's piece on Google News and syndicated on Yahoo), the copy with a summary wins."""
    now = now or pd.Timestamp.now(tz="UTC")
    recent = [a for a in articles if a.published is not None and now - pd.Timedelta(days=days) <= a.published <= now + pd.Timedelta(hours=1)]
    if not recent:
        return None
    newest = max(recent, key=lambda a: a.published)
    same = [a for a in recent if _key(a.title) == _key(newest.title) and a.bullet]
    if same and not newest.bullet:
        return Article(**{**newest.__dict__, "bullet": same[0].bullet})
    return newest


def latest_by_source(
    ticker: str, company: str | None = None, days: int = 30
) -> tuple[dict[str, Article | None], dict[str, str]]:
    """The newest article about the company from each of Yahoo Finance, WSJ and Barron's,
    and an error message for each place that could not be reached.

    Yahoo's card is the newest item on the ticker's Yahoo Finance news list, whoever wrote it.
    WSJ and Barron's cards are the newest story by that publisher, wherever it was found
    (their own feeds, Google News, or syndicated on Yahoo). One source failing never stops
    the others.
    """
    name = short_name(company) if company else ticker.upper()
    fetchers = {
        "Yahoo Finance": lambda: yahoo_news(ticker),
        "WSJ feeds": lambda: wsj_feed_news(ticker, name),
        "Google News (WSJ)": lambda: google_news(name, "wsj.com", "WSJ", days),
        "Google News (Barron's)": lambda: google_news(name, "barrons.com", "Barron's", days),
    }
    found: list[Article] = []
    problems: dict[str, str] = {}
    for label, fetch in fetchers.items():
        try:
            found += fetch()
        except Exception as e:  # noqa: BLE001 - a news source is optional
            log.warning("News from %s failed: %s", label, e)
            problems[label] = f"{type(e).__name__}: {e}"[:200]
    cards = {
        "Yahoo Finance": latest([a for a in found if a.found_on == "Yahoo Finance"], days),
        "WSJ": latest([a for a in found if a.source == "WSJ"], days),
        "Barron's": latest([a for a in found if a.source == "Barron's"], days),
    }
    return cards, problems
