"""News tab data: parsing Yahoo / RSS items and picking the latest article per source (offline)."""

import pandas as pd
import pytest

from fin_engine.data import news

NOW = pd.Timestamp("2026-12-16 15:00", tz="UTC")

YAHOO_ITEMS = [
    {"id": "1", "content": {
        "title": "Apple shares rise after iPhone sales beat",
        "summary": "Apple's stock gained 3% on Tuesday. Analysts raised targets.",
        "pubDate": "2026-12-16T12:00:00Z",
        "provider": {"displayName": "Reuters"},
        "canonicalUrl": {"url": "https://finance.yahoo.com/news/apple-1"},
    }},
    {"id": "2", "content": {
        "title": "Is Apple Stock a Buy Before Earnings?",
        "summary": "Barron's looks at what to expect from Apple's next quarter.",
        "pubDate": "2026-12-15T09:00:00Z",
        "provider": {"displayName": "Barrons.com"},
        "canonicalUrl": {"url": "https://finance.yahoo.com/m/barrons-apple"},
    }},
]

WSJ_RSS = """<?xml version="1.0"?><rss><channel>
<item><title>Apple Plans Bigger Push Into AI Chips</title>
<description>The iPhone maker is designing its own server chips. It hopes to cut costs.</description>
<link>https://www.wsj.com/tech/apple-ai-chips</link><pubDate>Tue, 16 Dec 2026 10:00:00 GMT</pubDate></item>
<item><title>Oil Prices Fall on Supply Worries</title><description>Brent dropped 2%.</description>
<link>https://www.wsj.com/oil</link><pubDate>Tue, 16 Dec 2026 14:00:00 GMT</pubDate></item>
</channel></rss>"""

GOOGLE_BARRONS = """<?xml version="1.0"?><rss><channel>
<item><title>Is Apple Stock a Buy Before Earnings? - Barron's</title>
<description>&lt;a href="x"&gt;Is Apple Stock a Buy Before Earnings?&lt;/a&gt;&amp;nbsp;&lt;font&gt;Barron's&lt;/font&gt;</description>
<link>https://news.google.com/rss/articles/abc</link><pubDate>Mon, 15 Dec 2026 09:05:00 GMT</pubDate><source url="https://www.barrons.com">Barron's</source></item>
<item><title>Apple's Old Story - Barron's</title><description>Apple's Old Story Barron's</description>
<link>https://news.google.com/rss/articles/old</link><pubDate>Mon, 01 Sep 2026 09:00:00 GMT</pubDate><source url="https://www.barrons.com">Barron's</source></item>
</channel></rss>"""


def test_parse_yahoo_new_and_old_formats():
    arts = news.parse_yahoo(YAHOO_ITEMS + [{"title": "Old style", "publisher": "WSJ", "link": "u", "providerPublishTime": 1797400000}])
    assert arts[0].bullet == "Apple's stock gained 3% on Tuesday."
    assert arts[0].source == "Yahoo Finance" and arts[0].publisher == "Reuters"
    assert arts[1].source == "Barron's"  # syndicated Barron's story
    assert arts[2].source == "WSJ" and arts[2].published is not None


def test_rss_google_news_has_no_fake_summary():
    arts = news.parse_rss(GOOGLE_BARRONS, "Barron's", "Google News")
    assert arts[0].title == "Is Apple Stock a Buy Before Earnings?"  # " - Barron's" removed
    assert arts[0].bullet is None and arts[1].bullet is None
    wsj = news.parse_rss(WSJ_RSS, "WSJ")
    assert wsj[0].bullet == "The iPhone maker is designing its own server chips."


@pytest.mark.parametrize(
    "company, short", [("Apple Inc.", "Apple"), ("NVIDIA CORP", "NVIDIA"), ("Microsoft Corp", "Microsoft"), ("Amazon.com, Inc.", "Amazon")]
)
def test_short_name(company, short):
    assert news.short_name(company) == short


def test_mentions_filters_to_the_company():
    assert news.mentions("Apple Plans Bigger Push", "AAPL", "Apple")
    assert news.mentions("AAPL hits record", "AAPL", "Apple")
    assert not news.mentions("Pineapple prices", "AAPL", "Apple")
    assert not news.mentions("turn it on", "ON", "ON Semiconductor")


def test_one_bullet_cuts_long_text():
    b = news.one_bullet("word " * 100)
    assert len(b) <= 240 and b.endswith("…")


def test_latest_by_source_picks_one_per_source(monkeypatch):
    def fake_get(url):
        return GOOGLE_BARRONS if "barrons" in url else WSJ_RSS if "dowjones" in url else "<rss><channel></channel></rss>"

    monkeypatch.setattr(news, "_get", fake_get)
    monkeypatch.setattr(news, "yahoo_news", lambda t: news.parse_yahoo(YAHOO_ITEMS))
    monkeypatch.setattr(news.pd.Timestamp, "now", classmethod(lambda cls, tz=None: NOW))
    cards, problems = news.latest_by_source("AAPL", "Apple Inc.")
    assert not problems
    assert cards["Yahoo Finance"].title == "Apple shares rise after iPhone sales beat"
    assert cards["WSJ"].title == "Apple Plans Bigger Push Into AI Chips"  # oil story filtered out
    barrons = cards["Barron's"]
    assert barrons.title == "Is Apple Stock a Buy Before Earnings?"
    assert barrons.bullet == "Barron's looks at what to expect from Apple's next quarter."  # from Yahoo's copy


def test_one_source_down_does_not_stop_the_others(monkeypatch):
    def boom(url):
        raise ConnectionError("feed down")

    monkeypatch.setattr(news, "_get", boom)
    monkeypatch.setattr(news, "yahoo_news", lambda t: news.parse_yahoo(YAHOO_ITEMS))
    monkeypatch.setattr(news.pd.Timestamp, "now", classmethod(lambda cls, tz=None: NOW))
    cards, problems = news.latest_by_source("AAPL", "Apple Inc.")
    assert cards["Yahoo Finance"] is not None
    assert cards["Barron's"].found_on == "Yahoo Finance"  # still found via Yahoo
    assert set(problems) == {"WSJ feeds", "Google News (WSJ)", "Google News (Barron's)"}
    assert cards["WSJ"] is None
