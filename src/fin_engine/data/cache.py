"""Disk cache for downloaded data, with an expiry per kind of data.

Why: SEC filings change once a quarter and prices once a day, but a user may run the
same ticker many times in a row. Downloading everything again each time is slow and
uses up the SEC's rate limit (10 requests per second per client). So every download is
saved under CACHE_DIR and reused until it is older than its time-to-live (TTL):

    .cache/
      sec/company_tickers.json             ticker -> CIK table      (TTL 7 days)
      sec/companyfacts_CIK0000320193.json  all XBRL facts of Apple   (TTL 24 hours)
      prices/AAPL_2009-06-27.csv           daily prices              (TTL 6 hours)

Rules, in order:
1. `refresh=True` skips the saved copy and always downloads (the "Refresh data" button).
2. A copy younger than its TTL is used as is: no network call at all.
3. Otherwise download a fresh copy and save it.
4. If that download fails but an older copy exists, use the older copy and say so,
   so the app keeps working when the SEC or Yahoo is slow or down.

Every lookup is recorded in `cache.log`, which the pipeline turns into plain-English
notes such as "SEC filings: from cache (downloaded 2.0 h ago)".
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from fin_engine.config import CACHE_DIR, CACHE_TTL_HOURS

log = logging.getLogger(__name__)

KIND_LABELS = {
    "sec_tickers": "SEC ticker list",
    "sec_facts": "SEC filings",
    "prices": "Share prices",
    "sec_submissions": "SEC filing list",
    "sec_filings": "Filing document",
    "llm": "AI answer",
    "sec_8k": "Earnings release",
    "consensus": "Analyst estimates",
}
IMMUTABLE_KINDS = {"sec_filings", "sec_8k"}  # a filed document never changes: Refresh does not fetch it again
QUIET_KINDS = {"sec_tickers", "sec_8k"}  # many small files: not listed one by one under the results
FOLDERS = {"prices": "prices", "llm": "llm"}  # every other kind is stored under sec/


@dataclass
class CacheEvent:
    """What happened for one piece of data: where it came from and how old it is."""

    kind: str  # "sec_tickers", "sec_facts" or "prices"
    name: str  # file name inside the cache folder
    status: str  # "hit" (fresh copy), "download", "refresh" (forced), "stale" (old copy, download failed)
    age_s: float = 0.0  # age of the data that was used, in seconds
    error: str = ""  # download error, for "stale"

    def describe(self) -> str:
        label = KIND_LABELS.get(self.kind, self.kind)
        if self.status == "hit":
            return f"{label}: from cache (downloaded {human_age(self.age_s)} ago)"
        if self.status == "stale":
            return f"{label}: download failed, using saved copy from {human_age(self.age_s)} ago ({self.error})"
        if self.status == "refresh":
            return f"{label}: downloaded now (refresh requested)"
        return f"{label}: downloaded now"


def human_age(seconds: float) -> str:
    if seconds < 90:
        return f"{int(seconds)} s"
    if seconds < 90 * 60:
        return f"{int(seconds // 60)} min"
    if seconds < 48 * 3600:
        return f"{seconds / 3600:.1f} h"
    return f"{seconds / 86400:.1f} days"


def _safe(name: str) -> str:
    """Readable, filesystem-safe file name (tickers like BRK.B or BF-B stay recognisable)."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


@dataclass
class DataCache:
    """Read-through cache: `cache.json(kind, name, download)` returns saved or fresh data."""

    root: Path = field(default_factory=lambda: Path(CACHE_DIR))
    refresh: bool = False
    ttl_hours: dict[str, float] = field(default_factory=lambda: dict(CACHE_TTL_HOURS))
    log: list[CacheEvent] = field(default_factory=list)
    clock: Callable[[], float] = time.time  # replaced in tests to fast-forward time
    _refreshed: set = field(default_factory=set, repr=False)  # files already re-downloaded by this cache object

    # -------------------------------------------------------------- public API
    def json(self, kind: str, name: str, download: Callable[[], Any]) -> Any:
        """JSON data (SEC responses)."""
        return self._get(kind, f"{_safe(name)}.json", download, json.dumps, json.loads)

    def frame(self, kind: str, name: str, download: Callable[[], pd.DataFrame]) -> pd.DataFrame:
        """A DataFrame with a DatetimeIndex (price history), stored as readable CSV."""

        def load(text: str) -> pd.DataFrame:
            df = pd.read_csv(StringIO(text), index_col=0, parse_dates=True)
            df.index.name = "date"
            return df

        return self._get(kind, f"{_safe(name)}.csv", download, lambda df: df.to_csv(), load)

    def text(self, kind: str, name: str, download: Callable[[], str]) -> str:
        """Plain text (filing documents)."""
        return self._get(kind, f"{_safe(name)}.txt", download, lambda t: t, lambda t: t)

    def clear(self) -> int:
        """Delete every cached file. Returns how many were removed."""
        n = 0
        for folder in ("sec", "prices", "llm"):
            for p in (self.root / folder).glob("*"):
                if p.is_file():
                    p.unlink()
                    n += 1
        return n

    def summary(self) -> list[str]:
        """One plain-English line per data source used in this run (ticker list left out)."""
        return [e.describe() for e in self.log if e.kind not in QUIET_KINDS]

    # -------------------------------------------------------------- internals
    def _path(self, kind: str, filename: str) -> Path:
        return self.root / FOLDERS.get(kind, "sec") / filename

    def _get(self, kind, filename, download, dump, load):
        path = self._path(kind, filename)
        age = self.clock() - path.stat().st_mtime if path.exists() else None
        ttl_s = self.ttl_hours.get(kind, 24.0) * 3600

        # With refresh, each file is fetched again only once per cache object (the ticker list is
        # used by several steps of one run), and filed documents are never fetched again.
        use_saved = not self.refresh or kind in IMMUTABLE_KINDS or path in self._refreshed
        if use_saved and age is not None and age <= ttl_s:
            try:
                value = load(path.read_text(encoding="utf-8"))
                self.log.append(CacheEvent(kind, filename, "hit", age))
                return value
            except (ValueError, OSError) as e:  # damaged file: fall through and download again
                log.warning("Ignoring unreadable cache file %s: %s", path, e)

        try:
            value = download()
        except Exception as e:
            if age is None:
                raise
            try:
                old = load(path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                raise e from None
            log.warning("Download of %s failed (%s); using cached copy", filename, e)
            self.log.append(CacheEvent(kind, filename, "stale", age, str(e)[:120]))
            return old

        self._write(path, dump(value))
        if self.refresh:
            self._refreshed.add(path)
        self.log.append(CacheEvent(kind, filename, "refresh" if self.refresh else "download"))
        return value

    def _write(self, path: Path, text: str) -> None:
        # Write to a temp file, then rename: a crash never leaves a half-written cache file.
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
        now = self.clock()
        os.utime(path, (now, now))  # the file's age follows the cache's clock
