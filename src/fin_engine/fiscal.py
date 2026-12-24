"""Fiscal calendar: turn a quarter-end date into the name the company (and analysts) use.

Many companies' fiscal years don't follow the calendar. Apple's year ends in late
September, so the quarter ending 2026-12-26 is Apple's *fiscal Q1 2027*; Nvidia's ends
in late January, so the quarter ending 2027-01-24 is Nvidia's *fiscal Q4 2027*. Sites
such as TipRanks or Yahoo Finance use these fiscal names, so the app shows them too.

The fiscal year end is read from the data itself: every 10-K reports a full-year
figure, and the engine derives Q4 from it, so quarters whose value came from a 10-K
end on the fiscal year end. A fiscal year is named after the calendar year it ends in
(the convention of Apple, Microsoft, Nvidia, Walmart and the SEC's own data).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

TOLERANCE_DAYS = 10  # 52/53-week years end on a weekday, so the date moves by up to a week


@dataclass(frozen=True)
class FiscalCalendar:
    """Fiscal year end as (month, day), e.g. (9, 26) for Apple, (12, 31) for Microsoft's calendar quarters."""

    end_month: int = 12
    end_day: int = 31

    @classmethod
    def from_fundamentals(cls, fundamentals: pd.DataFrame) -> "FiscalCalendar":
        """Fiscal year end from the newest quarter whose value came from a 10-K."""
        if fundamentals is None or fundamentals.empty or "source_form" not in fundamentals:
            return cls()
        annual = fundamentals[fundamentals["source_form"].astype(str).str.startswith("10-K")]
        if annual.empty:
            return cls()
        # The most common month/day among the latest few year ends (robust to one odd filing).
        ends = pd.to_datetime(annual["period_end"]).drop_duplicates().sort_values().tail(4)
        latest = ends.iloc[-1]
        return cls(int(latest.month), int(latest.day))

    def _year_end_in(self, year: int) -> pd.Timestamp:
        day = min(self.end_day, pd.Timestamp(year=year, month=self.end_month, day=1).days_in_month)
        return pd.Timestamp(year=year, month=self.end_month, day=day)

    def fiscal_year(self, period_end) -> int:
        """Fiscal year a quarter belongs to (named after the calendar year it ends in)."""
        p = pd.Timestamp(period_end)
        end = self._year_end_in(p.year)
        return p.year if p <= end + pd.Timedelta(days=TOLERANCE_DAYS) else p.year + 1

    def fiscal_year_end(self, fiscal_year: int) -> pd.Timestamp:
        return self._year_end_in(fiscal_year)

    def fiscal_quarter(self, period_end) -> int:
        """1-4: position of the quarter inside its fiscal year."""
        p = pd.Timestamp(period_end)
        prev_end = self.fiscal_year_end(self.fiscal_year(p) - 1)
        q = round((p - prev_end).days / 91.3)
        return int(min(max(q, 1), 4))

    def label(self, period_end) -> str:
        """'FY Q1 2027' style name."""
        return f"FY Q{self.fiscal_quarter(period_end)} {self.fiscal_year(period_end)}"

    @staticmethod
    def months(period_end) -> str:
        """Calendar months the quarter covers, e.g. 'Oct–Dec 2026' or 'Nov 2026–Jan 2027'."""
        end = pd.Timestamp(period_end) - pd.Timedelta(days=7)  # a quarter ending 1-7 Oct is a September quarter
        start = end - pd.Timedelta(days=60)
        if start.year == end.year:
            return f"{start:%b}–{end:%b %Y}"
        return f"{start:%b %Y}–{end:%b %Y}"

    def long_label(self, period_end) -> str:
        """'FY Q1 2027 (Oct–Dec 2026)'."""
        return f"{self.label(period_end)} ({self.months(period_end)})"

    @property
    def is_calendar(self) -> bool:
        return self.end_month == 12 and self.end_day >= 21


__all__ = ["FiscalCalendar"]
