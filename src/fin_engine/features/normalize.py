"""Normalize the long audit table into one clean, wide quarterly panel."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def to_quarterly_panel(fundamentals: pd.DataFrame) -> pd.DataFrame:
    """Pivot to one row per quarter and add derived ratios.

    Output index: period_end (sorted). Columns: base metrics plus
    free_cash_flow, operating_margin, net_margin, fcf_margin.
    """
    wide = fundamentals.pivot_table(index="period_end", columns="metric", values="value", aggfunc="last")
    wide.index = pd.DatetimeIndex(wide.index).astype("datetime64[ns]")
    wide = wide.sort_index()
    wide.columns.name = None

    rev = wide.get("revenue")
    if "operating_cash_flow" in wide and "capex" in wide:
        wide["free_cash_flow"] = wide["operating_cash_flow"] - wide["capex"]
    if rev is not None:
        safe_rev = rev.where(rev != 0)
        for num, name in [
            ("operating_income", "operating_margin"),
            ("net_income", "net_margin"),
            ("free_cash_flow", "fcf_margin"),
        ]:
            if num in wide:
                wide[name] = wide[num] / safe_rev

    wide = _keep_contiguous_tail(wide)
    wide["fiscal_quarter"] = wide.index.quarter  # calendar quarter of period end
    return wide


def _keep_contiguous_tail(wide: pd.DataFrame, max_gap_days: int = 100) -> pd.DataFrame:
    """Drop history before the most recent gap in quarterly coverage.

    Lags assume consecutive rows are consecutive quarters; a hole (e.g. a missing
    filing) would silently turn lag_1 into lag_2. We keep the longest recent run instead.
    """
    gaps = wide.index.to_series().diff().dt.days
    breaks = np.flatnonzero(gaps.to_numpy() > max_gap_days)
    if len(breaks):
        cut = breaks[-1]
        log.warning("Gap in quarterly data before %s; dropping %d earlier rows", wide.index[cut].date(), cut)
        wide = wide.iloc[cut:]
    return wide
