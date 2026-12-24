"""Strictly chronological train/test split (never shuffled)."""

from __future__ import annotations

import pandas as pd


def chronological_split(frame: pd.DataFrame, test_size: int, min_train_size: int = 12):
    """Last `test_size` rows are the test set; everything before is training.

    Raises if the index is not strictly increasing, since that would mean the
    'past' and 'future' are mixed up.
    """
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError("Index must be strictly increasing in time")
    if test_size < 1:
        raise ValueError("test_size must be >= 1")
    if len(frame) - test_size < min_train_size:
        raise ValueError(
            f"Only {len(frame)} usable quarters: need {min_train_size} for training "
            f"+ {test_size} for testing. Reduce test_size or min_train_size."
        )
    return frame.iloc[:-test_size], frame.iloc[-test_size:]
