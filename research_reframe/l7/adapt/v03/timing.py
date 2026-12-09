"""§3.7 real-data timing guard: the context skip's latest timestamp must be strictly before the label's entry time.

Synthetic / current real contract: skip tokens use day-t close data (15:00); labels enter at the t+1 open (09:30 next day).
If a later stage moves entry to the 14:55 VWAP of day t, close-t tokens become future information and this assert fires.
"""
from __future__ import annotations

import dataclasses
import datetime as dt


@dataclasses.dataclass(frozen=True)
class TimingSpec:
    skip_latest_day_offset: int = 0                 # skip uses data up to day t
    skip_latest_time: dt.time = dt.time(15, 0)      # day-t close
    entry_day_offset: int = 1                       # label enters on day t+1
    entry_time: dt.time = dt.time(9, 30)            # at the open


def assert_skip_before_entry(spec: TimingSpec) -> None:
    skip = (spec.skip_latest_day_offset, spec.skip_latest_time)
    entry = (spec.entry_day_offset, spec.entry_time)
    if not skip < entry:
        raise AssertionError(f"context skip latest timestamp {skip} is not strictly before label entry {entry}")
