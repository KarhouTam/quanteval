"""US/Eastern RTH session filtering and TradingView-aligned bar resampling."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date

import numpy as np
import pandas as pd

from quanteval.data.calendar import USEquityCalendar
from quanteval.exceptions import DataError
from quanteval.types import REQUIRED_OHLCV_COLUMNS, US_EASTERN, Timeframe, validate_ohlcv_frame

_OHLCV_AGG: dict[str, tuple[str, str]] = {
    'open': ('open', 'first'),
    'high': ('high', 'max'),
    'low': ('low', 'min'),
    'close': ('close', 'last'),
    'volume': ('volume', 'sum'),
}


def _hhmm_to_minutes(hhmm: str) -> int:
    parts = hhmm.strip().split(':')
    if len(parts) != 2:
        raise DataError(f'Invalid HH:MM time string {hhmm!r}')
    return int(parts[0]) * 60 + int(parts[1])


def filter_rth(
    df: pd.DataFrame,
    start: str = '09:30',
    end: str = '16:00',
    *,
    respect_early_closes: bool = True,
    early_closes: Mapping[date, str] | None = None,
) -> pd.DataFrame:
    """Filter an OHLCV DataFrame to US Regular Trading Hours in ``America/New_York``.

    Uses left-closed, right-open bounds ``[start, end)`` so ``09:30`` is included and
    ``16:00`` (the first after-hours bar) is excluded. When ``respect_early_closes=True``
    (default), scheduled NYSE/NASDAQ early-close days (e.g. ``13:00`` ET) are truncated
    at their early-close cutoff so illiquid after-hours prints are never treated as RTH.
    """
    normalized = validate_ohlcv_frame(df, require_tz=True)
    try:
        filtered = normalized.between_time(start, end, inclusive='left').copy()
    except (TypeError, ValueError) as exc:
        raise DataError(f'Invalid RTH session bounds ({start!r}, {end!r}): {exc}') from exc

    if not respect_early_closes or filtered.empty:
        return filtered

    idx_dates = filtered.index.date
    early_map = (
        dict(early_closes)
        if early_closes is not None
        else USEquityCalendar().early_closes(idx_dates.min(), idx_dates.max())
    )
    if not early_map:
        return filtered

    end_mins = _hhmm_to_minutes(end)
    mod = (
        filtered.index.hour.to_numpy() * 60.0
        + filtered.index.minute.to_numpy()
        + filtered.index.second.to_numpy() / 60.0
    )
    keep = np.ones(len(filtered), dtype=bool)
    for early_date, close_hhmm in early_map.items():
        cutoff = float(min(end_mins, _hhmm_to_minutes(close_hhmm)))
        day_mask = idx_dates == early_date
        if np.any(day_mask):
            keep &= ~(day_mask & (mod >= cutoff))
    return filtered.loc[keep].copy()


def infer_bar_minutes(df: pd.DataFrame) -> float | None:
    """Estimate the bar duration in minutes from consecutive timestamps."""
    if len(df) < 2:
        return None

    idx = df.index
    local_dates = idx.date
    diffs = pd.Series(idx).diff().iloc[1:]
    same_day_mask = local_dates[1:] == local_dates[:-1]
    same_day_diffs = diffs[same_day_mask]
    same_day_diffs = same_day_diffs[same_day_diffs > pd.Timedelta(0)]

    if not same_day_diffs.empty:
        return float(same_day_diffs.median() / pd.Timedelta(minutes=1))

    positive_diffs = diffs[diffs > pd.Timedelta(0)]
    if positive_diffs.empty:
        return None

    median_days = float(positive_diffs.median() / pd.Timedelta(days=1))
    if median_days >= 0.8:
        return float(Timeframe.D1.minutes) if median_days < 5.0 else median_days * 390.0
    return float(positive_diffs.median() / pd.Timedelta(minutes=1))


def infer_timeframe(df: pd.DataFrame) -> Timeframe | None:
    """Infer the closest canonical ``Timeframe`` from a bar DataFrame, if identifiable."""
    minutes = infer_bar_minutes(df)
    if minutes is None:
        return None
    mapping = {
        1: Timeframe.M1,
        5: Timeframe.M5,
        60: Timeframe.H1,
        240: Timeframe.H4,
        390: Timeframe.D1,
    }
    rounded = int(round(minutes))
    return mapping.get(rounded)


def _compute_bucket_timestamps(index: pd.DatetimeIndex, target: Timeframe) -> pd.DatetimeIndex:
    """Compute US/Eastern wall-clock bucket start timestamps anchored to 09:30 RTH."""
    local_naive = index.tz_localize(None)
    day_start = local_naive.normalize()

    if target is Timeframe.D1:
        bucket_naive = day_start + pd.Timedelta(hours=9, minutes=30)
    else:
        minute_of_day = (local_naive.hour * 60 + local_naive.minute).to_numpy(dtype=np.int64)
        anchors = np.where(
            minute_of_day < 240,
            0,
            np.where(minute_of_day < 570, 240, np.where(minute_of_day < 960, 570, 960)),
        )
        step = target.minutes
        bucket_minutes = anchors + ((minute_of_day - anchors) // step) * step
        bucket_naive = day_start + pd.to_timedelta(bucket_minutes, unit='m')

    buckets = bucket_naive.tz_localize(
        US_EASTERN,
        ambiguous=True,
        nonexistent='shift_forward',
    )
    buckets.name = 'timestamp'
    return buckets


def resample_bars(
    df: pd.DataFrame,
    target_timeframe: Timeframe | str,
    *,
    rth_only: bool = True,
) -> pd.DataFrame:
    """Resample US equity OHLCV bars with TradingView NASDAQ/NYSE 09:30 ET anchoring.

    Canonical anchors in ``America/New_York``:
    - ``5m``: ``09:30, 09:35, ..., 15:55`` (78 bars/day)
    - ``1h``: ``09:30, 10:30, 11:30, 12:30, 13:30, 14:30, 15:30`` (7 bars/day)
    - ``4h``: ``09:30`` (09:30-13:30) and ``13:30`` (13:30-16:00) (2 bars/day)
    - ``1d``: one bar per trading day anchored at ``09:30`` ET

    Raises ``DataError`` if attempting to resample from a coarser interval to a finer one.
    """
    target = Timeframe.parse(target_timeframe)
    work = validate_ohlcv_frame(df, require_tz=True)[list(REQUIRED_OHLCV_COLUMNS)]

    source_minutes = infer_bar_minutes(work)
    if source_minutes is not None and source_minutes > target.minutes + 1e-6:
        raise DataError(
            f'Cannot resample from coarser interval (~{source_minutes:g}m) '
            f'to finer timeframe {target.value} ({target.minutes}m)'
        )

    is_already_daily = source_minutes is not None and source_minutes >= Timeframe.D1.minutes
    if rth_only and not is_already_daily:
        work = filter_rth(work)
        if work.empty:
            raise DataError('No OHLCV bars remain after RTH filtering (09:30-16:00 ET)')

    buckets = _compute_bucket_timestamps(work.index, target)
    resampled = work.groupby(buckets, sort=True).agg(**_OHLCV_AGG)
    resampled.index.name = 'timestamp'

    if resampled.empty:
        raise DataError(f'Resampling to {target.value} produced an empty DataFrame')

    return validate_ohlcv_frame(resampled, require_tz=True)[list(REQUIRED_OHLCV_COLUMNS)]
