"""US equity regular-session early-close calendar utilities."""

from __future__ import annotations

from datetime import date


def us_equity_early_closes(year: int) -> dict[date, str]:
    """Return scheduled NYSE/NASDAQ 13:00 ET early-close dates for ``year``.

    Covers the three deterministic US equity scheduled half-days:
    - July 3 when Independence Day (July 4) falls on Tuesday-Friday
    - Day after Thanksgiving (Friday after the 4th Thursday in November)
    - December 24 when Christmas Day (December 25) falls on Tuesday-Friday
    """
    closes: dict[date, str] = {}
    if date(year, 7, 4).weekday() in (1, 2, 3, 4):
        closes[date(year, 7, 3)] = '13:00'

    nov1_weekday = date(year, 11, 1).weekday()
    first_thursday = 1 + (3 - nov1_weekday) % 7
    closes[date(year, 11, first_thursday + 22)] = '13:00'

    if date(year, 12, 25).weekday() in (1, 2, 3, 4):
        closes[date(year, 12, 24)] = '13:00'

    return closes


class USEquityCalendar:
    """Offline NYSE/NASDAQ early-close calendar implementing ``MarketCalendarProvider``."""

    name: str = 'us_equity'

    def early_closes(self, start: date, end: date) -> dict[date, str]:
        """Return ``{date: 'HH:MM'}`` early-close cutoffs in ``[start, end]``."""
        if end < start:
            return {}
        out: dict[date, str] = {}
        for yr in range(start.year, end.year + 1):
            for d, close_hhmm in us_equity_early_closes(yr).items():
                if start <= d <= end:
                    out[d] = close_hhmm
        return out
