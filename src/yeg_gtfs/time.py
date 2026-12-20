"""Service-day clock math for the Edmonton GTFS-Realtime archive.

A transit service day ``D`` spans half-open local time:
    [D 04:00:00-06:00, (D + 1) 04:00:00-06:00)
which equals:
    [D 10:00:00Z, (D + 1) 10:00:00Z)
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, time, timedelta, timezone
from typing import TypeAlias

ARCHIVE_TZ = timezone(timedelta(hours=-6), name="UTC-06:00")
SERVICE_DAY_START_HOUR = 4
PRELOAD_START_HOUR = 2

_SERVICE_DAY_START = timedelta(hours=SERVICE_DAY_START_HOUR)
_SERVICE_DAY_END = timedelta(hours=24 + SERVICE_DAY_START_HOUR)
_UTC_TO_SERVICE_OFFSET = timedelta(hours=6 + SERVICE_DAY_START_HOUR)  # 10h

DateLike: TypeAlias = date | str
DateInput: TypeAlias = DateLike | tuple[DateLike, DateLike] | Sequence[DateLike]
TimeLike: TypeAlias = time | str


def parse_date(value: DateLike) -> date:
    """Parse an ISO ``YYYY-MM-DD`` string or plain ``date`` object.

    Rejects ``datetime`` instances explicitly because ``datetime`` is a
    subclass of ``date`` in Python.
    """
    if isinstance(value, str):
        return date.fromisoformat(value)
    if isinstance(value, datetime):
        raise TypeError(f"Expected date or 'YYYY-MM-DD' str, got datetime: {value!r}")
    if isinstance(value, date):
        return value
    raise TypeError(f"Expected date or str, got {type(value).__name__}")


def _parse_time_offset(value: TimeLike) -> timedelta:
    """Parse a wall-clock ``time`` or ``HH:MM[:SS]`` string into hours from 00:00.

    Accepts GTFS extended hours up to ``28:00:00``.
    """
    if isinstance(value, time):
        if value.tzinfo is not None:
            raise ValueError(f"Expected naive local time, got tz-aware time: {value!r}")
        return timedelta(
            hours=value.hour,
            minutes=value.minute,
            seconds=value.second,
            microseconds=value.microsecond,
        )
    if not isinstance(value, str):
        raise TypeError(f"Expected str or time, got {type(value).__name__}")

    parts = value.strip().split(":")
    if len(parts) not in (2, 3) or not all(p.isdigit() for p in parts):
        raise ValueError(f"Invalid time string {value!r}; expected 'HH:MM' or 'HH:MM:SS'")

    hours = int(parts[0])
    minutes = int(parts[1])
    seconds = int(parts[2]) if len(parts) == 3 else 0

    if not (0 <= minutes < 60 and 0 <= seconds < 60):
        raise ValueError(f"Invalid minutes/seconds in time string {value!r}")

    offset = timedelta(hours=hours, minutes=minutes, seconds=seconds)
    if offset > _SERVICE_DAY_END:
        raise ValueError(
            f"Time {value!r} exceeds the 28:00:00 service-day limit"
        )
    return offset


def _to_service_offset(offset: timedelta, *, is_end: bool) -> timedelta:
    """Place an offset onto the [04:00, 28:00] timeline for a service day."""
    if offset >= timedelta(hours=24):
        return offset
    if offset < _SERVICE_DAY_START:
        return offset + timedelta(hours=24)
    if offset == _SERVICE_DAY_START and is_end:
        return _SERVICE_DAY_END
    return offset


def service_date_of(ts: datetime) -> date:
    """Return the Edmonton transit service date for an aware timestamp."""
    if ts.tzinfo is None:
        raise ValueError(f"Expected timezone-aware datetime, got naive: {ts!r}")
    return (ts.astimezone(timezone.utc) - _UTC_TO_SERVICE_OFFSET).date()


def service_day_bounds(day: DateLike) -> tuple[datetime, datetime]:
    """Return the exact aware UTC ``[start, end)`` bounds for service day ``day``."""
    d = parse_date(day)
    start_local = datetime(d.year, d.month, d.day, SERVICE_DAY_START_HOUR, 0, 0, tzinfo=ARCHIVE_TZ)
    start_utc = start_local.astimezone(timezone.utc)
    return start_utc, start_utc + timedelta(days=1)


def preload_bounds(day: DateLike) -> tuple[datetime, datetime]:
    """Return the UTC ``[start, end)`` bounds of the 02:00-04:00 pre-load window.

    Inside service day ``D``'s file, the final two hours (D+1 02:00 to 04:00
    local) carry tomorrow's pre-loaded trips.
    """
    return window_bounds(
        day,
        (time(PRELOAD_START_HOUR, 0), time(SERVICE_DAY_START_HOUR, 0)),
    )


def window_bounds(
    day: DateLike,
    window: tuple[TimeLike, TimeLike],
) -> tuple[datetime, datetime]:
    """Convert a local service-day ``(start, end)`` window into aware UTC bounds.

    Hours ``04:00`` to ``23:59`` map to calendar day ``D``. Hours ``00:00`` to
    ``03:59`` (and GTFS extended hours ``24:00`` to ``28:00``) map to ``D + 1``.
    An end bound of ``"04:00"`` closes the service day at ``D + 1 04:00``.
    """
    if len(window) != 2:
        raise ValueError(f"Expected a (start, end) 2-tuple, got {window!r}")

    d = parse_date(day)
    start_raw = _parse_time_offset(window[0])
    end_raw = _parse_time_offset(window[1])

    start_off = _to_service_offset(start_raw, is_end=False)
    end_off = _to_service_offset(end_raw, is_end=True)

    if start_off >= end_off:
        raise ValueError(
            f"Empty or inverted service-day window {window!r} on {d.isoformat()}"
        )

    midnight_local = datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=ARCHIVE_TZ)
    start_utc = (midnight_local + start_off).astimezone(timezone.utc)
    end_utc = (midnight_local + end_off).astimezone(timezone.utc)
    return start_utc, end_utc


def resolve_dates(dates: DateInput) -> list[date]:
    """Normalize a single date, inclusive ``(start, end)`` tuple, or sequence.

    - ``str`` or ``date`` -> ``[date]``
    - 2-tuple ``(start, end)`` -> every day from ``start`` through ``end`` inclusive
    - any other ``Sequence`` (e.g. ``list``) -> sorted, deduplicated dates
    """
    if isinstance(dates, (str, date)):
        return [parse_date(dates)]

    if isinstance(dates, bytes) or not isinstance(dates, Sequence):
        raise TypeError(
            f"Expected date, str, (start, end) tuple, or sequence; got {type(dates).__name__}"
        )

    if len(dates) == 0:
        raise ValueError("dates cannot be empty")

    if isinstance(dates, tuple) and len(dates) == 2:
        start = parse_date(dates[0])
        end = parse_date(dates[1])
        if start > end:
            raise ValueError(f"start date {start} is after end date {end}")
        span = (end - start).days + 1
        return [start + timedelta(days=i) for i in range(span)]

    return sorted({parse_date(item) for item in dates})