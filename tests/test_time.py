"""Tests for :mod:`yeg_gtfs.time` service-day clock math.

The archive is fixed at UTC-6 (America/Regina, no DST), so a service day
``D`` is the half-open UTC interval ``[D 10:00Z, (D+1) 10:00Z)``.

Every ``window_bounds`` expectation below names its service day explicitly:
the same wall-clock window on a different ``D`` yields different UTC dates.
"""

from datetime import date, datetime, time, timedelta, timezone

import pytest

from yeg_gtfs.time import (
    ARCHIVE_TZ,
    parse_date,
    preload_bounds,
    resolve_dates,
    service_date_of,
    service_day_bounds,
    window_bounds,
)

UTC = timezone.utc

# The service day every window_bounds case below is anchored to.
D = "2026-12-04"
D_BOUNDS = (datetime(2026, 12, 4, 10, tzinfo=UTC), datetime(2026, 12, 5, 10, tzinfo=UTC))


def utc(*args: int) -> datetime:
    """Build an aware UTC datetime: ``utc(2026, 12, 4, 10)``."""
    return datetime(*args, tzinfo=UTC)


class TestServiceDateOf:
    @pytest.mark.parametrize(
        ("ts", "expected"),
        [
            # 10:00Z is the exact boundary: 09:59:59Z still belongs to D-1.
            (utc(2026, 12, 5, 9, 59, 59), date(2026, 12, 4)),
            (utc(2026, 12, 5, 10, 0, 0), date(2026, 12, 5)),
            (utc(2026, 12, 5, 10, 0, 0, 1), date(2026, 12, 5)),
            # Archive-local (UTC-6): 04:00 local starts the service day.
            (datetime(2026, 12, 5, 4, 0, 0, tzinfo=ARCHIVE_TZ), date(2026, 12, 5)),
            (datetime(2026, 12, 5, 3, 59, 59, tzinfo=ARCHIVE_TZ), date(2026, 12, 4)),
            # Non-archive offsets are normalised through UTC, not truncated.
            (datetime(2026, 12, 5, 15, 0, 0, tzinfo=timezone(timedelta(hours=5))), date(2026, 12, 5)),
            (datetime(2026, 12, 5, 3, 30, 0, tzinfo=timezone(timedelta(hours=5))), date(2026, 12, 4)),
        ],
    )
    def test_service_date(self, ts: datetime, expected: date) -> None:
        assert service_date_of(ts) == expected

    def test_naive_raises(self) -> None:
        with pytest.raises(ValueError, match="naive"):
            service_date_of(datetime(2026, 12, 5, 10, 0, 0))


class TestServiceDayBounds:
    @pytest.mark.parametrize("day", ["2026-12-04", date(2026, 12, 4)])
    def test_bounds(self, day: date | str) -> None:
        assert service_day_bounds(day) == D_BOUNDS

    def test_leap_day(self) -> None:
        assert service_day_bounds("2028-02-29") == (
            utc(2028, 2, 29, 10),
            utc(2028, 3, 1, 10),
        )

    def test_datetime_raises(self) -> None:
        with pytest.raises(TypeError):
            service_day_bounds(datetime(2026, 12, 4, 0, 0))


class TestWindowBounds:
    @pytest.mark.parametrize(
        ("window", "expected"),
        [
            # Daytime window stays on D.
            (("07:00", "09:00"), (utc(2026, 12, 4, 13), utc(2026, 12, 4, 15))),
            # Crosses midnight: D 23:30 local -> D+1 01:30 local.
            (("23:30", "01:30"), (utc(2026, 12, 5, 5, 30), utc(2026, 12, 5, 7, 30))),
            # Extended GTFS hours are the same instant as the 01:30 form.
            (("23:30", "25:30"), (utc(2026, 12, 5, 5, 30), utc(2026, 12, 5, 7, 30))),
            # Pre-load window at the tail of D's file: D+1 02:00-04:00 local.
            (("02:00", "04:00"), (utc(2026, 12, 5, 8), utc(2026, 12, 5, 10))),
            # An end bound of 04:00 closes the service day.
            (("04:00", "04:00"), D_BOUNDS),
            (("04:00", "28:00"), D_BOUNDS),
            # Start edge: 04:00 is the first instant of the service day.
            (("04:00", "05:00"), (utc(2026, 12, 4, 10), utc(2026, 12, 4, 11))),
            # 24:00 is next midnight, not a rejected value.
            (("23:00", "24:00"), (utc(2026, 12, 5, 5), utc(2026, 12, 5, 6))),
            # ``time`` objects and mixed inputs behave like their string forms.
            ((time(7, 0), time(9, 0)), (utc(2026, 12, 4, 13), utc(2026, 12, 4, 15))),
            ((time(7, 0), "09:00"), (utc(2026, 12, 4, 13), utc(2026, 12, 4, 15))),
        ],
    )
    def test_window(self, window, expected) -> None:
        assert window_bounds(D, window) == expected

    def test_extended_hours_match_crossing_form(self) -> None:
        assert window_bounds(D, ("23:30", "25:30")) == window_bounds(D, ("23:30", "01:30"))

    @pytest.mark.parametrize("window", [("04:00", "04:00"), ("04:00", "28:00")])
    def test_full_day_matches_service_day_bounds(self, window) -> None:
        assert window_bounds(D, window) == service_day_bounds(D)

    def test_preload_matches_window(self) -> None:
        assert preload_bounds(D) == window_bounds(D, ("02:00", "04:00"))

    def test_year_rollover(self) -> None:
        assert window_bounds("2026-12-31", ("23:00", "25:00")) == (
            utc(2027, 1, 1, 5),
            utc(2027, 1, 1, 7),
        )

    @pytest.mark.parametrize(
        ("window", "match"),
        [
            (("09:00", "07:00"), "inverted"),
            (("09:00", "09:00"), "inverted"),
            # 03:00 lands at the *end* of the service day (27h), so it inverts.
            (("03:00", "05:00"), "inverted"),
            # 28:00 is the inclusive limit; 28:30 exceeds it.
            (("04:00", "28:30"), "28:00:00"),
            (("28:30", "29:00"), "28:00:00"),
            (("07:60", "09:00"), "minutes/seconds"),
            (("7", "09:00"), "Invalid time string"),
        ],
    )
    def test_bad_window_raises(self, window, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            window_bounds(D, window)

    def test_tz_aware_time_raises(self) -> None:
        with pytest.raises(ValueError, match="tz-aware"):
            window_bounds(D, (time(7, 0, tzinfo=UTC), "09:00"))

    @pytest.mark.parametrize("window", [("07:00",), ("07:00", "08:00", "09:00")])
    def test_wrong_length_raises(self, window) -> None:
        with pytest.raises(ValueError, match="2-tuple"):
            window_bounds(D, window)


class TestResolveDates:
    @pytest.mark.parametrize("value", ["2026-12-04", date(2026, 12, 4)])
    def test_single(self, value: date | str) -> None:
        assert resolve_dates(value) == [date(2026, 12, 4)]

    def test_tuple_range_is_inclusive(self) -> None:
        assert resolve_dates(("2026-12-01", "2026-12-04")) == [
            date(2026, 12, 1),
            date(2026, 12, 2),
            date(2026, 12, 3),
            date(2026, 12, 4),
        ]

    def test_tuple_range_crosses_year(self) -> None:
        assert resolve_dates(("2026-12-31", "2027-01-02")) == [
            date(2026, 12, 31),
            date(2027, 1, 1),
            date(2027, 1, 2),
        ]

    def test_inverted_tuple_raises(self) -> None:
        with pytest.raises(ValueError, match="after end"):
            resolve_dates(("2026-12-05", "2026-12-01"))

    def test_list_is_sorted_and_deduplicated(self) -> None:
        assert resolve_dates(["2026-12-05", "2026-12-01", "2026-12-01"]) == [
            date(2026, 12, 1),
            date(2026, 12, 5),
        ]

    def test_two_element_list_is_not_a_range(self) -> None:
        # Deliberate API asymmetry: only a 2-tuple means a range.
        assert resolve_dates(["2026-12-01", "2026-12-05"]) == [
            date(2026, 12, 1),
            date(2026, 12, 5),
        ]

    def test_other_tuple_lengths_are_sets(self) -> None:
        assert resolve_dates(("2026-12-05", "2026-12-01", "2026-12-03")) == [
            date(2026, 12, 1),
            date(2026, 12, 3),
            date(2026, 12, 5),
        ]

    @pytest.mark.parametrize("value", [[], ()])
    def test_empty_raises(self, value) -> None:
        with pytest.raises(ValueError, match="empty"):
            resolve_dates(value)

    def test_datetime_raises(self) -> None:
        with pytest.raises(TypeError):
            resolve_dates(datetime(2026, 12, 4))

    def test_set_raises(self) -> None:
        # Sets are not a Sequence; callers must pass a list or tuple.
        with pytest.raises(TypeError):
            resolve_dates({"2026-12-01", "2026-12-05"})


class TestParseDate:
    def test_string(self) -> None:
        assert parse_date("2026-12-04") == date(2026, 12, 4)

    def test_date_object(self) -> None:
        assert parse_date(date(2026, 12, 4)) == date(2026, 12, 4)

    def test_datetime_rejected(self) -> None:
        with pytest.raises(TypeError):
            parse_date(datetime(2026, 12, 4))

    def test_garbage_rejected(self) -> None:
        with pytest.raises(ValueError):
            parse_date("not-a-date")

    def test_non_date_rejected(self) -> None:
        with pytest.raises(TypeError):
            parse_date(20261204)
