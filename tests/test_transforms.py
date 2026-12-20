"""Offline tests for :mod:`yeg_gtfs.transforms`.

Every case uses a synthetic ``pl.DataFrame().lazy()``. There is no network and
no file I/O here.
"""

from __future__ import annotations

from datetime import date, datetime, timezone

import polars as pl
import pytest

from yeg_gtfs.transforms import (
    ACTIVE_PERIODS_RAW_DTYPE,
    INFORMED_ENTITIES_DTYPE,
    deduplicate_trip_updates,
    enrich,
    exclude_preload,
    filter_alert_routes,
    filter_routes,
    filter_time_window,
    unpack_alerts,
)

UTC = timezone.utc

_TRIP_UPDATE_DEFAULTS = {
    "service_date": "2026-12-07",
    "fetched_at_utc": datetime(2026, 12, 7, 12, tzinfo=UTC),
    "trip_id": None,
    "route_id": None,
    "direction_id": None,
    "start_date": None,
    "vehicle_id": None,
    "trip_schedule_relationship": "SCHEDULED",
    "stop_sequence": 1,
    "stop_id": None,
    "arrival_time": None,
    "arrival_delay": None,
    "departure_time": None,
    "departure_delay": None,
    "stop_schedule_relationship": "SCHEDULED",
}


def ts(*args: int) -> datetime:
    """Build an aware UTC datetime: ``ts(2026, 12, 7, 12)``."""
    return datetime(*args, tzinfo=UTC)


def trip_updates_frame(rows: list[dict]) -> pl.LazyFrame:
    """Build a trip_updates-like lazy frame with stable column dtypes."""
    keys = set(_TRIP_UPDATE_DEFAULTS)
    for row in rows:
        keys.update(row)
    data = {
        key: [row.get(key, _TRIP_UPDATE_DEFAULTS.get(key)) for row in rows]
        for key in keys
    }
    return (
        pl.DataFrame(data)
        .with_columns(
            pl.col("service_date").cast(pl.String),
            pl.col("trip_id").cast(pl.String),
            pl.col("route_id").cast(pl.String),
            pl.col("vehicle_id").cast(pl.String),
            pl.col("start_date").cast(pl.String),
            pl.col("trip_schedule_relationship").cast(pl.String),
            pl.col("stop_schedule_relationship").cast(pl.String),
            pl.col("fetched_at_utc").cast(pl.Datetime("us", "UTC")),
            pl.col("departure_time").cast(pl.Datetime("us", "UTC")),
            pl.col("arrival_time").cast(pl.Datetime("us", "UTC")),
            pl.col("direction_id").cast(pl.Int32),
            pl.col("stop_sequence").cast(pl.Int32),
            pl.col("departure_delay").cast(pl.Int32),
            pl.col("arrival_delay").cast(pl.Int32),
        )
        .lazy()
    )


def row_keys(df: pl.DataFrame) -> list[tuple]:
    """Order-independent key for comparing dedup output across engines."""
    return sorted(
        (r["trip_id"], r["stop_sequence"], r["run_date"])
        for r in df.select(["trip_id", "stop_sequence", "run_date"]).to_dicts()
    )


# ---------------------------------------------------------------- run_date


class TestRunDateExpr:
    def test_dated_row_keeps_start_date(self) -> None:
        lf = trip_updates_frame(
            [
                {
                    "trip_id": "dated",
                    "stop_sequence": 1,
                    "start_date": "20261205",
                    "departure_time": ts(2026, 12, 8, 15),
                }
            ]
        )
        out = deduplicate_trip_updates(lf).collect()
        assert out["run_date"].to_list() == ["20261205"]

    @pytest.mark.parametrize(
        ("departure_time", "expected"),
        [
            (ts(2026, 12, 8, 1), "20261207"),
            (ts(2026, 12, 8, 7), "20261207"),
            (ts(2026, 12, 8, 10), "20261208"),
        ],
    )
    def test_null_start_date_derives_from_departure_time(
        self, departure_time: datetime, expected: str
    ) -> None:
        lf = trip_updates_frame(
            [
                {
                    "trip_id": "derived",
                    "stop_sequence": 1,
                    "start_date": None,
                    "departure_time": departure_time,
                }
            ]
        )
        out = deduplicate_trip_updates(lf).collect()
        assert out["run_date"].to_list() == [expected]

    def test_both_null_stays_genuine_null(self) -> None:
        lf = trip_updates_frame(
            [
                {
                    "trip_id": "skipped",
                    "stop_sequence": 1,
                    "start_date": None,
                    "departure_time": None,
                    "trip_schedule_relationship": "SKIPPED",
                }
            ]
        )
        out = deduplicate_trip_updates(lf).collect()
        assert out["run_date"].to_list() == [None]


# --------------------------------------------------------- filter_time_window


class TestFilterTimeWindow:
    def test_single_day_half_open(self) -> None:
        lf = pl.DataFrame(
            {
                "fetched_at_utc": [
                    ts(2026, 12, 7, 13, 59),
                    ts(2026, 12, 7, 14, 0),
                    ts(2026, 12, 7, 15, 59),
                    ts(2026, 12, 7, 16, 0),
                ]
            }
        ).lazy()
        out = filter_time_window(lf, ["2026-12-07"], ("08:00", "10:00")).collect()
        assert out["fetched_at_utc"].to_list() == [
            ts(2026, 12, 7, 14, 0),
            ts(2026, 12, 7, 15, 59),
        ]

    def test_multi_day_or_windows(self) -> None:
        lf = pl.DataFrame(
            {
                "fetched_at_utc": [
                    ts(2026, 12, 7, 14, 0),
                    ts(2026, 12, 8, 14, 0),
                    ts(2026, 12, 9, 14, 0),
                ]
            }
        ).lazy()
        out = filter_time_window(
            lf, ["2026-12-07", "2026-12-08"], ("08:00", "10:00")
        ).collect()
        assert out["fetched_at_utc"].to_list() == [
            ts(2026, 12, 7, 14, 0),
            ts(2026, 12, 8, 14, 0),
        ]

    def test_accepts_date_objects(self) -> None:
        lf = pl.DataFrame({"fetched_at_utc": [ts(2026, 12, 7, 14, 0)]}).lazy()
        out = filter_time_window(
            lf, [date(2026, 12, 7)], ("08:00", "10:00")
        ).collect()
        assert out.height == 1

    def test_empty_dates_raises(self) -> None:
        lf = pl.DataFrame({"fetched_at_utc": [ts(2026, 12, 7, 14, 0)]}).lazy()
        with pytest.raises(ValueError):
            filter_time_window(lf, [], ("08:00", "10:00"))

    @pytest.mark.parametrize("bad", ["2026-12-07", b"2026-12-07"])
    def test_bare_str_or_bytes_raises(self, bad) -> None:
        lf = pl.DataFrame({"fetched_at_utc": [ts(2026, 12, 7, 14, 0)]}).lazy()
        with pytest.raises(TypeError):
            filter_time_window(lf, bad, ("08:00", "10:00"))


# ------------------------------------------------------------ exclude_preload


class TestExcludePreload:
    def test_keep_and_drop_rules(self) -> None:
        rows = [
            {
                "label": "daytime",
                "trip_id": "a",
                "start_date": "20261207",
                "departure_time": ts(2026, 12, 7, 15),
            },
            {
                "label": "dated_owl",
                "trip_id": "b",
                "start_date": "20261207",
                "departure_time": ts(2026, 12, 8, 8, 30),
            },
            {
                "label": "null_owl",
                "trip_id": "c",
                "start_date": None,
                "departure_time": ts(2026, 12, 8, 8, 30),
            },
            {
                "label": "dated_preload",
                "trip_id": "d",
                "start_date": "20261208",
                "departure_time": ts(2026, 12, 8, 15),
            },
            {
                "label": "null_preload",
                "trip_id": "e",
                "start_date": None,
                "departure_time": ts(2026, 12, 8, 10, 3),
            },
            {
                "label": "null_times",
                "trip_id": "f",
                "start_date": None,
                "departure_time": None,
                "trip_schedule_relationship": "CANCELED",
            },
        ]
        lf = trip_updates_frame(rows)
        out = exclude_preload(lf).collect()
        assert out["label"].to_list() == [
            "daytime",
            "dated_owl",
            "null_owl",
            "null_times",
        ]

    def test_no_leftover_helper_columns(self) -> None:
        lf = trip_updates_frame([{"trip_id": "a", "start_date": "20261207"}])
        before = lf.collect_schema().names()
        after = exclude_preload(lf).collect_schema().names()
        assert after == before


# ------------------------------------------------- deduplicate_trip_updates


class TestDeduplicateTripUpdates:
    def test_drops_null_trip_id(self) -> None:
        lf = trip_updates_frame(
            [
                {"trip_id": None, "stop_sequence": 1, "start_date": "20261207"},
                {"trip_id": "keep", "stop_sequence": 1, "start_date": "20261207"},
            ]
        )
        out = deduplicate_trip_updates(lf).collect()
        assert out["trip_id"].to_list() == ["keep"]

    def test_separates_daytime_from_preload(self) -> None:
        rows = [
            {
                "trip_id": "dated",
                "stop_sequence": 1,
                "start_date": "20261207",
                "fetched_at_utc": ts(2026, 12, 7, 12),
            },
            {
                "trip_id": "dated",
                "stop_sequence": 1,
                "start_date": "20261208",
                "fetched_at_utc": ts(2026, 12, 8, 12),
            },
            {
                "trip_id": "nullstart",
                "stop_sequence": 1,
                "start_date": None,
                "departure_time": ts(2026, 12, 7, 15),
                "fetched_at_utc": ts(2026, 12, 7, 12),
            },
            {
                "trip_id": "nullstart",
                "stop_sequence": 1,
                "start_date": None,
                "departure_time": ts(2026, 12, 8, 10, 45),
                "fetched_at_utc": ts(2026, 12, 8, 12),
            },
        ]
        out = deduplicate_trip_updates(trip_updates_frame(rows)).collect()
        assert out.height == 4
        assert set(out["run_date"].to_list()) == {"20261207", "20261208"}

    def test_tie_breaker_prefers_departure_delay(self) -> None:
        base = {
            "trip_id": "34225084",
            "stop_sequence": 1,
            "start_date": "20261207",
            "fetched_at_utc": ts(2026, 12, 7, 12),
        }
        rows = [
            {**base, "departure_delay": None, "route_id": None, "vehicle_id": None},
            {**base, "departure_delay": 0, "route_id": None, "vehicle_id": None},
            {**base, "departure_delay": None, "route_id": "r", "vehicle_id": None},
            {**base, "departure_delay": None, "route_id": None, "vehicle_id": "v"},
        ]
        out = deduplicate_trip_updates(trip_updates_frame(rows)).collect()
        assert out.height == 1
        assert out["departure_delay"].to_list() == [0]

    def test_tie_breaker_route_beats_vehicle(self) -> None:
        base = {
            "trip_id": "34225084",
            "stop_sequence": 1,
            "start_date": "20261207",
            "fetched_at_utc": ts(2026, 12, 7, 12),
            "departure_delay": None,
        }
        rows = [
            {**base, "route_id": "r", "vehicle_id": None},
            {**base, "route_id": None, "vehicle_id": "v"},
        ]
        out = deduplicate_trip_updates(trip_updates_frame(rows)).collect()
        assert out.height == 1
        assert out["route_id"].to_list() == ["r"]

    @pytest.mark.parametrize(
        ("earlier", "later", "expected"),
        [
            ("CANCELED", "SCHEDULED", "SCHEDULED"),
            ("SCHEDULED", "CANCELED", "CANCELED"),
        ],
    )
    def test_dynamic_latest_wins(
        self, earlier: str, later: str, expected: str
    ) -> None:
        rows = [
            {
                "trip_id": "dynamic",
                "stop_sequence": 1,
                "start_date": "20261207",
                "fetched_at_utc": ts(2026, 12, 7, 12),
                "trip_schedule_relationship": earlier,
                "departure_delay": 0,
                "route_id": "r",
                "vehicle_id": "v",
            },
            {
                "trip_id": "dynamic",
                "stop_sequence": 1,
                "start_date": "20261207",
                "fetched_at_utc": ts(2026, 12, 7, 13),
                "trip_schedule_relationship": later,
                "departure_delay": 0,
                "route_id": "r",
                "vehicle_id": "v",
            },
        ]
        out = deduplicate_trip_updates(trip_updates_frame(rows)).collect()
        assert out.height == 1
        assert out["trip_schedule_relationship"].to_list() == [expected]

    def test_null_time_skipped_collapse(self) -> None:
        rows = [
            {
                "trip_id": "skipped",
                "stop_sequence": 1,
                "start_date": None,
                "departure_time": None,
                "trip_schedule_relationship": "SKIPPED",
            },
            {
                "trip_id": "skipped",
                "stop_sequence": 1,
                "start_date": None,
                "departure_time": None,
                "trip_schedule_relationship": "SKIPPED",
            },
        ]
        out = deduplicate_trip_updates(trip_updates_frame(rows)).collect()
        assert out.height == 1
        assert out["run_date"].to_list() == [None]

    def test_output_columns_and_dtype(self) -> None:
        lf = trip_updates_frame(
            [{"trip_id": "a", "stop_sequence": 1, "start_date": "20261207"}]
        )
        before = set(lf.collect_schema().names())
        out = deduplicate_trip_updates(lf).collect()
        assert set(out.columns) == before | {"run_date"}
        assert out.schema["run_date"] == pl.String

    def test_default_and_streaming_match(self) -> None:
        rows = [
            {"trip_id": None, "stop_sequence": 1, "start_date": "20261207"},
            {"trip_id": "a", "stop_sequence": 1, "start_date": "20261207"},
            {"trip_id": "a", "stop_sequence": 1, "start_date": "20261208"},
            {
                "trip_id": "b",
                "stop_sequence": 1,
                "start_date": None,
                "departure_time": ts(2026, 12, 8, 10, 45),
            },
            {
                "trip_id": "b",
                "stop_sequence": 1,
                "start_date": None,
                "departure_time": ts(2026, 12, 7, 15),
            },
        ]
        lf = deduplicate_trip_updates(trip_updates_frame(rows))
        default = lf.collect()
        streamed = lf.collect(engine="streaming")
        assert default.height == streamed.height
        assert row_keys(default) == row_keys(streamed)


# ------------------------------------------------------------------- enrich


def static_trips_frame() -> pl.LazyFrame:
    return (
        pl.DataFrame(
            {
                "trip_id": ["t1", "t2", "t3"],
                "route_id": ["007", "007", "713"],
                "direction_id": [0, 1, 0],
                "trip_headsign": ["Downtown", "West", "North"],
            }
        )
        .with_columns(pl.col("direction_id").cast(pl.Int8))
        .lazy()
    )


def static_routes_frame() -> pl.LazyFrame:
    return pl.DataFrame(
        {
            "route_id": ["007", "713"],
            "agency_id": ["ETS", "ETS"],
            "route_type": [3, 3],
            "route_short_name": ["7", "713"],
            "route_long_name": ["Seven", "Seven Thirteen"],
        }
    ).lazy()


class TestEnrich:
    def test_enriches_and_preserves_rt_only(self) -> None:
        rt = pl.DataFrame(
            {
                "trip_id": ["t1", "t2", "rt566", "rtA15", "rtA16"],
                "route_id": [None, "007", "566", "A15", "A16"],
                "direction_id": pl.Series([8, 1, 0, 0, 0], dtype=pl.Int32),
                "stop_sequence": pl.Series([1, 2, 3, 4, 5], dtype=pl.Int32),
            }
        ).lazy()
        out = enrich(rt, static_trips_frame(), static_routes_frame()).collect()

        assert out.height == 5
        assert out.schema["direction_id"] == pl.Int8

        rows = {r["trip_id"]: r for r in out.to_dicts()}

        recovered = rows["t1"]
        assert recovered["route_id"] == "007"
        assert recovered["direction_id"] == 0
        assert recovered["trip_headsign"] == "Downtown"
        assert recovered["agency_id"] == "ETS"
        assert recovered["route_type"] == 3
        assert recovered["route_short_name"] == "7"
        assert recovered["route_long_name"] == "Seven"

        overwritten = rows["t2"]
        assert overwritten["direction_id"] == 1
        assert overwritten["route_id"] == "007"
        assert overwritten["trip_headsign"] == "West"

        for trip_id, route_id in [
            ("rt566", "566"),
            ("rtA15", "A15"),
            ("rtA16", "A16"),
        ]:
            row = rows[trip_id]
            assert row["route_id"] == route_id
            assert row["direction_id"] is None
            assert row["trip_headsign"] is None
            assert row["agency_id"] is None
            assert row["route_type"] is None
            assert row["route_short_name"] is None
            assert row["route_long_name"] is None


# ------------------------------------------------------------- filter_routes


def routes_frame() -> pl.LazyFrame:
    return pl.DataFrame(
        {
            "route_id": ["007", "713", "500X", None],
            "marker": [1, 2, 3, 4],
        }
    ).lazy()


class TestFilterRoutes:
    def test_single_str(self) -> None:
        out = filter_routes(routes_frame(), "007").collect()
        assert out["route_id"].to_list() == ["007"]

    def test_sequence(self) -> None:
        out = filter_routes(routes_frame(), ["007", "713"]).collect()
        assert set(out["route_id"].to_list()) == {"007", "713"}

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError):
            filter_routes(routes_frame(), [])

    def test_bytes_raises(self) -> None:
        with pytest.raises(TypeError):
            filter_routes(routes_frame(), b"007")


# -------------------------------------------------------- alerts: unpack/filter


def alerts_frame() -> pl.LazyFrame:
    return pl.DataFrame(
        {
            "url": [None, None, None, None],
            "active_periods_json": [
                '[{"start":"1795950000","end":"32503701600"}]',
                '[{"start":"1795950000","end":"32503701600"}]',
                '[{"start":"1795950000","end":"32503701600"}]',
                "[]",
            ],
            "informed_entities_json": [
                '[{"route_id":"007"},{"route_id":"713","stop_id":"4132"}]',
                '[{"stop_id":"4132","trip":{"trip_id":"t1","start_time":"07:00:00","start_date":"20261207","schedule_relationship":"CANCELED"}}]',
                '[{"route_id":"500X"}]',
                "[]",
            ],
        }
    ).lazy()


class TestUnpackAlerts:
    def test_columns_and_dtypes(self) -> None:
        out = unpack_alerts(alerts_frame()).collect()
        assert set(out.columns) == {"active_periods", "informed_entities"}
        assert out.schema["active_periods"] == pl.List(
            pl.Struct(
                {
                    "start": pl.Datetime("us", "UTC"),
                    "end": pl.Datetime("us", "UTC"),
                }
            )
        )
        assert out.schema["informed_entities"] == INFORMED_ENTITIES_DTYPE

    def test_sentinel_decodes_without_overflow(self) -> None:
        out = unpack_alerts(alerts_frame()).collect()
        period = out["active_periods"][0][0]
        assert period["start"] == ts(2026, 11, 29, 11)
        assert period["end"] == ts(3000, 1, 1, 6)

    def test_entity_shapes(self) -> None:
        raw = pl.DataFrame(
            {
                "url": [None],
                "active_periods_json": ['[{"start":"1795950000","end":"32503701600"}]'],
                "informed_entities_json": [
                    '[{"route_id":"007"},'
                    '{"route_id":"713","stop_id":"4132"},'
                    '{"agency_id":"ETS","route_id":"007"},'
                    '{"route_id":"34225409","trip":{"trip_id":"34225409","start_time":"07:58:00","start_date":"20261204","schedule_relationship":"CANCELED"}}]'
                ],
            }
        ).lazy()
        entities = unpack_alerts(raw).collect()["informed_entities"][0]

        assert entities[0]["route_id"] == "007"
        assert entities[0]["stop_id"] is None

        assert entities[1]["route_id"] == "713"
        assert entities[1]["stop_id"] == "4132"

        assert entities[2]["agency_id"] == "ETS"
        assert entities[2]["route_id"] == "007"

        assert entities[3]["trip"] == {
            "trip_id": "34225409",
            "start_time": "07:58:00",
            "start_date": "20261204",
            "schedule_relationship": "CANCELED",
        }

    def test_empty_lists(self) -> None:
        out = unpack_alerts(alerts_frame()).collect()
        assert out["active_periods"].to_list()[3] == []
        assert out["informed_entities"].to_list()[3] == []

    def test_streaming_matches_default(self) -> None:
        default = unpack_alerts(alerts_frame()).collect()
        streamed = unpack_alerts(alerts_frame()).collect(engine="streaming")
        assert default.to_dicts() == streamed.to_dicts()

    def test_raw_dtypes_are_the_documented_ones(self) -> None:
        assert ACTIVE_PERIODS_RAW_DTYPE == pl.List(
            pl.Struct({"start": pl.String, "end": pl.String})
        )


class TestFilterAlertRoutes:
    def test_matches_multi_entity_alert(self) -> None:
        unpacked = unpack_alerts(alerts_frame())
        out = filter_alert_routes(unpacked, "713").collect()
        assert out.height == 1
        assert out["informed_entities"][0][1]["route_id"] == "713"

    def test_entity_without_route_id_does_not_match(self) -> None:
        unpacked = unpack_alerts(alerts_frame())
        out = filter_alert_routes(unpacked, ["t1"]).collect()
        assert out.height == 0

    def test_sequence(self) -> None:
        unpacked = unpack_alerts(alerts_frame())
        out = filter_alert_routes(unpacked, ["500X", "007"]).collect()
        assert out.height == 2

    def test_empty_raises(self) -> None:
        unpacked = unpack_alerts(alerts_frame())
        with pytest.raises(ValueError):
            filter_alert_routes(unpacked, [])

    def test_bytes_raises(self) -> None:
        unpacked = unpack_alerts(alerts_frame())
        with pytest.raises(TypeError):
            filter_alert_routes(unpacked, b"713")
