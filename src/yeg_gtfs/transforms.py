"""Pure Polars transforms for the realtime GTFS-Realtime tables.

Every public function takes and returns a ``pl.LazyFrame``. There is no network
or file I/O here: callers hand in already-scanned frames and collect the result.
The service-day clock is fixed UTC-6 (America/Regina), matching the archive.
"""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

from yeg_gtfs.time import DateLike, TimeLike, window_bounds

ACTIVE_PERIODS_RAW_DTYPE = pl.List(pl.Struct({"start": pl.String, "end": pl.String}))

INFORMED_ENTITIES_DTYPE = pl.List(
    pl.Struct(
        {
            "route_id": pl.String,
            "stop_id": pl.String,
            "agency_id": pl.String,
            "trip": pl.Struct(
                {
                    "trip_id": pl.String,
                    "start_time": pl.String,
                    "start_date": pl.String,
                    "schedule_relationship": pl.String,
                }
            ),
        }
    )
)

TRIPS_ENRICH_COLS = ("trip_id", "route_id", "direction_id", "trip_headsign")
ROUTES_ENRICH_COLS = (
    "route_id",
    "agency_id",
    "route_type",
    "route_short_name",
    "route_long_name",
)

_US_PER_S = 1_000_000


def _run_date_expr() -> pl.Expr:
    """Return the nullable ``YYYYMMDD`` run-date string for trip_updates rows.

    Uses ``start_date`` when present, otherwise derives the date from
    ``departure_time`` shifted by 10 hours. The shift is UTC minus 6 hours
    (fixed UTC-6, America/Regina) minus the 4-hour service-day start, so it is
    pure arithmetic with no tzdata dependency. It never splits evening trips at
    18:00 local (00:00 UTC) or owl trips at 00:00 local. When both
    ``start_date`` and ``departure_time`` are null the result stays a genuine
    null, never the literal string ``"null"``.
    """
    return pl.coalesce(
        pl.col("start_date"),
        (pl.col("departure_time") - pl.duration(hours=10))
        .dt.date()
        .dt.strftime("%Y%m%d"),
    )


def _utc_literal(value) -> pl.Expr:
    """Cast an aware datetime literal to ``Datetime("us", "UTC")``."""
    return pl.lit(value).cast(pl.Datetime("us", "UTC"))


def filter_time_window(
    lf: pl.LazyFrame,
    dates: Sequence[DateLike],
    window: tuple[TimeLike, TimeLike],
) -> pl.LazyFrame:
    """Keep rows whose ``fetched_at_utc`` falls in any day's local window.

    For each service day the local ``window`` is converted to aware UTC bounds
    with :func:`yeg_gtfs.time.window_bounds`, then combined with OR as
    half-open ``[start_utc, end_utc)`` intervals. Literals are cast to
    ``Datetime("us", "UTC")`` so the predicates push down to Parquet row-group
    statistics.
    """
    if isinstance(dates, (str, bytes)):
        raise TypeError(
            f"dates must be a sequence of dates, got {type(dates).__name__}"
        )
    if not isinstance(dates, Sequence):
        raise TypeError(f"dates must be a sequence, got {type(dates).__name__}")
    if len(dates) == 0:
        raise ValueError("dates cannot be empty")

    predicates = []
    for day in dates:
        start_utc, end_utc = window_bounds(day, window)
        predicates.append(
            (pl.col("fetched_at_utc") >= _utc_literal(start_utc))
            & (pl.col("fetched_at_utc") < _utc_literal(end_utc))
        )

    combined = predicates[0]
    for pred in predicates[1:]:
        combined = combined | pred
    return lf.filter(combined)


def exclude_preload(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Drop D+1 pre-loaded trips while keeping owl service and null-time rows.

    A trip belongs to the file's service day when its run date is at most the
    file's ``service_date``. Pre-loaded trips that run on D+1 are dropped. Rows
    with no run date (SKIPPED/CANCELED with no times) are always kept.
    """
    run_date = _run_date_expr()
    service_date_compact = pl.col("service_date").str.replace_all("-", "")
    return lf.filter(run_date.is_null() | (run_date <= service_date_compact))


def deduplicate_trip_updates(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Collapse repeated trip_update snapshots to one row per stop visit.

    Rows without a ``trip_id`` (the duplicated feed artifact) are dropped.
    Surviving rows are ranked by fetch time, then by how populated they are
    (departure delay, route id, vehicle id), and the first row per
    ``(run_date, trip_id, stop_sequence)`` is kept. ``run_date`` is retained in
    the output as a nullable ``YYYYMMDD`` string.
    """
    return (
        lf.filter(pl.col("trip_id").is_not_null())
        .with_columns(run_date=_run_date_expr())
        .sort(
            [
                pl.col("fetched_at_utc"),
                pl.col("departure_delay").is_not_null(),
                pl.col("route_id").is_not_null(),
                pl.col("vehicle_id").is_not_null(),
            ],
            descending=True,
        )
        .unique(
            subset=["run_date", "trip_id", "stop_sequence"],
            keep="first",
            maintain_order=True,
        )
    )


def enrich(
    lf: pl.LazyFrame,
    trips: pl.LazyFrame,
    routes: pl.LazyFrame,
) -> pl.LazyFrame:
    """Attach static trip and route attributes to realtime rows.

    Works for both ``trip_updates`` and ``vehicle_positions``. A null realtime
    ``route_id`` is recovered from the static trip, and the realtime
    ``direction_id`` is replaced by the static value. Static route attributes
    are joined on the coalesced route id. Unmatched RT-only trips keep their
    realtime route id and get null static columns.
    """
    trip_cols = trips.select(*TRIPS_ENRICH_COLS).rename(
        {
            "route_id": "_static_route_id",
            "direction_id": "_static_direction_id",
        }
    )
    route_cols = routes.select(*ROUTES_ENRICH_COLS)
    return (
        lf.join(trip_cols, on="trip_id", how="left")
        .with_columns(
            route_id=pl.coalesce(pl.col("_static_route_id"), pl.col("route_id")),
            direction_id=pl.col("_static_direction_id"),
        )
        .drop("_static_route_id", "_static_direction_id")
        .join(route_cols, on="route_id", how="left")
    )


def _normalize_routes(routes: str | Sequence[str]) -> list[str]:
    """Normalize a route selector to a non-empty list of route ids."""
    if isinstance(routes, bytes):
        raise TypeError("routes must be str or a sequence of str, not bytes")
    if isinstance(routes, str):
        return [routes]
    if not isinstance(routes, Sequence):
        raise TypeError(
            f"routes must be str or a sequence of str, got {type(routes).__name__}"
        )
    route_list = list(routes)
    if not route_list:
        raise ValueError("routes cannot be empty")
    return route_list


def filter_routes(
    lf: pl.LazyFrame,
    routes: str | Sequence[str],
) -> pl.LazyFrame:
    """Keep rows whose ``route_id`` is one of ``routes``."""
    route_list = _normalize_routes(routes)
    return lf.filter(pl.col("route_id").is_in(route_list))


def unpack_alerts(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Decode the JSON alert columns into typed list-of-struct columns.

    ``active_periods_json`` becomes ``active_periods`` with ``start`` and
    ``end`` converted from epoch-second strings to ``Datetime("us", "UTC")``.
    Microseconds are used deliberately: the year-3000 sentinel
    ``32503701600`` overflows a nanosecond datetime. ``informed_entities_json``
    becomes ``informed_entities``. The raw JSON columns and the all-null
    ``url`` column are dropped.
    """
    active_periods = (
        pl.col("active_periods_json")
        .str.json_decode(ACTIVE_PERIODS_RAW_DTYPE)
        .list.eval(
            pl.struct(
                start=(pl.element().struct.field("start").cast(pl.Int64) * _US_PER_S)
                .cast(pl.Datetime("us", "UTC")),
                end=(pl.element().struct.field("end").cast(pl.Int64) * _US_PER_S)
                .cast(pl.Datetime("us", "UTC")),
            )
        )
        .alias("active_periods")
    )
    informed_entities = (
        pl.col("informed_entities_json")
        .str.json_decode(INFORMED_ENTITIES_DTYPE)
        .alias("informed_entities")
    )
    return lf.with_columns(active_periods, informed_entities).drop(
        "url",
        "active_periods_json",
        "informed_entities_json",
    )


def filter_alert_routes(
    lf: pl.LazyFrame,
    routes: str | Sequence[str],
) -> pl.LazyFrame:
    """Keep alerts that mention at least one of ``routes``.

    Expects the output of :func:`unpack_alerts`, so it filters on the decoded
    ``informed_entities`` list. An alert matches when any entity's ``route_id``
    is in ``routes``. Entities without a ``route_id`` never match.
    """
    route_list = _normalize_routes(routes)
    return lf.filter(
        pl.col("informed_entities")
        .list.eval(pl.element().struct.field("route_id").is_in(route_list))
        .list.any()
        .fill_null(False)
    )
