"""High-level lazy access to the Edmonton GTFS-Realtime archive.

The :class:`Archive` facade wires the catalog, clock math, and transforms
together. Every realtime query returns a ``pl.LazyFrame``. Validation and
argument checks run before any Hub access so bad calls fail fast without
network traffic.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import polars as pl

from yeg_gtfs.catalog import DEFAULT_REPO_ID, Catalog, Snapshot
from yeg_gtfs.time import DateInput, DateLike, TimeLike, resolve_dates
from yeg_gtfs.transforms import (
    deduplicate_trip_updates,
    exclude_preload as _exclude_preload,
    enrich as _enrich,
    filter_alert_routes,
    filter_routes,
    filter_time_window,
    unpack_alerts,
)

LRT_ROUTES: frozenset[str] = frozenset({"021R", "022R", "023R"})
LARGE_DOWNLOAD_BYTES: int = 1_000_000_000


def _normalize_route_arg(routes: str | Sequence[str]) -> list[str]:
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


def _validate_columns(columns: Sequence[str] | None) -> list[str] | None:
    """Validate a column projection and return it as a list, or ``None``."""
    if columns is None:
        return None
    if isinstance(columns, (str, bytes)):
        raise TypeError(
            "columns must be a sequence of column names, not a single string"
        )
    if not isinstance(columns, Sequence):
        raise TypeError(
            f"columns must be a sequence of column names, got "
            f"{type(columns).__name__}"
        )
    column_list = list(columns)
    if not column_list:
        raise ValueError("columns cannot be empty")
    return column_list


def _warn_lrt(routes: list[str], table: str) -> None:
    """Warn when LRT route ids are requested from the bus-only RT feed."""
    hits = sorted(set(routes) & LRT_ROUTES)
    if not hits:
        return
    warnings.warn(
        f"Requested LRT route(s) {', '.join(hits)} for {table!r}, but "
        "Edmonton's GTFS-Realtime feed is bus-only and does not include LRT "
        "service. Use archive.static(...) for LRT routes and schedules.",
        UserWarning,
        stacklevel=3,
    )


def _scan_paths(paths: list[str]) -> pl.LazyFrame:
    """Scan one Parquet path or a list of paths lazily."""
    if len(paths) == 1:
        return pl.scan_parquet(paths[0])
    return pl.scan_parquet(paths)


class Archive:
    """Lazy client for realtime tables and static snapshots in the archive."""

    def __init__(
        self,
        repo_id: str = DEFAULT_REPO_ID,
        *,
        cache: bool = False,
        cache_dir: str | Path | None = None,
        hf_token: str | None = None,
        warn_health: bool = True,
    ) -> None:
        self.warn_health = warn_health
        self._catalog = Catalog(
            repo_id,
            cache=cache,
            cache_dir=cache_dir,
            hf_token=hf_token,
        )
        self._health: dict[date, dict[str, int] | None] = {}

    def _warn_large_download(self, table: str, days: list[date]) -> None:
        """Warn before a cached download exceeds the large-download threshold."""
        if not self._catalog.cache:
            return
        total = self._catalog.total_bytes(table, days)
        if total > LARGE_DOWNLOAD_BYTES:
            size_gb = total / 1_000_000_000
            size_mb = total / 1_000_000
            warnings.warn(
                f"Caching {table!r} for {len(days)} day(s) will download "
                f"{size_gb:.2f} GB ({size_mb:,.0f} MB).",
                UserWarning,
                stacklevel=3,
            )

    def _check_health(
        self,
        table: str,
        days: list[date],
        warn_health: bool | None,
    ) -> None:
        """Read poll_health eagerly and warn about feed poll errors or gaps."""
        enabled = self.warn_health if warn_health is None else warn_health
        if not enabled or table == "poll_health":
            return

        for day in days:
            if day in self._health:
                continue
            try:
                path = self._catalog.rt_path("poll_health", day)
                frame = (
                    pl.scan_parquet(path)
                    .select("feed", "error_polls")
                    .collect()
                )
            except FileNotFoundError:
                self._health[day] = None
                continue
            self._health[day] = {
                row["feed"]: int(row["error_polls"] or 0)
                for row in frame.to_dicts()
            }

        bad: list[str] = []
        missing: list[str] = []
        for day in days:
            health = self._health[day]
            if health is None:
                missing.append(day.isoformat())
                continue
            errors = health.get(table, 0)
            if errors > 0:
                bad.append(f"{day.isoformat()} ({errors})")

        if not bad and not missing:
            return
        parts: list[str] = []
        if bad:
            parts.append(f"{table} had poll errors on: {', '.join(bad)}")
        if missing:
            parts.append(
                "poll_health was missing for: " + ", ".join(missing)
            )
        warnings.warn(
            f"Realtime health warning: {'; '.join(parts)}.",
            UserWarning,
            stacklevel=3,
        )

    def _group_by_snapshot(
        self, days: list[date]
    ) -> list[tuple[Snapshot, list[date]]]:
        """Group service dates by snapshot sha, preserving first-seen order."""
        groups: dict[str, tuple[Snapshot, list[date]]] = {}
        for day in days:
            snapshot = self._catalog.snapshot_for(day)
            if snapshot.sha12 not in groups:
                groups[snapshot.sha12] = (snapshot, [])
            groups[snapshot.sha12][1].append(day)
        return list(groups.values())

    def refresh(self) -> None:
        """Clear cached catalog metadata and poll_health checks."""
        self._catalog.refresh()
        self._health.clear()

    def dates(self, table: str = "trip_updates") -> list[date]:
        """Return the available service dates for a realtime table."""
        return self._catalog.list_dates(table)

    def manifest(self) -> list[Snapshot]:
        """Return all static snapshots, sorted by observed date and sha."""
        return self._catalog.manifest()

    def latest_snapshot(self) -> Snapshot:
        """Return the newest static snapshot."""
        return self._catalog.latest_snapshot()

    def poll_health(self, dates: DateInput) -> pl.LazyFrame:
        """Return the poll_health table for the requested dates."""
        days = resolve_dates(dates)
        paths = self._catalog.rt_paths("poll_health", days)
        return _scan_paths(paths)

    def static(
        self,
        table: str,
        *,
        service_date: DateLike | None = None,
        sha12: str | None = None,
    ) -> pl.LazyFrame:
        """Return a lazy scan of one static table for a snapshot.

        Exactly one of ``service_date`` or ``sha12`` must be provided.
        """
        if (service_date is None) == (sha12 is None):
            raise ValueError("Provide exactly one of service_date or sha12")
        if service_date is not None:
            snapshot = self._catalog.snapshot_for(service_date)
        else:
            assert sha12 is not None
            snapshot = self._catalog.snapshot_by_sha(sha12)
        return pl.scan_parquet(self._catalog.static_path(table, snapshot))

    def vehicle_positions(
        self,
        dates: DateInput,
        *,
        time_window: tuple[TimeLike, TimeLike] | None = None,
        routes: str | Sequence[str] | None = None,
        columns: Sequence[str] | None = None,
        enrich: bool = True,
        warn_health: bool | None = None,
    ) -> pl.LazyFrame:
        """Return a lazy vehicle_positions query.

        Validation runs before any Hub access. When ``warn_health`` resolves to
        true, poll_health is read eagerly at call time before the returned
        LazyFrame is collected.
        """
        column_list = _validate_columns(columns)
        route_list: list[str] | None = None
        if routes is not None:
            route_list = _normalize_route_arg(routes)
            _warn_lrt(route_list, "vehicle_positions")

        days = resolve_dates(dates)
        self._warn_large_download("vehicle_positions", days)

        if enrich:
            frames: list[pl.LazyFrame] = []
            for snapshot, group_days in self._group_by_snapshot(days):
                lf = _scan_paths(
                    self._catalog.rt_paths("vehicle_positions", group_days)
                )
                if time_window is not None:
                    lf = filter_time_window(lf, group_days, time_window)
                trips = pl.scan_parquet(
                    self._catalog.static_path("trips", snapshot)
                )
                static_routes = pl.scan_parquet(
                    self._catalog.static_path("routes", snapshot)
                )
                frames.append(_enrich(lf, trips, static_routes))
            lf = frames[0] if len(frames) == 1 else pl.concat(frames)
        else:
            lf = _scan_paths(
                self._catalog.rt_paths("vehicle_positions", days)
            )
            if time_window is not None:
                lf = filter_time_window(lf, days, time_window)

        if route_list is not None:
            lf = filter_routes(lf, route_list)

        self._check_health("vehicle_positions", days, warn_health)

        if column_list is not None:
            lf = lf.select(column_list)
        return lf

    def trip_updates(
        self,
        dates: DateInput,
        *,
        time_window: tuple[TimeLike, TimeLike] | None = None,
        routes: str | Sequence[str] | None = None,
        columns: Sequence[str] | None = None,
        enrich: bool = True,
        deduplicate: bool = False,
        exclude_preload: bool = False,
        warn_health: bool | None = None,
    ) -> pl.LazyFrame:
        """Return a lazy trip_updates query.

        Validation runs before any Hub access. ``routes`` requires
        ``enrich=True`` because raw trip_updates omits route_id on a large
        share of rows. When ``warn_health`` resolves to true, poll_health is
        read eagerly at call time before the returned LazyFrame is collected.
        """
        if routes is not None and not enrich:
            raise ValueError(
                "routes requires enrich=True because raw trip_updates omits "
                "route_id on roughly 23-43% of rows"
            )
        column_list = _validate_columns(columns)
        route_list: list[str] | None = None
        if routes is not None:
            route_list = _normalize_route_arg(routes)
            _warn_lrt(route_list, "trip_updates")

        days = resolve_dates(dates)
        self._warn_large_download("trip_updates", days)

        if enrich:
            groups = self._group_by_snapshot(days)
        else:
            groups = [(None, days)]

        frames: list[pl.LazyFrame] = []
        for snapshot, group_days in groups:
            lf = _scan_paths(
                self._catalog.rt_paths("trip_updates", group_days)
            )
            if time_window is not None:
                lf = filter_time_window(lf, group_days, time_window)
            if exclude_preload:
                lf = _exclude_preload(lf)
            if deduplicate:
                lf = deduplicate_trip_updates(lf)
            if snapshot is not None:
                trips = pl.scan_parquet(
                    self._catalog.static_path("trips", snapshot)
                )
                static_routes = pl.scan_parquet(
                    self._catalog.static_path("routes", snapshot)
                )
                lf = _enrich(lf, trips, static_routes)
            frames.append(lf)
        lf = frames[0] if len(frames) == 1 else pl.concat(frames)

        if route_list is not None:
            lf = filter_routes(lf, route_list)

        self._check_health("trip_updates", days, warn_health)

        if column_list is not None:
            lf = lf.select(column_list)
        return lf

    def alerts(
        self,
        dates: DateInput,
        *,
        time_window: tuple[TimeLike, TimeLike] | None = None,
        routes: str | Sequence[str] | None = None,
        columns: Sequence[str] | None = None,
        unpack: bool = True,
        warn_health: bool | None = None,
    ) -> pl.LazyFrame:
        """Return a lazy alerts query.

        Validation runs before any Hub access. ``routes`` requires
        ``unpack=True`` because route filtering needs decoded
        informed_entities. When ``warn_health`` resolves to true, poll_health
        is read eagerly at call time before the returned LazyFrame is
        collected.
        """
        if routes is not None and not unpack:
            raise ValueError(
                "routes requires unpack=True because raw alerts must be "
                "decoded into informed_entities before route filtering"
            )
        column_list = _validate_columns(columns)
        route_list: list[str] | None = None
        if routes is not None:
            route_list = _normalize_route_arg(routes)
            _warn_lrt(route_list, "alerts")

        days = resolve_dates(dates)
        self._warn_large_download("alerts", days)

        lf = _scan_paths(self._catalog.rt_paths("alerts", days))
        if time_window is not None:
            lf = filter_time_window(lf, days, time_window)
        if unpack:
            lf = unpack_alerts(lf)
        if route_list is not None:
            lf = filter_alert_routes(lf, route_list)

        self._check_health("alerts", days, warn_health)

        if column_list is not None:
            lf = lf.select(column_list)
        return lf
