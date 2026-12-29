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
    """Lazy client for Edmonton-region GTFS-Realtime and static GTFS tables.

    Realtime and static query methods return a ``polars.LazyFrame``.
    Validation and argument checks run before any Hugging Face Hub access, so
    invalid calls fail fast without network traffic.

    Parameters
    ----------
    repo_id:
        Hugging Face dataset repository id.
    cache:
        If ``False`` (default), scan Parquet files over HTTP range requests
        from ``hf://datasets/...`` URLs. If ``True``, download files via
        ``huggingface_hub`` and scan local paths; multi-day cached requests
        above 1 GB emit a warning.
    cache_dir:
        Optional Hugging Face cache directory.
    hf_token:
        Optional Hugging Face token for rate limits or private access.
    warn_health:
        If ``True`` (default), read ``poll_health`` eagerly at query call time
        and warn when the requested days have poll errors
        (``error_polls > 0``) or missing ``poll_health`` files. Override per
        query with ``warn_health=True/False``.

    Notes
    -----
    * Dates are service dates (``YYYY-MM-DD``). The archive uses a fixed
      UTC-6 (America/Regina) service-day clock running 04:00 to 04:00.
      ``time_window`` uses that local clock; windows may cross midnight, such
      as ``("23:30", "01:30")``, and GTFS extended hours up to ``28:00`` are
      accepted.
    * ``trip_updates`` and ``vehicle_positions`` are repeated poll snapshots,
      not one row per trip or vehicle.
    * Realtime ``trip_updates`` ``arrival_time``/``departure_time`` are
      timezone-aware UTC datetimes, while static ``stop_times`` stores
      ``arrival_time``/``departure_time`` as Int32 seconds since midnight
      (up to ``28:00:00`` = ``100800``). Joining them directly collides on
      those column names; pass ``suffix="_sched"`` (or rename first) so static
      columns become ``arrival_time_sched`` and ``departure_time_sched``.
    * Static snapshots cover Edmonton-region agencies (ETS, St. Albert,
      Strathcona, Spruce Grove, Fort Saskatchewan, Beaumont, Leduc). There is
      no ``calendar`` table, only ``calendar_dates``. Untyped tables keep all
      columns as strings.
    * The realtime feed is bus-only and omits LRT routes (``021R``,
      ``022R``, ``023R``); query those with :meth:`static`.

    Examples
    --------
    >>> archive = Archive()
    >>> lf = archive.trip_updates(
    ...     "2026-12-07",
    ...     time_window=("07:00", "07:15"),
    ...     routes="004",
    ...     deduplicate=True,
    ...     exclude_preload=True,
    ... )
    >>> df = lf.collect(engine="streaming")
    """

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

        uncached = [day for day in days if day not in self._health]
        paths: list[tuple[date, str]] = []
        for day in uncached:
            try:
                paths.append((day, self._catalog.rt_path("poll_health", day)))
            except FileNotFoundError:
                self._health[day] = None

        if paths:
            try:
                frame = (
                    pl.scan_parquet([path for _, path in paths])
                    .select("service_date", "feed", "error_polls")
                    .collect()
                )
            except FileNotFoundError:
                # A listed file vanished before the batch scan: fall back to
                # per-day reads so missing days are still recorded as None.
                for day, path in paths:
                    try:
                        day_frame = (
                            pl.scan_parquet(path)
                            .select("feed", "error_polls")
                            .collect()
                        )
                    except FileNotFoundError:
                        self._health[day] = None
                        continue
                    self._health[day] = {
                        row["feed"]: int(row["error_polls"] or 0)
                        for row in day_frame.iter_rows(named=True)
                    }
            else:
                batch_days = {day for day, _ in paths}
                for day in batch_days:
                    self._health[day] = {}
                for row in frame.iter_rows(named=True):
                    day = date.fromisoformat(row["service_date"])
                    if day in batch_days:
                        self._health[day][row["feed"]] = int(
                            row["error_polls"] or 0
                        )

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
        """Clear cached manifest, directory listings, and poll_health checks.

        The next query re-lists the Hub and re-reads metadata and health data.
        """
        self._catalog.refresh()
        self._health.clear()

    def dates(self, table: str = "trip_updates") -> list[date]:
        """Return available realtime service dates for ``table``, sorted.

        Parameters
        ----------
        table:
            One of ``"trip_updates"``, ``"vehicle_positions"``, ``"alerts"``,
            or ``"poll_health"``. Other names raise ``ValueError``.

        Returns
        -------
        list[date]
            Service dates present in the archive for that table.
        """
        return self._catalog.list_dates(table)

    def manifest(self) -> list[Snapshot]:
        """Return all static snapshots sorted by observed date and sha.

        Each :class:`Snapshot` lists available tables, feed metadata, untyped
        all-string tables, and skipped tables with reasons.
        """
        return self._catalog.manifest()

    def latest_snapshot(self) -> Snapshot:
        """Return the newest static snapshot by observed date."""
        return self._catalog.latest_snapshot()

    def poll_health(self, dates: DateInput) -> pl.LazyFrame:
        """Return the ``poll_health`` table for the requested service dates.

        Parameters
        ----------
        dates:
            Single ``date`` or ``"YYYY-MM-DD"`` string, inclusive
            ``(start, end)`` 2-tuple, or sequence of dates. ``datetime`` is
            rejected.

        Returns
        -------
        pl.LazyFrame
            One row per service date and feed (``trip_updates``,
            ``vehicle_positions``, ``alerts``), with columns including
            ``service_date``, ``feed``, ``total_polls``, ``ok_polls``,
            ``error_polls``, and lag/latency metrics. ``error_polls > 0``
            marks poll failures.

        Notes
        -----
        This method itself does not emit health warnings; query methods read
        the same files eagerly when ``warn_health`` is enabled.
        """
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
        """Return a lazy scan of one static GTFS table from a snapshot.

        Parameters
        ----------
        table:
            Table name such as ``"stop_times"``, ``"trips"``, ``"routes"``,
            ``"stops"``, ``"calendar_dates"``, ``"agency"``,
            ``"fare_products"``, ``"shapes"``, or ``"pathways"``. Use
            :meth:`manifest` to discover the tables in each snapshot. There is
            no ``"calendar"`` table, only ``"calendar_dates"``. Skipped tables
            such as ``"trip_pattern"`` raise ``ValueError`` with the recorded
            reason.
        service_date:
            Pick the newest snapshot observed on or before this date. Dates
            before the earliest snapshot fall back to the earliest one.
            Mutually exclusive with ``sha12``.
        sha12:
            Exact snapshot id from :meth:`manifest`. Mutually exclusive with
            ``service_date``.

        Returns
        -------
        pl.LazyFrame

        Notes
        -----
        * Static schemas use GTFS-like Parquet types. In ``stop_times``,
          ``arrival_time`` and ``departure_time`` are Int32 seconds since
          midnight (up to ``28:00:00`` = ``100800``), not strings or
          datetimes; ``timepoint`` is Int8 (0/1).
        * Joining realtime rows to ``stop_times`` collides on
          ``arrival_time``/``departure_time`` because realtime values are UTC
          datetimes. Pass ``suffix="_sched"`` on the static side so those
          columns become ``arrival_time_sched`` and ``departure_time_sched``.
        * Untyped tables (for example ``pathways``) have all-string columns,
          and some curated fields such as ``fare_products.amount`` are also
          strings; cast them as needed.

        Examples
        --------
        >>> schedule = archive.static("stop_times", service_date="2026-12-07")
        >>> joined = rt.join(
        ...     schedule,
        ...     on=["trip_id", "stop_sequence"],
        ...     how="left",
        ...     suffix="_sched",
        ... )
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
        """Return a lazy ``vehicle_positions`` query.

        Parameters
        ----------
        dates:
            Single service date, inclusive ``(start, end)`` tuple, or sequence
            of dates (see :class:`Archive`).
        time_window:
            Optional local service-day ``(start, end)`` window such as
            ``("08:00", "08:05")`` or ``("23:30", "01:30")``. Uses the fixed
            UTC-6 service-day clock and supports hours up to ``28:00``.
        routes:
            Optional route id or sequence of route ids. Filtering uses
            ``route_id``, so it works with ``enrich=False`` as well; empty
            selectors raise ``ValueError``. LRT route ids warn because the
            realtime feed is bus-only (and return zero rows).
        columns:
            Optional sequence of column names to project (a bare string is
            rejected). Unknown names fail when the query is resolved.
        enrich:
            If ``True`` (default), left-join each day to its matching static
            ``trips`` and ``routes`` snapshots. Enrichment replaces raw
            ``direction_id`` (Int32, often null) with static Int8 0/1 and adds
            ``trip_headsign``, ``agency_id``, ``route_type``,
            ``route_short_name``, and ``route_long_name``. Realtime-only
            routes keep their realtime ``route_id`` and get null static
            columns.
        warn_health:
            Override the client ``warn_health`` default for this call.

        Returns
        -------
        pl.LazyFrame

        Notes
        -----
        * The table is repeated poll snapshots: one row per active vehicle per
          ~30 s poll, not one row per vehicle. A 5-minute slice contains about
          10 polls per vehicle; filter on ``fetched_at_utc`` or aggregate if
          you need one row per vehicle. There is no built-in deduplication.
        * ``speed`` is Float32 in meters per second, ``bearing`` is Float32 in
          degrees, and ``occupancy_status`` is a GTFS enum string. Both
          ``speed`` and ``occupancy_status`` are sparse (often null).
        * ``stop_id`` can refer to an RT-only stop or route not present in the
          static snapshot; join to ``static("stops")`` with ``how="left"`` and
          expect possible nulls.
        * Validation and argument checks run before any Hub access. When
          ``warn_health`` resolves to true, ``poll_health`` is read eagerly at
          call time; the health read is cached per date until
          :meth:`refresh`.

        Examples
        --------
        >>> df = archive.vehicle_positions(
        ...     "2026-12-07",
        ...     time_window=("08:00", "08:05"),
        ...     routes=["004"],
        ... ).collect(engine="streaming")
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
        """Return a lazy ``trip_updates`` query.

        Parameters
        ----------
        dates:
            Single service date, inclusive ``(start, end)`` tuple, or sequence
            of dates (see :class:`Archive`).
        time_window:
            Optional local service-day ``(start, end)`` window such as
            ``("07:00", "07:15")``. Uses the fixed UTC-6 service-day clock;
            windows may cross midnight and accept GTFS extended hours up to
            ``28:00``.
        routes:
            Optional route id or sequence of route ids. Requires
            ``enrich=True`` because raw ``trip_updates`` omits ``route_id`` on
            a large share of rows. LRT route ids warn because the realtime
            feed is bus-only (and return zero rows).
        columns:
            Optional sequence of column names to project (a bare string is
            rejected). Column names refer to the final schema, so
            ``"trip_headsign"`` requires ``enrich=True`` and ``"run_date"``
            requires ``deduplicate=True``.
        enrich:
            If ``True`` (default), left-join each day to its matching static
            ``trips`` and ``routes`` snapshots, recovering missing ``route_id``
            values, replacing raw ``direction_id`` (1..12) with static Int8
            0/1, and adding ``trip_headsign``, ``agency_id``, ``route_type``,
            ``route_short_name``, and ``route_long_name``. Realtime-only routes
            keep their realtime ``route_id``.
        deduplicate:
            If ``True``, drop null-``trip_id`` rows and keep the latest row per
            ``(run_date, trip_id, stop_sequence)``, preferring populated
            delay/route/vehicle values on ties. Adds a nullable ``run_date``
            column containing a ``YYYYMMDD`` string. When ``False`` (default),
            output has no ``run_date`` column. Deduplicated output is not
            sorted by ``stop_sequence``.
        exclude_preload:
            If ``True``, drop D+1 preloaded trips that appear in the
            ``02:00-04:00`` tail of each service-day file, based on
            ``run_date <= service_date``. Rows with null ``run_date`` (for
            example SKIPPED/CANCELED with no times) and owl trips are kept.
        warn_health:
            Override the client ``warn_health`` default for this call.

        Returns
        -------
        pl.LazyFrame

        Notes
        -----
        * The raw table is repeated poll snapshots. Deduplication changes row
          counts substantially and is usually needed for per-stop analysis.
        * Schema formats differ: ``service_date`` is ``"YYYY-MM-DD"``, while
          ``run_date`` and ``start_date`` are compact ``"YYYYMMDD"`` strings.
        * Realtime ``arrival_time``/``departure_time`` are timezone-aware UTC
          datetimes. Static ``stop_times`` uses the same two column names for
          Int32 seconds since midnight (up to ``28:00:00`` = ``100800``).
          Joining directly produces collisions such as
          ``arrival_time_right``; use ``suffix="_sched"`` on the static join
          side to get ``arrival_time_sched``/``departure_time_sched``.
        * ``arrival_delay`` and ``departure_delay`` are Int32 seconds and are
          sparse (often null); ``departure_time`` can also be null.
        * ``enrich=False`` returns raw columns only. ``routes`` requires
          ``enrich=True`` so route filtering can recover the omitted route id.
        * Validation and argument checks run before any Hub access. With
          ``warn_health`` enabled, ``poll_health`` is read eagerly at call
          time and cached per date until :meth:`refresh`.

        Examples
        --------
        >>> df = archive.trip_updates(
        ...     "2026-12-07",
        ...     time_window=("07:00", "07:15"),
        ...     routes="004",
        ...     deduplicate=True,
        ...     exclude_preload=True,
        ...     columns=["run_date", "trip_id", "departure_delay"],
        ... ).collect(engine="streaming")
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
        """Return a lazy ``alerts`` query.

        Parameters
        ----------
        dates:
            Single service date, inclusive ``(start, end)`` tuple, or sequence
            of dates (see :class:`Archive`).
        time_window:
            Optional local service-day ``(start, end)`` window such as
            ``("08:00", "08:05")``. Uses the fixed UTC-6 service-day clock and
            supports hours up to ``28:00``.
        routes:
            Optional route id or sequence of route ids. Requires
            ``unpack=True`` because route filtering inspects decoded
            ``informed_entities``. An alert matches when any entity has a
            matching ``route_id``. LRT route ids warn because the realtime feed
            is bus-only (and return zero rows).
        columns:
            Optional sequence of column names to project (a bare string is
            rejected). Unknown names fail when the query is resolved.
        unpack:
            If ``True`` (default), decode ``active_periods_json`` and
            ``informed_entities_json`` into list-of-struct columns named
            ``active_periods`` and ``informed_entities``, and drop the raw JSON
            columns plus the all-null ``url`` column. If ``False``, keep
            ``url`` and the raw ``*_json`` strings.
        warn_health:
            Override the client ``warn_health`` default for this call.

        Returns
        -------
        pl.LazyFrame

        Notes
        -----
        * Alerts are repeated poll snapshots: one row per active alert per
          ~120 s poll. Group by ``alert_id`` for distinct alerts and use
          ``fetched_at_utc`` for feed presence.
        * With ``unpack=True``, ``active_periods`` is
          ``List(Struct(start, end))`` with UTC datetimes and
          ``informed_entities`` is
          ``List(Struct(route_id, stop_id, agency_id, trip))``. The year-3000
          end sentinel is preserved.
        * ``url`` is dropped when ``unpack=True`` and is currently null in the
          archive; ``unpack=False`` includes it.
        * Entity filtering changes row counts: exploding/unnesting
          ``informed_entities`` yields entity rows, while
          ``list.eval(...).list.any()`` keeps alert-poll rows. Many route-level
          entities have null ``agency_id``.
        * Validation and argument checks run before any Hub access. When
          ``warn_health`` resolves to true, ``poll_health`` is read eagerly at
          call time and cached per date until :meth:`refresh`.

        Examples
        --------
        >>> df = archive.alerts(
        ...     "2026-12-18",
        ...     routes=["684"],
        ...     columns=["alert_id", "fetched_at_utc", "header_text"],
        ... ).collect(engine="streaming")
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
