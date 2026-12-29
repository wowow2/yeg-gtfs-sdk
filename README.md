# yeg-gtfs

Python SDK for the [Edmonton-region GTFS-Realtime Archive](https://huggingface.co/datasets/wowow2005/yeg-gtfs-archive). It streams Parquet over HTTP range requests by default (`cache=False`) and returns composable `pl.LazyFrame` objects.

## Install

```bash
pip install yeg-gtfs
# optional pandas / pyarrow export support
pip install "yeg-gtfs[pandas]"
```

From source: `pip install "git+https://github.com/wowow2/yeg-gtfs-sdk.git"`.

Requires Python 3.11+ and `polars>=2.2`.

## Quickstart

```python
from yeg_gtfs import Archive

archive = Archive()
lf = archive.trip_updates(
    "2026-12-07",
    time_window=("07:00", "07:15"),
    routes="004",
    deduplicate=True,
    exclude_preload=True,
    columns=[
        "run_date",
        "trip_id",
        "stop_sequence",
        "trip_headsign",
        "departure_delay",
    ],
)
df = lf.collect(engine="streaming")
```

## API

Realtime methods and `poll_health` accept a single `date` or `"YYYY-MM-DD"`, an inclusive `(start, end)` 2-tuple, or a list of dates. `datetime` is rejected. `static()` takes exactly one of `service_date` or `sha12`.

```python
Archive(repo_id="wowow2005/yeg-gtfs-archive", *, cache=False, cache_dir=None, hf_token=None, warn_health=True)
archive.dates(table="trip_updates") -> list[date]
archive.trip_updates(dates, *, time_window=None, routes=None, columns=None, enrich=True, deduplicate=False, exclude_preload=False, warn_health=None) -> pl.LazyFrame
archive.vehicle_positions(dates, *, time_window=None, routes=None, columns=None, enrich=True, warn_health=None) -> pl.LazyFrame
archive.alerts(dates, *, time_window=None, routes=None, columns=None, unpack=True, warn_health=None) -> pl.LazyFrame
archive.poll_health(dates) -> pl.LazyFrame
archive.static(table, *, service_date=None, sha12=None) -> pl.LazyFrame
archive.manifest() -> list[Snapshot]; archive.latest_snapshot() -> Snapshot; archive.refresh() -> None
```

`Snapshot` fields: `sha12`, `observed_date_utc`, `tables`, `feed_info`, `untyped_tables`, `skipped_tables`.

## Good to know

- Service-day clock: days run 04:00 to 04:00 fixed UTC-6 (America/Regina); `time_window` uses local
  service-day time (`("23:30", "01:30")` crosses midnight), while returned timestamps stay UTC.
- `trip_updates` size and pushdown: full days are ~175-320 MB (up to ~97M rows). Pass `time_window`
  and `columns`, and use `.collect(engine="streaming")`.
- Enrichment and route filtering: `enrich=True` left-joins each day to its matching static snapshot
  (`trips` + `routes`), recovering missing `route_id` values, replacing RT `direction_id` (1..12) with
  static 0/1, and preserving RT-only routes (566, A15, A16). `routes=` requires `enrich=True` on
  `trip_updates` and `unpack=True` on `alerts`.
- Static snapshots and joins: scan a static table with
  `archive.static("stop_times", service_date="2026-12-07")` (discover tables with `archive.manifest()`;
  there is no `calendar` table, only `calendar_dates`). Static and realtime tables cover Edmonton-region
  agencies (ETS, St. Albert, Strathcona, Spruce Grove, Fort Saskatchewan, Beaumont, Leduc), and untyped
  tables keep all-string columns. Realtime `arrival_time`/`departure_time` are UTC datetimes while static
  `stop_times` stores Int32 seconds since midnight (up to `28:00`), so join with `suffix="_sched"`:

  ```python
  rt.join(archive.static("stop_times", service_date="2026-12-07"), on=["trip_id", "stop_sequence"], how="left", suffix="_sched")
  ```

- Deduplication and pre-load: `deduplicate=True` drops null-`trip_id` rows and keeps the latest row per
  `(run_date, trip_id, stop_sequence)`, preferring populated delay/route/vehicle on ties; it also adds a
  nullable `run_date` (`YYYYMMDD` string), which is absent when `deduplicate=False`. Every day's
  `02:00-04:00` tail contains D+1 pre-loads, so pass `exclude_preload=True` for service-day-D analysis;
  owl buses and null-`run_date` rows are preserved.
- Alerts: unpacked by default (`unpack=True`), one row per alert per 120 s poll; group by `alert_id`
  for distinct alerts and use `fetched_at_utc` for feed presence.
- Bus-only RT and health warnings: RT omits LRT (`021R`, `022R`, `023R`; use `archive.static(...)`).
  With `warn_health` enabled, `poll_health` is read eagerly at call time (cached per date until
  `refresh()`) and warns on `error_polls > 0` or missing `poll_health` days; pass `warn_health=False`
  to disable.
- Caching and fast-fail: `cache=True` caches files via `huggingface_hub` (warns above 1 GB; date
  listing still queries the Hub API). Invalid arguments fail before network access; missing dates
  raise `FileNotFoundError` with the available range.
