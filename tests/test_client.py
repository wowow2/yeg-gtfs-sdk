"""Offline tests for :mod:`yeg_gtfs.client`.

All fixture files are tiny local Parquet files under ``tmp_path``. The catalog
module's ``HfApi`` and ``hf_hub_download`` are monkeypatched so no test touches
the network. ``Archive(cache=True, ...)`` makes scan paths resolve to those
local files instead of ``hf://`` URLs.
"""

from __future__ import annotations

import json
import warnings
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest
from huggingface_hub import RepoFile

from yeg_gtfs import Archive, Snapshot
from yeg_gtfs import catalog as catalog_module
from yeg_gtfs.client import (
    LARGE_DOWNLOAD_BYTES,
    LRT_ROUTES,
    _validate_columns,
)

UTC = timezone.utc
REPO_ID = "test/repo"
D4CA = "d4ca3796cb09"
SNAP7705 = "7705458bfcce"
FIXTURE_DATES = ["2026-12-02", "2026-12-03", "2026-12-04"]
MANIFEST_PATH = "static_parquet/manifest.jsonl"

TRIP_UPDATE_SCHEMA = {
    "service_date": pl.String,
    "fetched_at_utc": pl.Datetime("us", "UTC"),
    "feed_ts_utc": pl.Datetime("us", "UTC"),
    "trip_id": pl.String,
    "route_id": pl.String,
    "direction_id": pl.Int32,
    "start_date": pl.String,
    "vehicle_id": pl.String,
    "trip_schedule_relationship": pl.String,
    "stop_sequence": pl.Int32,
    "stop_id": pl.String,
    "arrival_time": pl.Datetime("us", "UTC"),
    "arrival_delay": pl.Int32,
    "departure_time": pl.Datetime("us", "UTC"),
    "departure_delay": pl.Int32,
    "stop_schedule_relationship": pl.String,
}

VEHICLE_SCHEMA = {
    "service_date": pl.String,
    "fetched_at_utc": pl.Datetime("us", "UTC"),
    "feed_ts_utc": pl.Datetime("us", "UTC"),
    "vehicle_id": pl.String,
    "vehicle_label": pl.String,
    "trip_id": pl.String,
    "route_id": pl.String,
    "direction_id": pl.Int32,
    "start_date": pl.String,
    "schedule_relationship": pl.String,
    "lat": pl.Float64,
    "lon": pl.Float64,
    "bearing": pl.Float32,
    "speed": pl.Float32,
    "current_stop_sequence": pl.Int32,
    "stop_id": pl.String,
    "current_status": pl.String,
    "occupancy_status": pl.String,
}

ALERTS_SCHEMA = {
    "service_date": pl.String,
    "fetched_at_utc": pl.Datetime("us", "UTC"),
    "feed_ts_utc": pl.Datetime("us", "UTC"),
    "active_periods_json": pl.String,
    "informed_entities_json": pl.String,
    "url": pl.String,
}

POLL_HEALTH_SCHEMA = {
    "service_date": pl.String,
    "feed": pl.String,
    "total_polls": pl.Int64,
    "ok_polls": pl.Int64,
    "error_polls": pl.Int64,
    "unchanged_polls": pl.Int64,
    "max_feed_lag_s": pl.Float64,
    "p95_feed_lag_s": pl.Float64,
    "avg_latency_ms": pl.Float64,
}

TRIPS_SCHEMA = {
    "trip_id": pl.String,
    "route_id": pl.String,
    "direction_id": pl.Int8,
    "trip_headsign": pl.String,
}

ROUTES_SCHEMA = {
    "route_id": pl.String,
    "agency_id": pl.String,
    "route_type": pl.Int16,
    "route_short_name": pl.String,
    "route_long_name": pl.String,
}


def dt(day: str, hour: int, minute: int = 0) -> datetime:
    year, month, dom = (int(part) for part in day.split("-"))
    return datetime(year, month, dom, hour, minute, tzinfo=UTC)


def trip_update_row(**overrides) -> dict:
    row = {
        "service_date": "2026-12-03",
        "fetched_at_utc": dt("2026-12-03", 15),
        "feed_ts_utc": dt("2026-12-03", 15),
        "trip_id": "T007",
        "route_id": None,
        "direction_id": 8,
        "start_date": "20261203",
        "vehicle_id": "V1",
        "trip_schedule_relationship": "SCHEDULED",
        "stop_sequence": 1,
        "stop_id": "S1",
        "arrival_time": None,
        "arrival_delay": 0,
        "departure_time": dt("2026-12-03", 15),
        "departure_delay": 60,
        "stop_schedule_relationship": "SCHEDULED",
    }
    row.update(overrides)
    return row


def vehicle_row(**overrides) -> dict:
    row = {
        "service_date": "2026-12-03",
        "fetched_at_utc": dt("2026-12-03", 15),
        "feed_ts_utc": dt("2026-12-03", 15),
        "vehicle_id": "V1",
        "vehicle_label": "V1",
        "trip_id": "T007",
        "route_id": "007",
        "direction_id": 0,
        "start_date": "20261203",
        "schedule_relationship": "SCHEDULED",
        "lat": 53.5,
        "lon": -113.5,
        "bearing": 90.0,
        "speed": 10.0,
        "current_stop_sequence": 1,
        "stop_id": "S1",
        "current_status": "IN_TRANSIT_TO",
        "occupancy_status": None,
    }
    row.update(overrides)
    return row


def alert_row(**overrides) -> dict:
    row = {
        "service_date": "2026-12-03",
        "fetched_at_utc": dt("2026-12-03", 15),
        "feed_ts_utc": dt("2026-12-03", 15),
        "active_periods_json": '[{"start":"1795950000","end":"32503701600"}]',
        "informed_entities_json": '[{"route_id":"007"}]',
        "url": None,
    }
    row.update(overrides)
    return row


def poll_row(day: str, feed: str, errors: int = 0) -> dict:
    return {
        "service_date": day,
        "feed": feed,
        "total_polls": 100,
        "ok_polls": 100 - errors,
        "error_polls": errors,
        "unchanged_polls": 0,
        "max_feed_lag_s": 1.0,
        "p95_feed_lag_s": 1.0,
        "avg_latency_ms": 100.0,
    }


def default_trips(sha: str) -> list[dict]:
    headsign = "d4ca head" if sha == D4CA else "7705 head"
    return [
        {"trip_id": "T007", "route_id": "007", "direction_id": 0, "trip_headsign": headsign},
        {"trip_id": "TOWL", "route_id": "007", "direction_id": 1, "trip_headsign": "Owl"},
        {"trip_id": "T713", "route_id": "713", "direction_id": 0, "trip_headsign": "Other"},
    ]


def default_routes() -> list[dict]:
    return [
        {
            "route_id": "007",
            "agency_id": "ETS",
            "route_type": 3,
            "route_short_name": "007",
            "route_long_name": "Seven",
        },
        {
            "route_id": "713",
            "agency_id": "ETS",
            "route_type": 3,
            "route_short_name": "713",
            "route_long_name": "Seven Thirteen",
        },
    ]


def write_parquet(path: Path, rows: list[dict], schema: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(schema)
    filled = [{key: row.get(key) for key in keys} for row in rows]
    pl.DataFrame(filled, schema=schema, strict=False).write_parquet(path)


def call_capturing_warnings(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn()
    msgs = [
        str(item.message)
        for item in caught
        if issubclass(item.category, UserWarning)
    ]
    return result, msgs


def health_warnings(msgs: list[str]) -> list[str]:
    return [msg for msg in msgs if "Realtime health warning" in msg]


def default_trip_updates(day: str) -> list[dict]:
    compact = day.replace("-", "")
    fetched = dt(day, 15)
    if day == "2026-12-03":
        return [
            trip_update_row(
                service_date=day,
                fetched_at_utc=dt(day, 14),
                feed_ts_utc=dt(day, 14),
                trip_id="T007",
                route_id=None,
                start_date=compact,
                departure_time=dt(day, 15),
                departure_delay=None,
                stop_sequence=1,
                stop_id="S1",
            ),
            trip_update_row(
                service_date=day,
                fetched_at_utc=fetched,
                feed_ts_utc=fetched,
                trip_id="T007",
                route_id=None,
                start_date=compact,
                departure_time=dt(day, 15),
                departure_delay=60,
                stop_sequence=1,
                stop_id="S1",
            ),
            trip_update_row(
                service_date=day,
                fetched_at_utc=dt("2026-12-04", 7),
                feed_ts_utc=dt("2026-12-04", 7),
                trip_id="TOWL",
                route_id=None,
                start_date=compact,
                departure_time=dt("2026-12-04", 7),
                departure_delay=120,
                vehicle_id="V2",
                stop_sequence=1,
                stop_id="S2",
            ),
            trip_update_row(
                service_date=day,
                fetched_at_utc=dt("2026-12-04", 8, 30),
                feed_ts_utc=dt("2026-12-04", 8, 30),
                trip_id="T007",
                route_id=None,
                start_date="20261204",
                departure_time=dt("2026-12-04", 8, 30),
                departure_delay=0,
                stop_sequence=2,
                stop_id="S2",
            ),
            trip_update_row(
                service_date=day,
                fetched_at_utc=fetched,
                feed_ts_utc=fetched,
                trip_id="T713",
                route_id=None,
                start_date=compact,
                departure_time=dt(day, 15),
                departure_delay=45,
                stop_sequence=1,
                stop_id="S713",
            ),
        ]
    return [
        trip_update_row(
            service_date=day,
            fetched_at_utc=fetched,
            feed_ts_utc=fetched,
            trip_id="T007",
            route_id=None,
            start_date=compact,
            departure_time=dt(day, 15),
            departure_delay=60,
            stop_sequence=1,
            stop_id="S1",
        ),
        trip_update_row(
            service_date=day,
            fetched_at_utc=fetched,
            feed_ts_utc=fetched,
            trip_id="T713",
            route_id=None,
            start_date=compact,
            departure_time=dt(day, 15),
            departure_delay=45,
            stop_sequence=1,
            stop_id="S713",
        ),
    ]


def default_vehicle(day: str) -> list[dict]:
    compact = day.replace("-", "")
    fetched = dt(day, 15)
    return [
        vehicle_row(
            service_date=day,
            fetched_at_utc=fetched,
            feed_ts_utc=fetched,
            vehicle_id="V1",
            trip_id="T007",
            route_id="007",
            start_date=compact,
        ),
        vehicle_row(
            service_date=day,
            fetched_at_utc=fetched,
            feed_ts_utc=fetched,
            vehicle_id="V2",
            trip_id="T713",
            route_id="713",
            start_date=compact,
        ),
    ]


def default_alerts(day: str) -> list[dict]:
    fetched = dt(day, 15)
    return [
        alert_row(
            service_date=day,
            fetched_at_utc=fetched,
            feed_ts_utc=fetched,
            informed_entities_json='[{"route_id":"007"}]',
        ),
        alert_row(
            service_date=day,
            fetched_at_utc=fetched,
            feed_ts_utc=fetched,
            informed_entities_json='[{"route_id":"713"}]',
        ),
    ]


def default_poll_health(day: str) -> list[dict]:
    return [
        poll_row(day, "vehicle_positions"),
        poll_row(day, "trip_updates"),
        poll_row(day, "alerts"),
    ]


def snapshot_record(sha12: str, observed: str, version: str) -> dict:
    return {
        "sha12": sha12,
        "observed_date_utc": observed,
        "tables": {
            "trips": {"bytes": 1, "rows": 3, "schema": "curated"},
            "routes": {"bytes": 1, "rows": 2, "schema": "curated"},
        },
        "feed_info": {"feed_version": version},
        "untyped_tables": [],
        "skipped_tables": {},
    }


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """Write local Parquet fixtures and patch catalog Hub access."""
    root = tmp_path / "hub"
    state = {
        "root": root,
        "api_instances": [],
        "download_calls": [],
        "tree_calls": [],
        "default_size": 1024,
        "sizes": {},
        "table_dates": {
            table: list(FIXTURE_DATES)
            for table in ("trip_updates", "vehicle_positions", "alerts", "poll_health")
        },
    }

    manifest_lines = [
        json.dumps(snapshot_record(D4CA, "2026-12-02", "261116_1306")),
        json.dumps(snapshot_record(SNAP7705, "2026-12-04", "261126_1307")),
    ]
    manifest_path = root / MANIFEST_PATH
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("\n".join(manifest_lines), encoding="utf-8")

    for sha in (D4CA, SNAP7705):
        write_parquet(
            root / "static_parquet" / "trips" / f"{sha}.parquet",
            default_trips(sha),
            TRIPS_SCHEMA,
        )
        write_parquet(
            root / "static_parquet" / "routes" / f"{sha}.parquet",
            default_routes(),
            ROUTES_SCHEMA,
        )

    for day in FIXTURE_DATES:
        write_parquet(
            root / "data" / "trip_updates" / f"{day}.parquet",
            default_trip_updates(day),
            TRIP_UPDATE_SCHEMA,
        )
        write_parquet(
            root / "data" / "vehicle_positions" / f"{day}.parquet",
            default_vehicle(day),
            VEHICLE_SCHEMA,
        )
        write_parquet(
            root / "data" / "alerts" / f"{day}.parquet",
            default_alerts(day),
            ALERTS_SCHEMA,
        )
        write_parquet(
            root / "data" / "poll_health" / f"{day}.parquet",
            default_poll_health(day),
            POLL_HEALTH_SCHEMA,
        )

    class FakeHfApi:
        def __init__(self, token=None):
            self.token = token
            self.tree_calls = []
            state["api_instances"].append(self)

        def list_repo_tree(self, repo_id, path_in_repo=None, repo_type=None):
            call = {
                "repo_id": repo_id,
                "path_in_repo": path_in_repo,
                "repo_type": repo_type,
            }
            self.tree_calls.append(call)
            state["tree_calls"].append(call)
            if not path_in_repo or not path_in_repo.startswith("data/"):
                return []
            table = path_in_repo.split("/", 1)[1]
            files = []
            for day in state["table_dates"].get(table, []):
                filename = f"data/{table}/{day}.parquet"
                files.append(
                    RepoFile(
                        path=filename,
                        size=state["sizes"].get(
                            filename, state["default_size"]
                        ),
                        oid="0" * 40,
                    )
                )
            return files

    def fake_download(
        repo_id,
        filename,
        repo_type=None,
        cache_dir=None,
        token=None,
    ):
        state["download_calls"].append(
            {
                "repo_id": repo_id,
                "filename": filename,
                "repo_type": repo_type,
                "cache_dir": cache_dir,
                "token": token,
            }
        )
        path = root / filename
        if not path.exists():
            raise FileNotFoundError(str(path))
        return str(path)

    monkeypatch.setattr(catalog_module, "HfApi", FakeHfApi)
    monkeypatch.setattr(catalog_module, "hf_hub_download", fake_download)
    return state


def make_archive(tmp_path: Path, **kwargs) -> Archive:
    kwargs.setdefault("cache", True)
    kwargs.setdefault("cache_dir", tmp_path)
    return Archive(**kwargs)


def set_health(hub, day: str, rows: list[dict]) -> None:
    write_parquet(
        hub["root"] / "data" / "poll_health" / f"{day}.parquet",
        rows,
        POLL_HEALTH_SCHEMA,
    )


def downloads_for(hub, prefix: str) -> list[dict]:
    return [
        call
        for call in hub["download_calls"]
        if call["filename"].startswith(prefix)
    ]


# ------------------------------------------------------------------ init


class TestImportsAndInit:
    def test_top_level_reexports(self) -> None:
        import yeg_gtfs
        from yeg_gtfs import Archive as ExportedArchive
        from yeg_gtfs import Snapshot as ExportedSnapshot

        assert ExportedArchive is Archive
        assert ExportedSnapshot is Snapshot
        assert yeg_gtfs.__version__ == "0.1.1"
        assert yeg_gtfs.__all__ == ["Archive", "Snapshot", "__version__"]
        assert (Path(yeg_gtfs.__file__).parent / "py.typed").is_file()

    def test_archive_init_makes_zero_network_calls(self, hub, tmp_path) -> None:
        archive = Archive(cache=False, cache_dir=tmp_path / "cache")
        assert hub["api_instances"] == []
        assert hub["download_calls"] == []
        assert hub["tree_calls"] == []
        assert archive.warn_health is True
        assert archive._health == {}

    def test_archive_stores_configuration(self, hub, tmp_path) -> None:
        archive = Archive(
            "custom/repo",
            cache=True,
            cache_dir=tmp_path / "cache",
            hf_token="hf_tok",
            warn_health=False,
        )
        assert archive.warn_health is False
        assert archive._catalog.repo_id == "custom/repo"
        assert archive._catalog.cache is True
        assert archive._catalog.cache_dir == tmp_path / "cache"
        assert archive._catalog.hf_token == "hf_tok"
        assert hub["api_instances"] == []
        assert hub["download_calls"] == []


# ------------------------------------------------------------- fast fail


class TestFastFail:
    @pytest.mark.parametrize(
        "method",
        ["trip_updates", "vehicle_positions", "alerts"],
    )
    @pytest.mark.parametrize(
        ("columns", "error"),
        [
            ("trip_id", TypeError),
            (b"trip_id", TypeError),
            ({"trip_id"}, TypeError),
            ([], ValueError),
        ],
    )
    def test_invalid_columns_fail_before_network(
        self, hub, tmp_path, method, columns, error
    ) -> None:
        archive = make_archive(tmp_path)
        with pytest.raises(error):
            getattr(archive, method)("2026-12-03", columns=columns)
        assert hub["api_instances"] == []
        assert hub["download_calls"] == []
        assert hub["tree_calls"] == []

    def test_validate_columns_accepts_none_and_sequence(self) -> None:
        assert _validate_columns(None) is None
        assert _validate_columns(("trip_id",)) == ["trip_id"]

    def test_empty_routes_fail_before_network(self, hub, tmp_path) -> None:
        archive = make_archive(tmp_path)
        with pytest.raises(ValueError):
            archive.trip_updates("2026-12-03", routes=[])
        assert hub["api_instances"] == []
        assert hub["download_calls"] == []

    def test_trip_updates_routes_require_enrich_before_network(
        self, hub, tmp_path
    ) -> None:
        archive = make_archive(tmp_path)
        with pytest.raises(ValueError, match="enrich"):
            archive.trip_updates("2026-12-03", routes="007", enrich=False)
        assert hub["api_instances"] == []
        assert hub["download_calls"] == []
        assert hub["tree_calls"] == []

    def test_alerts_routes_require_unpack_before_network(
        self, hub, tmp_path
    ) -> None:
        archive = make_archive(tmp_path)
        with pytest.raises(ValueError, match="unpack"):
            archive.alerts("2026-12-03", routes=["007"], unpack=False)
        assert hub["api_instances"] == []
        assert hub["download_calls"] == []
        assert hub["tree_calls"] == []

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"service_date": "2026-12-03", "sha12": D4CA},
        ],
    )
    def test_static_requires_exactly_one_selector_before_network(
        self, hub, tmp_path, kwargs
    ) -> None:
        archive = make_archive(tmp_path)
        with pytest.raises(ValueError, match="exactly one"):
            archive.static("trips", **kwargs)
        assert hub["api_instances"] == []
        assert hub["download_calls"] == []
        assert hub["tree_calls"] == []


# ------------------------------------------------------------------ queries


class TestQueries:
    def test_static_works_with_service_date_and_sha12(self, hub, tmp_path) -> None:
        archive = make_archive(tmp_path)
        by_date = archive.static("trips", service_date="2026-12-03").collect()
        by_sha = archive.static("trips", sha12=D4CA).collect()
        by_later = archive.static("trips", service_date="2026-12-04").collect()

        assert by_date.sort("trip_id").equals(by_sha.sort("trip_id"))
        headsigns_date = dict(
            by_date.filter(pl.col("trip_id") == "T007")
            .select(["trip_id", "trip_headsign"])
            .iter_rows()
        )
        headsigns_later = dict(
            by_later.filter(pl.col("trip_id") == "T007")
            .select(["trip_id", "trip_headsign"])
            .iter_rows()
        )
        assert headsigns_date["T007"] == "d4ca head"
        assert headsigns_later["T007"] == "7705 head"

    def test_multi_day_enrich_uses_each_service_days_snapshot(
        self, hub, tmp_path
    ) -> None:
        archive = make_archive(tmp_path)
        out = archive.trip_updates(
            ["2026-12-03", "2026-12-04"],
            routes=["007"],
            columns=["service_date", "trip_id", "trip_headsign"],
            warn_health=False,
        ).collect()
        t007 = out.filter(pl.col("trip_id") == "T007")
        headsigns: dict[str, set[str]] = {}
        for row in t007.to_dicts():
            headsigns.setdefault(row["service_date"], set()).add(
                row["trip_headsign"]
            )
        assert headsigns["2026-12-03"] == {"d4ca head"}
        assert headsigns["2026-12-04"] == {"7705 head"}

    def test_trip_updates_full_pipeline_and_projection(
        self, hub, tmp_path
    ) -> None:
        archive = make_archive(tmp_path)
        columns = [
            "trip_id",
            "stop_sequence",
            "trip_headsign",
            "departure_delay",
        ]
        out = archive.trip_updates(
            "2026-12-03",
            routes=["007"],
            columns=columns,
            enrich=True,
            deduplicate=True,
            exclude_preload=True,
            warn_health=False,
        ).collect()

        assert out.columns == columns
        rows = {
            (row["trip_id"], row["stop_sequence"]): row
            for row in out.to_dicts()
        }
        assert set(rows) == {("T007", 1), ("TOWL", 1)}
        assert rows[("T007", 1)]["trip_headsign"] == "d4ca head"
        assert rows[("T007", 1)]["departure_delay"] == 60
        assert rows[("TOWL", 1)]["trip_headsign"] == "Owl"
        assert rows[("TOWL", 1)]["departure_delay"] == 120

    def test_vehicle_positions_raw_routes_filter(self, hub, tmp_path) -> None:
        archive = make_archive(tmp_path)
        out = archive.vehicle_positions(
            "2026-12-03",
            routes=["007"],
            enrich=False,
            warn_health=False,
        ).collect()
        assert out.height == 1
        assert out["route_id"].to_list() == ["007"]
        assert out["trip_id"].to_list() == ["T007"]

    def test_alerts_unpack_and_route_filter(self, hub, tmp_path) -> None:
        archive = make_archive(tmp_path)
        out = archive.alerts(
            "2026-12-03",
            routes=["007"],
            unpack=True,
            warn_health=False,
        ).collect()
        assert out.height == 1
        assert out.columns == [
            "service_date",
            "fetched_at_utc",
            "feed_ts_utc",
            "active_periods",
            "informed_entities",
        ]
        entities = out["informed_entities"].to_list()[0]
        assert [entity["route_id"] for entity in entities] == ["007"]
        periods = out["active_periods"].to_list()[0]
        assert periods[0]["end"].year == 3000

    def test_dates_manifest_latest_and_poll_health(self, hub, tmp_path) -> None:
        archive = make_archive(tmp_path)
        assert archive.dates() == [
            date(2026, 12, 2),
            date(2026, 12, 3),
            date(2026, 12, 4),
        ]
        assert archive.dates("alerts") == [
            date(2026, 12, 2),
            date(2026, 12, 3),
            date(2026, 12, 4),
        ]
        assert [snap.sha12 for snap in archive.manifest()] == [D4CA, SNAP7705]
        assert archive.latest_snapshot().sha12 == SNAP7705
        health = archive.poll_health(["2026-12-02", "2026-12-03"]).collect()
        assert health.height == 6
        assert set(health["feed"].to_list()) == {
            "vehicle_positions",
            "trip_updates",
            "alerts",
        }


# --------------------------------------------------------- health warnings


class TestHealthWarnings:
    def test_one_combined_warning_lists_bad_dates_and_counts(
        self, hub, tmp_path
    ) -> None:
        set_health(
            hub,
            "2026-12-03",
            [
                poll_row("2026-12-03", "vehicle_positions", 0),
                poll_row("2026-12-03", "trip_updates", 5),
                poll_row("2026-12-03", "alerts", 0),
            ],
        )
        set_health(
            hub,
            "2026-12-04",
            [
                poll_row("2026-12-04", "vehicle_positions", 0),
                poll_row("2026-12-04", "trip_updates", 12),
                poll_row("2026-12-04", "alerts", 0),
            ],
        )
        archive = make_archive(tmp_path)
        _, msgs = call_capturing_warnings(
            lambda: archive.trip_updates(
                ["2026-12-03", "2026-12-04"], enrich=False
            )
        )
        health = health_warnings(msgs)
        assert len(health) == 1
        assert "trip_updates" in health[0]
        assert "2026-12-03 (5)" in health[0]
        assert "2026-12-04 (12)" in health[0]

    def test_silent_when_error_polls_zero(self, hub, tmp_path) -> None:
        archive = make_archive(tmp_path)
        _, msgs = call_capturing_warnings(
            lambda: archive.trip_updates("2026-12-03", enrich=False)
        )
        assert health_warnings(msgs) == []

    def test_client_default_warn_health_false_mutes_and_skips_reads(
        self, hub, tmp_path
    ) -> None:
        set_health(
            hub,
            "2026-12-03",
            [poll_row("2026-12-03", "trip_updates", 5)],
        )
        archive = make_archive(tmp_path, warn_health=False)
        _, msgs = call_capturing_warnings(
            lambda: archive.trip_updates("2026-12-03", enrich=False)
        )
        assert health_warnings(msgs) == []
        assert downloads_for(hub, "data/poll_health/") == []
        assert all(
            call["path_in_repo"] != "data/poll_health"
            for call in hub["tree_calls"]
        )

    def test_per_call_warn_health_false_mutes_and_skips_reads(
        self, hub, tmp_path
    ) -> None:
        set_health(
            hub,
            "2026-12-03",
            [poll_row("2026-12-03", "trip_updates", 5)],
        )
        archive = make_archive(tmp_path)
        _, msgs = call_capturing_warnings(
            lambda: archive.trip_updates(
                "2026-12-03", enrich=False, warn_health=False
            )
        )
        assert health_warnings(msgs) == []
        assert downloads_for(hub, "data/poll_health/") == []

    def test_per_call_warn_health_true_overrides_client_false(
        self, hub, tmp_path
    ) -> None:
        set_health(
            hub,
            "2026-12-03",
            [poll_row("2026-12-03", "alerts", 4)],
        )
        archive = make_archive(tmp_path, warn_health=False)
        _, msgs = call_capturing_warnings(
            lambda: archive.alerts(
                "2026-12-03", unpack=False, warn_health=True
            )
        )
        health = health_warnings(msgs)
        assert len(health) == 1
        assert "alerts" in health[0]
        assert "2026-12-03 (4)" in health[0]

    def test_missing_poll_health_file_reported_in_combined_warning(
        self, hub, tmp_path
    ) -> None:
        set_health(
            hub,
            "2026-12-03",
            [poll_row("2026-12-03", "trip_updates", 5)],
        )
        hub["table_dates"]["poll_health"].remove("2026-12-04")
        archive = make_archive(tmp_path)
        _, msgs = call_capturing_warnings(
            lambda: archive.trip_updates(
                ["2026-12-03", "2026-12-04"], enrich=False
            )
        )
        health = health_warnings(msgs)
        assert len(health) == 1
        assert "2026-12-03 (5)" in health[0]
        assert "2026-12-04" in health[0]
        assert "missing" in health[0]

    def test_missing_feed_key_treated_as_zero(self, hub, tmp_path) -> None:
        set_health(
            hub,
            "2026-12-03",
            [poll_row("2026-12-03", "alerts", 5)],
        )
        archive = make_archive(tmp_path)
        _, msgs = call_capturing_warnings(
            lambda: archive.trip_updates("2026-12-03", enrich=False)
        )
        assert health_warnings(msgs) == []

    def test_repeat_call_rewarns_with_zero_extra_poll_health_reads(
        self, hub, tmp_path
    ) -> None:
        set_health(
            hub,
            "2026-12-03",
            [poll_row("2026-12-03", "trip_updates", 5)],
        )
        archive = make_archive(tmp_path)
        _, first = call_capturing_warnings(
            lambda: archive.trip_updates("2026-12-03", enrich=False)
        )
        assert len(health_warnings(first)) == 1
        first_reads = len(downloads_for(hub, "data/poll_health/"))
        assert first_reads == 1

        _, second = call_capturing_warnings(
            lambda: archive.trip_updates("2026-12-03", enrich=False)
        )
        assert len(health_warnings(second)) == 1
        assert len(downloads_for(hub, "data/poll_health/")) == first_reads

    def test_cross_table_call_uses_cached_health_and_warns_for_own_table(
        self, hub, tmp_path
    ) -> None:
        set_health(
            hub,
            "2026-12-03",
            [
                poll_row("2026-12-03", "vehicle_positions", 0),
                poll_row("2026-12-03", "trip_updates", 5),
                poll_row("2026-12-03", "alerts", 7),
            ],
        )
        archive = make_archive(tmp_path)
        _, first = call_capturing_warnings(
            lambda: archive.trip_updates("2026-12-03", enrich=False)
        )
        assert any("2026-12-03 (5)" in msg for msg in health_warnings(first))
        reads = len(downloads_for(hub, "data/poll_health/"))

        _, second = call_capturing_warnings(
            lambda: archive.alerts("2026-12-03", unpack=False)
        )
        health = health_warnings(second)
        assert len(health) == 1
        assert "alerts" in health[0]
        assert "2026-12-03 (7)" in health[0]
        assert len(downloads_for(hub, "data/poll_health/")) == reads

    def test_refresh_clears_health_cache_and_triggers_reread(
        self, hub, tmp_path
    ) -> None:
        set_health(
            hub,
            "2026-12-03",
            [poll_row("2026-12-03", "trip_updates", 5)],
        )
        archive = make_archive(tmp_path)
        call_capturing_warnings(
            lambda: archive.trip_updates("2026-12-03", enrich=False)
        )
        assert len(downloads_for(hub, "data/poll_health/")) == 1

        archive.refresh()
        assert archive._health == {}
        _, msgs = call_capturing_warnings(
            lambda: archive.trip_updates("2026-12-03", enrich=False)
        )
        assert len(health_warnings(msgs)) == 1
        assert len(downloads_for(hub, "data/poll_health/")) == 2


# ------------------------------------------------------------ LRT warnings


class TestLrtWarnings:
    def test_lrt_routes_constant(self) -> None:
        assert LRT_ROUTES == frozenset({"021R", "022R", "023R"})

    @pytest.mark.parametrize(
        "method",
        ["trip_updates", "vehicle_positions", "alerts"],
    )
    @pytest.mark.parametrize("route", sorted(LRT_ROUTES))
    def test_lrt_route_warns_per_table(
        self, hub, tmp_path, method, route
    ) -> None:
        archive = make_archive(tmp_path)
        _, msgs = call_capturing_warnings(
            lambda: getattr(archive, method)(
                "2026-12-03",
                routes=[route],
                warn_health=False,
            )
        )
        lrt = [msg for msg in msgs if "bus-only" in msg]
        assert len(lrt) == 1
        assert route in lrt[0]
        assert "archive.static" in lrt[0]


# ------------------------------------------------------- large downloads


class TestLargeDownloadWarning:
    def test_warns_when_cached_total_exceeds_threshold(
        self, hub, tmp_path
    ) -> None:
        hub["sizes"]["data/trip_updates/2026-12-03.parquet"] = (
            LARGE_DOWNLOAD_BYTES + 1
        )
        archive = make_archive(tmp_path)
        _, msgs = call_capturing_warnings(
            lambda: archive.trip_updates(
                "2026-12-03", enrich=False, warn_health=False
            )
        )
        large = [msg for msg in msgs if "will download" in msg]
        assert len(large) == 1
        assert "trip_updates" in large[0]
        assert "1 day" in large[0]
        assert "1.00 GB" in large[0]

    @pytest.mark.parametrize(
        "size", [LARGE_DOWNLOAD_BYTES - 1, LARGE_DOWNLOAD_BYTES]
    )
    def test_silent_at_or_below_threshold(self, hub, tmp_path, size) -> None:
        hub["sizes"]["data/trip_updates/2026-12-03.parquet"] = size
        archive = make_archive(tmp_path)
        _, msgs = call_capturing_warnings(
            lambda: archive.trip_updates(
                "2026-12-03", enrich=False, warn_health=False
            )
        )
        assert msgs == []

    def test_cache_false_does_not_call_list_repo_tree_for_size(
        self, hub, tmp_path
    ) -> None:
        hub["sizes"]["data/trip_updates/2026-12-03.parquet"] = (
            LARGE_DOWNLOAD_BYTES * 2
        )
        archive = make_archive(tmp_path, cache=False)
        _, msgs = call_capturing_warnings(
            lambda: archive._warn_large_download(
                "trip_updates", [date(2026, 12, 3)]
            )
        )
        assert msgs == []
        assert hub["api_instances"] == []
        assert hub["tree_calls"] == []

    def test_cache_false_full_query_is_silent_about_large_download(
        self, hub, tmp_path
    ) -> None:
        hub["sizes"]["data/trip_updates/2026-12-03.parquet"] = (
            LARGE_DOWNLOAD_BYTES * 2
        )
        archive = make_archive(tmp_path, cache=False)
        _, msgs = call_capturing_warnings(
            lambda: archive.vehicle_positions(
                "2026-12-03", enrich=False, warn_health=False
            )
        )
        assert [msg for msg in msgs if "will download" in msg] == []


