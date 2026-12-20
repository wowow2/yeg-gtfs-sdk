"""Offline tests for :mod:`yeg_gtfs.catalog`.

All Hugging Face access is replaced by monkeypatching the names imported into
``yeg_gtfs.catalog`` (not the ``huggingface_hub`` module).
"""

from __future__ import annotations

import json
from datetime import date

import pytest
from huggingface_hub import RepoFile, RepoFolder

from yeg_gtfs import catalog
from yeg_gtfs.catalog import (
    DEFAULT_REPO_ID,
    MANIFEST_PATH,
    RT_TABLES,
    Catalog,
    Snapshot,
)

CURATED_TABLES = [
    "agency",
    "calendar_dates",
    "feed_info",
    "routes",
    "shapes",
    "stop_times",
    "stops",
    "transfers",
    "trips",
]
ALL_STRING_TABLES = [
    "areas",
    "attributions",
    "fare_leg_rules",
    "fare_media",
    "fare_products",
    "fare_transfer_rules",
    "levels",
    "pathways",
    "stop_areas",
]
ALL_TABLES = sorted(CURATED_TABLES + ALL_STRING_TABLES)
SKIP_REASON = "no single-line CSV header: ['PAT', '', '1', '']"


def make_record(sha12: str, observed: str, feed_version: str) -> dict:
    return {
        "sha12": sha12,
        "observed_date_utc": observed,
        "converted_at_utc": "2026-12-09T04:49:01+00:00",
        "converter": 1,
        "checks": {"trips_unknown_route": 0},
        "tables": {
            t: {
                "bytes": 1,
                "rows": 1,
                "schema": "curated" if t in CURATED_TABLES else "all_string",
            }
            for t in ALL_TABLES
        },
        "feed_info": {
            "feed_start_date": "20261116",
            "feed_end_date": "20270206",
            "feed_version": feed_version,
        },
        "untyped_tables": list(ALL_STRING_TABLES),
        "skipped_tables": {"trip_pattern": SKIP_REASON},
        "zip": {"filename": f"gtfs_{observed}_{sha12}.zip"},
    }


SNAP_D4CA = make_record("d4ca3796cb09", "2026-12-02", "261116_1306")
SNAP_7705 = make_record("7705458bfcce", "2026-12-04", "261126_1307")


def repo_file(path: str, size: int | None) -> RepoFile:
    return RepoFile(path=path, size=size, oid="0" * 40)


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """Patch yeg_gtfs.catalog.HfApi and .hf_hub_download; return fake state."""
    state = {
        "api_instances": [],
        "download_calls": [],
        "tree_calls": [],
        "trees": {},
        "manifest_lines": [json.dumps(SNAP_D4CA), json.dumps(SNAP_7705)],
        "tmp_path": tmp_path,
    }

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
            return list(state["trees"].get(path_in_repo, []))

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
        if filename == MANIFEST_PATH:
            path = tmp_path / "manifest.jsonl"
            path.write_text("\n".join(state["manifest_lines"]), encoding="utf-8")
            return str(path)
        return str(tmp_path / "fake_cache" / filename)

    monkeypatch.setattr(catalog, "HfApi", FakeHfApi)
    monkeypatch.setattr(catalog, "hf_hub_download", fake_download)
    return state


# ------------------------------------------------------------------ init


class TestInit:
    def test_zero_network_calls_on_init(self, hub) -> None:
        cat = Catalog()
        assert hub["api_instances"] == []
        assert hub["download_calls"] == []
        assert hub["tree_calls"] == []
        assert cat._api is None
        assert cat._manifest is None
        assert cat._files == {}

    def test_defaults(self, hub) -> None:
        cat = Catalog()
        assert cat.repo_id == DEFAULT_REPO_ID
        assert cat.cache is False
        assert cat.cache_dir is None
        assert cat.hf_token is None

    def test_stores_configuration(self, hub) -> None:
        cat = Catalog(
            "custom/repo",
            cache=True,
            cache_dir="/custom/cache",
            hf_token="hf_secret",
        )
        assert cat.repo_id == "custom/repo"
        assert cat.cache is True
        assert cat.cache_dir == "/custom/cache"
        assert cat.hf_token == "hf_secret"
        assert hub["api_instances"] == []
        assert hub["download_calls"] == []


# ------------------------------------------------------------------ manifest


class TestManifest:
    def test_sorts_unsorted_lines(self, hub) -> None:
        # Deliberately reversed: 7705 (12-04) before d4ca (12-02).
        hub["manifest_lines"] = [json.dumps(SNAP_7705), json.dumps(SNAP_D4CA)]
        snaps = Catalog().manifest()
        assert [s.sha12 for s in snaps] == ["d4ca3796cb09", "7705458bfcce"]
        assert [s.observed_date_utc for s in snaps] == [
            date(2026, 12, 2),
            date(2026, 12, 4),
        ]
        assert all(isinstance(s, Snapshot) for s in snaps)

    def test_parses_fields(self, hub) -> None:
        snap = Catalog().manifest()[0]
        assert snap.sha12 == "d4ca3796cb09"
        assert snap.observed_date_utc == date(2026, 12, 2)
        assert snap.tables == frozenset(ALL_TABLES)
        assert len(snap.tables) == 18
        assert "trip_pattern" not in snap.tables
        assert snap.feed_info == {
            "feed_start_date": "20261116",
            "feed_end_date": "20270206",
            "feed_version": "261116_1306",
        }
        assert snap.untyped_tables == frozenset(ALL_STRING_TABLES)
        assert snap.skipped_tables == {"trip_pattern": SKIP_REASON}

    def test_missing_optional_fields_default(self, hub) -> None:
        minimal = {"sha12": "abc123def456", "observed_date_utc": "2026-12-01"}
        hub["manifest_lines"] = [json.dumps(minimal)]
        snap = Catalog().manifest()[0]
        assert snap.tables == frozenset()
        assert snap.feed_info == {}
        assert snap.untyped_tables == frozenset()
        assert snap.skipped_tables == {}

    def test_ignores_blank_lines(self, hub) -> None:
        hub["manifest_lines"] = [
            json.dumps(SNAP_D4CA),
            "",
            "   ",
            json.dumps(SNAP_7705),
        ]
        assert len(Catalog().manifest()) == 2

    @pytest.mark.parametrize("lines", [[], ["", "   "]])
    def test_empty_manifest_raises(self, hub, lines) -> None:
        hub["manifest_lines"] = lines
        with pytest.raises(ValueError, match="empty"):
            Catalog().manifest()

    def test_memoized_and_returns_copy(self, hub) -> None:
        cat = Catalog()
        first = cat.manifest()
        assert len(hub["download_calls"]) == 1
        first.clear()
        second = cat.manifest()
        assert len(second) == 2
        assert len(hub["download_calls"]) == 1
        assert second is not first

    def test_forwards_repo_type_cache_dir_and_token(self, hub) -> None:
        cat = Catalog(cache_dir="/my/cache", hf_token="hf_tok")
        cat.manifest()
        assert hub["download_calls"] == [
            {
                "repo_id": DEFAULT_REPO_ID,
                "filename": MANIFEST_PATH,
                "repo_type": "dataset",
                "cache_dir": "/my/cache",
                "token": "hf_tok",
            }
        ]

    def test_latest_snapshot(self, hub) -> None:
        assert Catalog().latest_snapshot().sha12 == "7705458bfcce"

    @pytest.mark.parametrize(
        ("day", "expected"),
        [
            # Before the earliest observed date -> fall back to the earliest.
            ("2026-12-01", "d4ca3796cb09"),
            # Between the two observed dates -> the older one.
            ("2026-12-03", "d4ca3796cb09"),
            # Exactly on the newer observed date -> the newer one.
            ("2026-12-04", "7705458bfcce"),
            # After the latest observed date -> still the newest.
            ("2026-12-16", "7705458bfcce"),
        ],
    )
    def test_snapshot_for(self, hub, day, expected) -> None:
        assert Catalog().snapshot_for(day).sha12 == expected

    def test_snapshot_for_accepts_date_object(self, hub) -> None:
        assert Catalog().snapshot_for(date(2026, 12, 4)).sha12 == "7705458bfcce"

    def test_snapshot_by_sha_hit(self, hub) -> None:
        snap = Catalog().snapshot_by_sha("d4ca3796cb09")
        assert snap.sha12 == "d4ca3796cb09"
        assert snap.observed_date_utc == date(2026, 12, 2)

    def test_snapshot_by_sha_miss_lists_known(self, hub) -> None:
        with pytest.raises(ValueError) as excinfo:
            Catalog().snapshot_by_sha("deadbeef0000")
        msg = str(excinfo.value)
        assert "deadbeef0000" in msg
        assert "d4ca3796cb09" in msg
        assert "7705458bfcce" in msg


# ------------------------------------------------------------------ realtime


def _mixed_tree_entries() -> list:
    return [
        repo_file("data/trip_updates/2026-12-04.parquet", 200),
        repo_file("data/trip_updates/2026-12-02.parquet", 100),
        # Non-parquet file
        repo_file("data/trip_updates/summary.txt", 1),
        # Invalid calendar date, right length
        repo_file("data/trip_updates/2026-13-45.parquet", 1),
        # Compact date, wrong length
        repo_file("data/trip_updates/20261204.parquet", 1),
        # Parquet-like suffix but not a .parquet file
        repo_file("data/trip_updates/2026-12-04.parquet.bak", 1),
        # Folder whose name looks like a dated parquet; RepoFolder has no .size
        RepoFolder(path="data/trip_updates/2026-12-01.parquet", oid="0" * 40),
        # Unrelated folder
        RepoFolder(path="data/trip_updates/archive", oid="0" * 40),
    ]


class TestListDates:
    def test_filters_and_sorts(self, hub) -> None:
        hub["trees"]["data/trip_updates"] = _mixed_tree_entries()
        cat = Catalog()
        assert cat.list_dates("trip_updates") == [
            date(2026, 12, 2),
            date(2026, 12, 4),
        ]

    def test_folder_without_size_attribute_is_skipped(self, hub) -> None:
        folder = RepoFolder(
            path="data/alerts/2026-12-01.parquet", oid="0" * 40
        )
        assert not hasattr(folder, "size")
        hub["trees"]["data/alerts"] = [
            folder,
            repo_file("data/alerts/2026-12-02.parquet", 10),
        ]
        assert Catalog().list_dates("alerts") == [date(2026, 12, 2)]

    def test_invalid_table_raises_without_creating_api(self, hub) -> None:
        with pytest.raises(ValueError, match="bogus"):
            Catalog().list_dates("bogus")
        assert hub["api_instances"] == []
        assert hub["tree_calls"] == []

    @pytest.mark.parametrize("table", RT_TABLES)
    def test_list_repo_tree_call_shape(self, hub, table) -> None:
        cat = Catalog()
        cat.list_dates(table)
        assert hub["tree_calls"] == [
            {
                "repo_id": DEFAULT_REPO_ID,
                "path_in_repo": f"data/{table}",
                "repo_type": "dataset",
            }
        ]

    def test_api_created_lazily_with_token(self, hub) -> None:
        cat = Catalog(hf_token="hf_tok")
        assert hub["api_instances"] == []
        cat.list_dates("alerts")
        assert len(hub["api_instances"]) == 1
        assert hub["api_instances"][0].token == "hf_tok"
        assert cat._api is hub["api_instances"][0]

    def test_memoized(self, hub) -> None:
        hub["trees"]["data/alerts"] = [
            repo_file("data/alerts/2026-12-02.parquet", 10)
        ]
        cat = Catalog()
        cat.list_dates("alerts")
        cat.list_dates("alerts")
        assert len(hub["tree_calls"]) == 1

    def test_returned_list_mutation_does_not_corrupt_cache(self, hub) -> None:
        hub["trees"]["data/alerts"] = [
            repo_file("data/alerts/2026-12-02.parquet", 10)
        ]
        cat = Catalog()
        dates = cat.list_dates("alerts")
        dates.append(date(2030, 1, 1))
        assert cat.list_dates("alerts") == [date(2026, 12, 2)]
        assert cat._files["alerts"] == {date(2026, 12, 2): 10}

    def test_refresh_clears_cache_but_keeps_api(self, hub) -> None:
        hub["trees"]["data/alerts"] = [
            repo_file("data/alerts/2026-12-02.parquet", 10)
        ]
        cat = Catalog()
        cat.manifest()
        cat.list_dates("alerts")
        api = cat._api
        assert cat._manifest is not None
        assert "alerts" in cat._files
        assert len(hub["download_calls"]) == 1
        assert len(hub["tree_calls"]) == 1

        cat.refresh()
        assert cat._manifest is None
        assert cat._files == {}
        assert cat._api is api

        cat.manifest()
        cat.list_dates("alerts")
        assert cat._api is api
        assert len(hub["download_calls"]) == 2
        assert len(hub["tree_calls"]) == 2


class TestTotalBytes:
    def test_works_cold_before_list_dates(self, hub) -> None:
        hub["trees"]["data/trip_updates"] = [
            repo_file("data/trip_updates/2026-12-02.parquet", 100),
            repo_file("data/trip_updates/2026-12-04.parquet", 250),
        ]
        cat = Catalog()
        assert cat._files == {}
        assert cat.total_bytes(
            "trip_updates", ["2026-12-04", date(2026, 12, 2)]
        ) == 350

    def test_none_size_counts_as_zero(self, hub) -> None:
        hub["trees"]["data/alerts"] = [
            repo_file("data/alerts/2026-12-02.parquet", None),
            repo_file("data/alerts/2026-12-03.parquet", 42),
        ]
        cat = Catalog()
        assert cat.total_bytes(
            "alerts", ["2026-12-02", "2026-12-03"]
        ) == 42

    def test_empty_dates_raises(self, hub) -> None:
        cat = Catalog()
        with pytest.raises(ValueError, match="empty"):
            cat.total_bytes("alerts", [])

    def test_invalid_table_takes_precedence_over_empty_dates(self, hub) -> None:
        cat = Catalog()
        with pytest.raises(ValueError, match="Unknown realtime table"):
            cat.total_bytes("bogus", [])
        assert hub["tree_calls"] == []


class TestPaths:
    def test_rt_paths_hf_urls_preserve_input_order(self, hub) -> None:
        hub["trees"]["data/trip_updates"] = [
            repo_file("data/trip_updates/2026-12-02.parquet", 100),
            repo_file("data/trip_updates/2026-12-04.parquet", 200),
        ]
        cat = Catalog()
        assert cat.rt_paths(
            "trip_updates", ["2026-12-04", "2026-12-02"]
        ) == [
            "hf://datasets/wowow2005/yeg-gtfs-archive/data/trip_updates/2026-12-04.parquet",
            "hf://datasets/wowow2005/yeg-gtfs-archive/data/trip_updates/2026-12-02.parquet",
        ]
        # cache=False never downloads
        assert hub["download_calls"] == []

    def test_rt_path_single(self, hub) -> None:
        hub["trees"]["data/poll_health"] = [
            repo_file("data/poll_health/2026-12-07.parquet", 3177)
        ]
        cat = Catalog()
        assert (
            cat.rt_path("poll_health", "2026-12-07")
            == "hf://datasets/wowow2005/yeg-gtfs-archive/data/poll_health/2026-12-07.parquet"
        )

    def test_rt_paths_missing_date_reports_range(self, hub) -> None:
        hub["trees"]["data/trip_updates"] = [
            repo_file("data/trip_updates/2026-12-02.parquet", 1),
            repo_file("data/trip_updates/2026-12-04.parquet", 1),
        ]
        cat = Catalog()
        with pytest.raises(FileNotFoundError) as excinfo:
            cat.rt_paths("trip_updates", ["2026-12-02", "2026-12-09"])
        msg = str(excinfo.value)
        assert "2026-12-09" in msg
        assert "2026-12-02..2026-12-04" in msg

    def test_missing_date_with_no_files_reports_none_available(self, hub) -> None:
        hub["trees"]["data/alerts"] = []
        cat = Catalog()
        with pytest.raises(FileNotFoundError, match="none available"):
            cat.rt_path("alerts", "2026-12-02")

    def test_rt_paths_empty_dates_raises(self, hub) -> None:
        cat = Catalog()
        with pytest.raises(ValueError, match="empty"):
            cat.rt_paths("alerts", [])

    def test_rt_paths_invalid_table_raises(self, hub) -> None:
        with pytest.raises(ValueError, match="Unknown realtime table"):
            Catalog().rt_paths("bogus", ["2026-12-02"])
        assert hub["api_instances"] == []

    def test_rt_paths_bare_string_rejected(self, hub) -> None:
        cat = Catalog()
        with pytest.raises(TypeError):
            cat.rt_paths("alerts", "2026-12-02")
        assert hub["api_instances"] == []

    def test_rt_paths_cache_true_downloads(self, hub) -> None:
        hub["trees"]["data/trip_updates"] = [
            repo_file("data/trip_updates/2026-12-02.parquet", 100),
            repo_file("data/trip_updates/2026-12-04.parquet", 200),
        ]
        cat = Catalog(cache=True, cache_dir="/my/cache", hf_token="hf_tok")
        paths = cat.rt_paths("trip_updates", ["2026-12-04", "2026-12-02"])
        assert len(paths) == 2
        assert paths[0].endswith("data/trip_updates/2026-12-04.parquet")
        assert paths[1].endswith("data/trip_updates/2026-12-02.parquet")
        assert hub["download_calls"] == [
            {
                "repo_id": DEFAULT_REPO_ID,
                "filename": "data/trip_updates/2026-12-04.parquet",
                "repo_type": "dataset",
                "cache_dir": "/my/cache",
                "token": "hf_tok",
            },
            {
                "repo_id": DEFAULT_REPO_ID,
                "filename": "data/trip_updates/2026-12-02.parquet",
                "repo_type": "dataset",
                "cache_dir": "/my/cache",
                "token": "hf_tok",
            },
        ]


# ------------------------------------------------------------------ static


class TestStaticPath:
    def _snapshot(self, day: str = "2026-12-04") -> Snapshot:
        return Catalog().snapshot_for(day)

    def test_curated_table(self, hub) -> None:
        snap = self._snapshot()
        cat = Catalog()
        assert (
            cat.static_path("trips", snap)
            == "hf://datasets/wowow2005/yeg-gtfs-archive/static_parquet/trips/7705458bfcce.parquet"
        )

    def test_all_string_table_allowed_silently(self, hub) -> None:
        snap = self._snapshot()
        cat = Catalog()
        assert "fare_products" in snap.untyped_tables
        assert (
            cat.static_path("fare_products", snap)
            == "hf://datasets/wowow2005/yeg-gtfs-archive/static_parquet/fare_products/7705458bfcce.parquet"
        )

    def test_older_snapshot_uses_its_sha(self, hub) -> None:
        snap = self._snapshot("2026-12-03")
        assert (
            Catalog().static_path("routes", snap)
            == "hf://datasets/wowow2005/yeg-gtfs-archive/static_parquet/routes/d4ca3796cb09.parquet"
        )

    def test_skipped_table_includes_reason(self, hub) -> None:
        snap = self._snapshot()
        with pytest.raises(ValueError, match="no single-line CSV header"):
            Catalog().static_path("trip_pattern", snap)

    def test_unknown_table_lists_valid_tables(self, hub) -> None:
        snap = self._snapshot()
        with pytest.raises(ValueError, match="Unknown static table") as excinfo:
            Catalog().static_path("not_a_table", snap)
        msg = str(excinfo.value)
        assert "trips" in msg
        assert "fare_products" in msg

    def test_raw_string_snapshot_raises_type_error(self, hub) -> None:
        with pytest.raises(TypeError, match="Snapshot"):
            Catalog().static_path("trips", "d4ca3796cb09")

    def test_cache_true_routes_through_hf_hub_download(self, hub) -> None:
        snap = self._snapshot()
        hub["download_calls"].clear()
        cat = Catalog(cache=True, cache_dir="/static/cache", hf_token="hf_static")
        path = cat.static_path("trips", snap)
        assert path.endswith("static_parquet/trips/7705458bfcce.parquet")
        assert hub["download_calls"] == [
            {
                "repo_id": DEFAULT_REPO_ID,
                "filename": "static_parquet/trips/7705458bfcce.parquet",
                "repo_type": "dataset",
                "cache_dir": "/static/cache",
                "token": "hf_static",
            }
        ]

    def test_cache_false_never_downloads(self, hub) -> None:
        snap = self._snapshot()
        hub["download_calls"].clear()
        Catalog().static_path("trips", snap)
        assert hub["download_calls"] == []
