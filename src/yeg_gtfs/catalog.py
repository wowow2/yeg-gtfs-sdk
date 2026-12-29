"""Catalog of realtime tables and static GTFS snapshots in the archive.

Realtime files live at ``data/<table>/<YYYY-MM-DD>.parquet`` (one per service
day, named by service date). Static GTFS snapshots are stored as Parquet under
``static_parquet/<table>/<sha12>.parquet`` and described by
``static_parquet/manifest.jsonl``. Online access is required in v1;
``huggingface_hub`` errors propagate unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from huggingface_hub import HfApi, RepoFile, hf_hub_download

from yeg_gtfs.time import DateLike, parse_date

DEFAULT_REPO_ID = "wowow2005/yeg-gtfs-archive"
RT_TABLES = ("trip_updates", "vehicle_positions", "alerts", "poll_health")
MANIFEST_PATH = "static_parquet/manifest.jsonl"


@dataclass(frozen=True)
class Snapshot:
    """One parsed static snapshot entry from ``static_parquet/manifest.jsonl``.

    Attributes
    ----------
    sha12:
        12-character snapshot id; pass to ``Archive.static(..., sha12=...)``.
    observed_date_utc:
        Date the snapshot was observed. ``Archive.static(service_date=...)``
        selects the newest snapshot observed on or before that date, falling
        back to the earliest snapshot when the date predates all entries.
    tables:
        Frozenset of available static table names (iteration order is
        arbitrary), including curated and untyped tables. Note that GTFS
        ``calendar`` is not present; only ``calendar_dates`` is.
    feed_info:
        Feed metadata for the snapshot, such as ``feed_version`` and feed
        validity dates.
    untyped_tables:
        Frozenset of tables stored with all-string columns.
    skipped_tables:
        Mapping of skipped table name to the conversion/header reason.
    """

    sha12: str
    observed_date_utc: date
    tables: frozenset[str]
    feed_info: dict[str, str]
    untyped_tables: frozenset[str]
    skipped_tables: dict[str, str]


def _parse_snapshot(record: dict) -> Snapshot:
    return Snapshot(
        sha12=record["sha12"],
        observed_date_utc=parse_date(record["observed_date_utc"]),
        tables=frozenset((record.get("tables") or {}).keys()),
        feed_info=dict(record.get("feed_info") or {}),
        untyped_tables=frozenset(record.get("untyped_tables") or ()),
        skipped_tables=dict(record.get("skipped_tables") or {}),
    )


class Catalog:
    """Lazy, memoized view over the archive repository on the HF Hub."""

    def __init__(
        self,
        repo_id: str = DEFAULT_REPO_ID,
        *,
        cache: bool = False,
        cache_dir: str | Path | None = None,
        hf_token: str | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.cache = cache
        self.cache_dir = cache_dir
        self.hf_token = hf_token
        self._manifest: list[Snapshot] | None = None
        self._files: dict[str, dict[date, int]] = {}
        self._api: HfApi | None = None

    def _get_api(self) -> HfApi:
        if self._api is None:
            self._api = HfApi(token=self.hf_token)
        return self._api

    def refresh(self) -> None:
        """Drop cached manifest and directory listings (keeps the API client)."""
        self._manifest = None
        self._files.clear()

    # ------------------------------------------------------------------ manifest

    def manifest(self) -> list[Snapshot]:
        """Return all static snapshots sorted by (observed_date_utc, sha12)."""
        if self._manifest is None:
            path = hf_hub_download(
                self.repo_id,
                filename=MANIFEST_PATH,
                repo_type="dataset",
                cache_dir=self.cache_dir,
                token=self.hf_token,
            )
            text = Path(path).read_text(encoding="utf-8")
            snapshots = [
                _parse_snapshot(json.loads(line))
                for line in text.splitlines()
                if line.strip()
            ]
            if not snapshots:
                raise ValueError(
                    f"Static manifest {MANIFEST_PATH!r} in {self.repo_id!r} is empty"
                )
            snapshots.sort(key=lambda s: (s.observed_date_utc, s.sha12))
            self._manifest = snapshots
        return list(self._manifest)

    def latest_snapshot(self) -> Snapshot:
        """Return the snapshot with the newest observed date."""
        return self.manifest()[-1]

    def snapshot_for(self, service_date: DateLike) -> Snapshot:
        """Return the newest snapshot observed on or before ``service_date``.

        Falls back to the earliest snapshot when ``service_date`` predates all
        of them.
        """
        d = parse_date(service_date)
        snapshots = self.manifest()
        eligible = [s for s in snapshots if s.observed_date_utc <= d]
        return eligible[-1] if eligible else snapshots[0]

    def snapshot_by_sha(self, sha12: str) -> Snapshot:
        """Return the snapshot with exactly this ``sha12``, else raise."""
        snapshots = self.manifest()
        for snapshot in snapshots:
            if snapshot.sha12 == sha12:
                return snapshot
        known = ", ".join(sorted(s.sha12 for s in snapshots))
        raise ValueError(
            f"Unknown snapshot sha {sha12!r}; known sha12 values: {known}"
        )

    # ---------------------------------------------------------------- realtime

    def _load_files(self, table: str) -> dict[date, int]:
        """List ``data/<table>`` once per session; map service date -> bytes."""
        if table not in RT_TABLES:
            raise ValueError(
                f"Unknown realtime table {table!r}; expected one of {RT_TABLES}"
            )
        if table in self._files:
            return self._files[table]

        files: dict[date, int] = {}
        entries = self._get_api().list_repo_tree(
            self.repo_id,
            path_in_repo=f"data/{table}",
            repo_type="dataset",
        )
        for entry in entries:
            if not isinstance(entry, RepoFile):
                continue
            name = entry.path.rsplit("/", 1)[-1]
            if not name.endswith(".parquet"):
                continue
            stem = name[: -len(".parquet")]
            if len(stem) != 10:
                continue
            try:
                day = date.fromisoformat(stem)
            except ValueError:
                continue
            files[day] = int(entry.size or 0)
        self._files[table] = files
        return files

    def list_dates(self, table: str) -> list[date]:
        """Return the available service dates for a realtime table, sorted."""
        return sorted(self._load_files(table))

    def _validate_rt_dates(
        self, table: str, dates: Sequence[DateLike]
    ) -> list[date]:
        """Validate table + dates and return parsed dates in input order."""
        if table not in RT_TABLES:
            raise ValueError(
                f"Unknown realtime table {table!r}; expected one of {RT_TABLES}"
            )
        if isinstance(dates, (str, bytes)):
            raise TypeError(
                "dates must be a sequence of dates, not a single string; "
                "wrap it in a list"
            )
        if len(dates) == 0:
            raise ValueError("dates cannot be empty")

        parsed = [parse_date(item) for item in dates]
        files = self._load_files(table)
        missing = [d for d in parsed if d not in files]
        if missing:
            if files:
                available = (
                    f"{min(files).isoformat()}..{max(files).isoformat()}"
                )
            else:
                available = "none available"
            missing_str = ", ".join(d.isoformat() for d in missing)
            raise FileNotFoundError(
                f"No {table!r} file for service date(s): {missing_str}; "
                f"available: {available}"
            )
        return parsed

    def total_bytes(self, table: str, dates: Sequence[DateLike]) -> int:
        """Sum the on-Hub byte sizes of ``table`` files for ``dates``."""
        parsed = self._validate_rt_dates(table, dates)
        files = self._load_files(table)
        return sum(files[d] for d in parsed)

    def rt_path(self, table: str, day: DateLike) -> str:
        """Return the path/URL for one realtime table file."""
        return self.rt_paths(table, [day])[0]

    def rt_paths(self, table: str, dates: Sequence[DateLike]) -> list[str]:
        """Return paths/URLs for realtime table files, in input order.

        With ``cache=False`` these are ``hf://datasets/...`` URLs for direct
        Polars/DuckDB scanning (explicit per date, never globs). With
        ``cache=True`` each file is downloaded via ``hf_hub_download`` and the
        local path is returned. Note that ``trip_updates`` files can be
        ~280 MB per day, so cached multi-day requests can be large downloads.
        """
        parsed = self._validate_rt_dates(table, dates)
        if self.cache:
            return [
                hf_hub_download(
                    self.repo_id,
                    filename=f"data/{table}/{d.isoformat()}.parquet",
                    repo_type="dataset",
                    cache_dir=self.cache_dir,
                    token=self.hf_token,
                )
                for d in parsed
            ]
        return [
            f"hf://datasets/{self.repo_id}/data/{table}/{d.isoformat()}.parquet"
            for d in parsed
        ]

    # ------------------------------------------------------------------ static

    def static_path(self, table: str, snapshot: Snapshot) -> str:
        """Return the path/URL for a static table within ``snapshot``.

        Every table listed in the snapshot's manifest entry is allowed,
        curated and ``all_string`` alike. Tables skipped during conversion
        raise with the recorded reason.
        """
        if not isinstance(snapshot, Snapshot):
            raise TypeError(
                f"Expected Snapshot, got {type(snapshot).__name__}"
            )
        if table in snapshot.skipped_tables:
            reason = snapshot.skipped_tables[table]
            raise ValueError(
                f"Static table {table!r} was skipped for snapshot "
                f"{snapshot.sha12!r}: {reason}"
            )
        if table not in snapshot.tables:
            valid = ", ".join(sorted(snapshot.tables))
            raise ValueError(
                f"Unknown static table {table!r} for snapshot "
                f"{snapshot.sha12!r}; valid tables: {valid}"
            )
        filename = f"static_parquet/{table}/{snapshot.sha12}.parquet"
        if self.cache:
            return hf_hub_download(
                self.repo_id,
                filename=filename,
                repo_type="dataset",
                cache_dir=self.cache_dir,
                token=self.hf_token,
            )
        return f"hf://datasets/{self.repo_id}/{filename}"
