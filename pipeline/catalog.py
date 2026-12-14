"""Metadata store (SQLite here; the schema is Postgres-compatible)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .common import git_commit, now

SCHEMA = Path(__file__).with_name("schema.sql")


class Catalog:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(path, timeout=30, isolation_level=None)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA foreign_keys = ON")
        self.con.execute("PRAGMA journal_mode = WAL")
        self.con.executescript(SCHEMA.read_text())

    # -- helpers ---------------------------------------------------------
    def one(self, sql: str, *args):
        return self.con.execute(sql, args).fetchone()

    def all(self, sql: str, *args):
        return self.con.execute(sql, args).fetchall()

    def tx(self):
        """BEGIN IMMEDIATE so two workers never claim the same row."""
        return _Tx(self.con)

    # -- datasets and raw files -----------------------------------------
    def upsert_dataset(self, name, source_repo, source_revision, license, fps) -> int:
        row = self.one("SELECT id, source_revision FROM dataset WHERE name = ?", name)
        if row:
            if row["source_revision"] != source_revision:
                raise ValueError(
                    f"dataset {name} is registered at revision {row['source_revision']}, "
                    f"raw files are {source_revision}; register a new dataset name for a new revision"
                )
            return row["id"]
        cur = self.con.execute(
            "INSERT INTO dataset (name, source_repo, source_revision, license, fps, registered_at) VALUES (?,?,?,?,?,?)",
            (name, source_repo, source_revision, license, fps, now()),
        )
        return cur.lastrowid

    def upsert_raw_file(self, dataset_id, path, sha, size) -> str:
        """Returns 'new', 'same' or raises if a known file changed on disk."""
        row = self.one("SELECT sha256 FROM raw_file WHERE dataset_id = ? AND path = ?", dataset_id, path)
        if row is None:
            self.con.execute(
                "INSERT INTO raw_file (dataset_id, path, sha256, bytes, registered_at) VALUES (?,?,?,?,?)",
                (dataset_id, path, sha, size, now()),
            )
            return "new"
        if row["sha256"] != sha:
            raise ValueError(f"raw file changed after ingest: {path} ({row['sha256'][:12]} -> {sha[:12]})")
        return "same"

    def upsert_episode(self, dataset_id, index, length, task, source: dict) -> int:
        src = json.dumps(source, sort_keys=True)
        self.con.execute(
            """INSERT INTO episode (dataset_id, episode_index, length, task, source_json) VALUES (?,?,?,?,?)
               ON CONFLICT (dataset_id, episode_index) DO UPDATE SET length = excluded.length,
               task = excluded.task, source_json = excluded.source_json""",
            (dataset_id, index, length, task, src),
        )
        return self.one("SELECT id FROM episode WHERE dataset_id = ? AND episode_index = ?", dataset_id, index)["id"]

    # -- versions --------------------------------------------------------
    def get_or_create_version(self, dataset_id, version, converter_version, params: dict) -> int:
        p = json.dumps(params, sort_keys=True)
        row = self.one("SELECT id, params_json, converter_version FROM dataset_version WHERE dataset_id = ? AND version = ?",
                       dataset_id, version)
        if row:
            if row["params_json"] != p or row["converter_version"] != converter_version:
                raise ValueError(f"version {version} already exists with different settings; use a new version name")
            return row["id"]
        cur = self.con.execute(
            "INSERT INTO dataset_version (dataset_id, version, converter_version, params_json, created_at) VALUES (?,?,?,?,?)",
            (dataset_id, version, converter_version, p, now()),
        )
        return cur.lastrowid

    # -- runs ------------------------------------------------------------
    def start_run(self, command: str, params: dict) -> int:
        cur = self.con.execute(
            "INSERT INTO pipeline_run (command, params_json, git_commit, started_at) VALUES (?,?,?,?)",
            (command, json.dumps(params, sort_keys=True, default=str), git_commit(), now()),
        )
        return cur.lastrowid

    def finish_run(self, run_id: int, status: str) -> None:
        self.con.execute("UPDATE pipeline_run SET finished_at = ?, status = ? WHERE id = ?", (now(), status, run_id))

    def event(self, run_id, step, status, episode_id=None, duration_ms=None, message=None) -> None:
        self.con.execute(
            "INSERT INTO run_event (run_id, episode_id, step, status, duration_ms, message, at) VALUES (?,?,?,?,?,?,?)",
            (run_id, episode_id, step, status, duration_ms, message, now()),
        )


class _Tx:
    def __init__(self, con):
        self.con = con

    def __enter__(self):
        self.con.execute("BEGIN IMMEDIATE")
        return self.con

    def __exit__(self, exc_type, exc, tb):
        self.con.execute("ROLLBACK" if exc_type else "COMMIT")
        return False
