"""Read-only catalog API: which datasets and versions exist, which episode
files a version holds, and where each file came from.

  python -m pipeline.cli serve --port 8000        # or: uvicorn pipeline.api:app

It reads the same catalog as the CLI (CATALOG_URL, else the SQLite file on
the storage root) and never writes to it. Every request opens its own
connection, so the API can run beside workers that are converting.

  GET /health
  GET /datasets
  GET /datasets/{name}/versions
  GET /datasets/{name}/versions/{version}
  GET /datasets/{name}/versions/{version}/episodes?status=ok&task=pick&limit=100&offset=0
  GET /datasets/{name}/versions/{version}/episodes/{index}
"""
from __future__ import annotations

import json
from typing import Iterator

from fastapi import Depends, FastAPI, HTTPException, Query

from .catalog import Catalog, catalog_target
from .common import Paths, storage_root

EPISODE_STATUSES = ("pending", "running", "ok", "invalid", "failed", "corrupt")


def create_app(target=None) -> FastAPI:
    """`target` is a catalog path or URL; default: the same one the CLI uses."""
    app = FastAPI(title="lerobot-hdf5-pipeline catalog", version="1")

    def catalog() -> Iterator[Catalog]:
        cat = Catalog(target or catalog_target(Paths(storage_root())))
        try:
            yield cat
        finally:
            cat.close()

    @app.get("/health")
    def health(cat: Catalog = Depends(catalog)):
        cat.one("SELECT 1 AS ok")
        return {"status": "ok", "catalog": "postgresql" if cat.is_pg else "sqlite"}

    @app.get("/datasets")
    def datasets(cat: Catalog = Depends(catalog)):
        rows = cat.all("""SELECT d.name, d.source_repo, d.source_revision, d.license, d.fps, d.registered_at,
                                 (SELECT COUNT(*) FROM episode e WHERE e.dataset_id = d.id) AS episodes
                          FROM dataset d ORDER BY d.name""")
        return [dict(r) for r in rows]

    @app.get("/datasets/{name}/versions")
    def versions(name: str, cat: Catalog = Depends(catalog)):
        d = _dataset(cat, name)
        rows = cat.all("SELECT * FROM dataset_version WHERE dataset_id = ? ORDER BY id", d["id"])
        return [_version_summary(cat, v) for v in rows]

    @app.get("/datasets/{name}/versions/{version}")
    def version(name: str, version: str, cat: Catalog = Depends(catalog)):
        d = _dataset(cat, name)
        v = _version(cat, d, version)
        out = _version_summary(cat, v)
        out["params"] = json.loads(v["params_json"])
        out["converter_version"] = v["converter_version"]
        out["failed_checks"] = {r["check_name"]: r["n"] for r in cat.all(
            """SELECT r.check_name, COUNT(*) AS n FROM validation_result r
               JOIN episode_file f ON f.id = r.episode_file_id
               WHERE f.dataset_version_id = ? AND r.passed = 0 AND r.severity = 'error'
               GROUP BY r.check_name ORDER BY r.check_name""", v["id"])}
        out["quarantined"] = [r["episode_index"] for r in cat.all(
            """SELECT e.episode_index FROM episode_file f JOIN episode e ON e.id = f.episode_id
               WHERE f.dataset_version_id = ? AND f.status = 'invalid' ORDER BY e.episode_index""", v["id"])]
        out["source"] = {"repo": d["source_repo"], "revision": d["source_revision"], "license": d["license"]}
        return out

    @app.get("/datasets/{name}/versions/{version}/episodes")
    def episodes(name: str, version: str,
                 status: str | None = Query(None, description="one of " + ", ".join(EPISODE_STATUSES)),
                 task: str | None = Query(None, description="substring of the episode task"),
                 limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0),
                 cat: Catalog = Depends(catalog)):
        if status is not None and status not in EPISODE_STATUSES:
            raise HTTPException(422, f"status must be one of {', '.join(EPISODE_STATUSES)}")
        v = _version(cat, _dataset(cat, name), version)
        sql = """SELECT e.episode_index, e.length, e.task, f.status, f.path, f.sha256, f.bytes, f.attempts,
                        f.last_error, f.updated_at
                 FROM episode_file f JOIN episode e ON e.id = f.episode_id
                 WHERE f.dataset_version_id = ?"""
        args: list = [v["id"]]
        if status is not None:
            sql += " AND f.status = ?"
            args.append(status)
        if task is not None:
            sql += " AND e.task LIKE ?"
            args.append(f"%{task}%")
        sql += " ORDER BY e.episode_index LIMIT ? OFFSET ?"
        args += [limit, offset]
        return [dict(r) for r in cat.all(sql, *args)]

    @app.get("/datasets/{name}/versions/{version}/episodes/{index}")
    def episode(name: str, version: str, index: int, cat: Catalog = Depends(catalog)):
        d = _dataset(cat, name)
        v = _version(cat, d, version)
        f = cat.one("""SELECT f.*, e.episode_index, e.length, e.task, e.source_json
                       FROM episode_file f JOIN episode e ON e.id = f.episode_id
                       WHERE f.dataset_version_id = ? AND e.episode_index = ?""", v["id"], index)
        if f is None:
            raise HTTPException(404, f"episode {index} is not in {name}/{version}")
        checks = [{"check": r["check_name"], "passed": bool(r["passed"]), "severity": r["severity"],
                   "detail": json.loads(r["detail_json"])}
                  for r in cat.all("SELECT * FROM validation_result WHERE episode_file_id = ? ORDER BY id", f["id"])]
        return {
            "episode_index": f["episode_index"], "length": f["length"], "task": f["task"],
            "file": {k: f[k] for k in ("status", "path", "sha256", "bytes", "attempts", "last_error",
                                       "input_sha256", "updated_at")},
            "checks": checks,
            # From the training file back to the raw bytes it was made from.
            "lineage": {
                "dataset": name, "version": version, "version_status": v["status"],
                "source_repo": d["source_repo"], "source_revision": d["source_revision"],
                "raw_files": _raw_files(cat, d["id"], json.loads(f["source_json"])),
            },
        }

    return app


def _dataset(cat: Catalog, name: str):
    d = cat.one("SELECT * FROM dataset WHERE name = ?", name)
    if d is None:
        raise HTTPException(404, f"dataset {name} not found")
    return d


def _version(cat: Catalog, d, version: str):
    v = cat.one("SELECT * FROM dataset_version WHERE dataset_id = ? AND version = ?", d["id"], version)
    if v is None:
        raise HTTPException(404, f"version {version} of {d['name']} not found")
    return v


def _version_summary(cat: Catalog, v) -> dict:
    counts = {r["status"]: r["n"] for r in cat.all(
        "SELECT status, COUNT(*) AS n FROM episode_file WHERE dataset_version_id = ? GROUP BY status", v["id"])}
    size = cat.one("SELECT CAST(COALESCE(SUM(bytes), 0) AS BIGINT) AS b FROM episode_file "
                   "WHERE dataset_version_id = ? AND status = 'ok'", v["id"])["b"]
    return {"version": v["version"], "status": v["status"], "created_at": v["created_at"],
            "max_invalid_fraction": v["max_invalid_fraction"], "manifest_sha256": v["manifest_sha256"],
            "episodes": counts, "ok_bytes": size}


def _raw_files(cat: Catalog, dataset_id: int, source: dict) -> list[dict]:
    """The parquet and video files an episode was cut from, with their ingest checksums."""
    paths = [source["data"]] + [v["path"] for v in source["videos"].values()]
    out = []
    for p in sorted(set(paths)):
        r = cat.one("SELECT path, sha256, bytes FROM raw_file WHERE dataset_id = ? AND path = ?", dataset_id, p)
        out.append(dict(r) if r is not None else {"path": p, "sha256": None, "bytes": None})
    return out


app = create_app()
