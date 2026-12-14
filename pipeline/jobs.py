"""Pipeline commands: ingest, convert (also used for backfill), retry, verify."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from .catalog import Catalog
from .common import CONVERTER_VERSION, Metrics, Paths, log_event, now, sha256_file, sha256_text
from .h5store import write_episode
from .lerobot_source import LeRobotV3
from .validate import Result, validate_episode

DEFAULT_PARAMS = {"image": {"codec": "jpeg", "quality": 90}}


class TransientError(OSError):
    """Errors worth retrying: NAS write hiccups, lost mounts, timeouts."""


@dataclass
class Ctx:
    paths: Paths
    cat: Catalog
    metrics: Metrics


# --------------------------------------------------------------------- ingest
def ingest(ctx: Ctx, name: str) -> dict:
    """Register the raw files on the NAS and the episodes they fully contain."""
    root = ctx.paths.raw_dataset(name)
    source = json.loads((root / "SOURCE.json").read_text())
    ds = LeRobotV3(root)
    dataset_id = ctx.cat.upsert_dataset(name, source["repo"], source["revision"], source.get("license"), ds.fps)

    new = same = 0
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        rel = str(p.relative_to(root))
        with ctx.metrics.timer("hash_raw"):
            sha = sha256_file(p)
        status = ctx.cat.upsert_raw_file(dataset_id, rel, sha, p.stat().st_size)
        new += status == "new"
        same += status == "same"

    registered, skipped = 0, []
    for ep in ds.episodes():
        src = ds.source_of(ep)
        needed = [src["data"]] + [v["path"] for v in src["videos"].values()]
        if not all((root / n).exists() for n in needed):
            skipped.append(ep["episode_index"])
            continue
        task = (ep.get("tasks") or [""])[0]
        ctx.cat.upsert_episode(dataset_id, ep["episode_index"], ep["length"], task, src)
        registered += 1
    summary = {"raw_files_new": new, "raw_files_unchanged": same, "episodes_registered": registered,
               "episodes_waiting_for_raw": len(skipped)}
    log_event("ingest done", dataset=name, **summary)
    ctx.metrics.inc("raw_files_registered", new)
    ctx.metrics.inc("episodes_registered", registered)
    return summary


# -------------------------------------------------------------------- convert
def convert(ctx: Ctx, name: str, version: str, params: dict | None = None, *, max_attempts: int = 3,
            episodes: list[int] | None = None, only_status: tuple[str, ...] | None = None, run_id: int | None = None,
            backoff_s: float = 0.5) -> dict:
    """Bring every registered episode into `version`. Safe to re-run: episodes
    whose output exists, matches its recorded hash and was built from the same
    raw inputs are skipped. Episodes registered after the version was first
    built are converted on the next run (incremental), and a new version name
    with new params rebuilds everything from raw without touching older
    versions (backfill)."""
    params = params or DEFAULT_PARAMS
    cat = ctx.cat
    ds_row = cat.one("SELECT * FROM dataset WHERE name = ?", name)
    if ds_row is None:
        raise SystemExit(f"dataset {name} is not ingested")
    version_id = cat.get_or_create_version(ds_row["id"], version, CONVERTER_VERSION, params)
    source = LeRobotV3(ctx.paths.raw_dataset(name))
    by_index = {e["episode_index"]: e for e in source.episodes()}
    out_dir = ctx.paths.version_dir(name, version)

    eps = cat.all("SELECT * FROM episode WHERE dataset_id = ? ORDER BY episode_index", ds_row["id"])
    if episodes is not None:
        eps = [e for e in eps if e["episode_index"] in set(episodes)]
    for e in eps:
        cat.con.execute(
            "INSERT OR IGNORE INTO episode_file (episode_id, dataset_version_id, updated_at) VALUES (?,?,?)",
            (e["id"], version_id, now()),
        )

    counts = {"converted": 0, "skipped_up_to_date": 0, "invalid": 0, "failed": 0}
    for e in eps:
        row = cat.one("SELECT * FROM episode_file WHERE episode_id = ? AND dataset_version_id = ?", e["id"], version_id)
        if only_status and row["status"] not in only_status:
            continue
        src = json.loads(e["source_json"])
        input_sha = input_hash(cat, ds_row["id"], src)
        target = out_dir / f"episode_{e['episode_index']:06d}.h5"

        if up_to_date(row, target, input_sha):
            counts["skipped_up_to_date"] += 1
            continue
        if not claim(cat, row["id"]):
            continue  # another worker has it

        provenance = {
            "source_repo": ds_row["source_repo"],
            "source_revision": ds_row["source_revision"],
            "raw_inputs": raw_inputs(cat, ds_row["id"], src),
            "episode_source": src,
            "converter_version": CONVERTER_VERSION,
            "dataset_version": version,
            "code_commit": cat.one("SELECT git_commit FROM pipeline_run WHERE id = ?", run_id)["git_commit"] if run_id else None,
            "converted_at": now(),
        }
        outcome = convert_one(ctx, source, by_index[e["episode_index"]], target, params, provenance,
                              ds_row["fps"], row["attempts"], max_attempts, backoff_s, run_id, e["id"])
        if outcome["status"] == "failed":
            cat.con.execute("UPDATE episode_file SET status='failed', attempts=?, last_error=?, input_sha256=?, updated_at=? WHERE id=?",
                            (outcome["attempts"], outcome["error"], input_sha, now(), row["id"]))
            counts["failed"] += 1
            ctx.metrics.inc("episodes_failed")
            continue

        report = outcome["report"]
        dup = duplicate_of(cat, version_id, row["id"], report.content_sha256)
        report.results.append(Result("duplicate_episode", dup is None,
                                     detail={"same_content_as_episode": dup} if dup is not None else {}))
        status = "ok" if report.ok else "invalid"
        with cat.tx() as con:
            con.execute("DELETE FROM validation_result WHERE episode_file_id = ?", (row["id"],))
            for r in report.results:
                con.execute(
                    "INSERT INTO validation_result (episode_file_id, check_name, passed, severity, detail_json, checked_at) VALUES (?,?,?,?,?,?)",
                    (row["id"], r.check, int(r.passed), r.severity, json.dumps(r.detail, ensure_ascii=False), now()),
                )
            con.execute(
                """UPDATE episode_file SET status=?, path=?, sha256=?, bytes=?, attempts=?, last_error=NULL,
                   input_sha256=?, content_sha256=?, updated_at=? WHERE id=?""",
                (status, str(target.relative_to(ctx.paths.root)), outcome["sha256"], target.stat().st_size,
                 outcome["attempts"], input_sha, report.content_sha256, now(), row["id"]),
            )
        counts["converted"] += 1
        if status == "invalid":
            counts["invalid"] += 1
            ctx.metrics.inc("episodes_invalid")
        for r in report.failed():
            ctx.metrics.inc("validation_failures", check=r.check)
        ctx.metrics.inc("episodes_converted")
        ctx.metrics.inc("bytes_written", target.stat().st_size)

    counts["version_status"] = finalize_version(ctx, name, version, version_id)
    log_event("convert done", dataset=name, version=version, **counts)
    return counts


def convert_one(ctx, source, ep_meta, target, params, provenance, fps, prev_attempts, max_attempts, backoff_s,
                run_id, episode_id) -> dict:
    attempts = prev_attempts
    last_error = None
    while attempts < max_attempts:
        attempts += 1
        t0 = time.perf_counter()
        try:
            with ctx.metrics.timer("read_episode"):
                ep = source.read(ep_meta)
            maybe_inject_fault(ep_meta["episode_index"], attempts)
            with ctx.metrics.timer("write_episode"):
                write_episode(target, ep, params, provenance)
            sha = sha256_file(target)
            with ctx.metrics.timer("validate_episode"):
                report = validate_episode(target, fps)
            ms = int((time.perf_counter() - t0) * 1000)
            ctx.metrics.observe("convert_episode", ms / 1000)
            if run_id:
                ctx.cat.event(run_id, "convert", "ok", episode_id, ms, f"attempt {attempts}")
            log_event("episode converted", episode=ep_meta["episode_index"], attempt=attempts, ms=ms,
                      valid=report.ok, failed_checks=[r.check for r in report.failed()])
            return {"status": "done", "attempts": attempts, "sha256": sha, "report": report}
        except (TransientError, OSError) as e:
            last_error = f"{type(e).__name__}: {e}"
            ctx.metrics.inc("retries")
            if run_id:
                ctx.cat.event(run_id, "convert", "retry", episode_id, None, last_error)
            log_event("transient error, retrying", episode=ep_meta["episode_index"], attempt=attempts, error=last_error)
            time.sleep(backoff_s * 2 ** (attempts - 1))
        except Exception as e:  # bad data: retrying will not help
            last_error = f"{type(e).__name__}: {e}"
            if run_id:
                ctx.cat.event(run_id, "convert", "failed", episode_id, None, last_error)
            log_event("episode failed", episode=ep_meta["episode_index"], error=last_error)
            return {"status": "failed", "attempts": max(attempts, max_attempts), "error": last_error}
    return {"status": "failed", "attempts": attempts, "error": last_error}


def maybe_inject_fault(episode_index: int, attempt: int) -> None:
    """Simulate a flaky NAS: the first N attempts of listed episodes fail."""
    spec = os.environ.get("FAULT_TRANSIENT")  # e.g. "3,7:1" -> episodes 3 and 7 fail their first attempt
    if not spec:
        return
    eps, _, n = spec.partition(":")
    if str(episode_index) in eps.split(",") and attempt <= int(n or 1):
        raise TransientError(f"injected NAS write error (attempt {attempt})")


# ----------------------------------------------------------------- utilities
def input_hash(cat: Catalog, dataset_id: int, src: dict) -> str:
    return sha256_text(f"{p}:{s}" for p, s in raw_inputs(cat, dataset_id, src).items())


def raw_inputs(cat: Catalog, dataset_id: int, src: dict) -> dict:
    paths = [src["data"]] + [v["path"] for v in src["videos"].values()]
    out = {}
    for p in sorted(set(paths)):
        r = cat.one("SELECT sha256 FROM raw_file WHERE dataset_id = ? AND path = ?", dataset_id, p)
        out[p] = r["sha256"] if r else None
    return out


def up_to_date(row, target: Path, input_sha: str) -> bool:
    if row["status"] not in ("ok", "invalid") or row["input_sha256"] != input_sha:
        return False
    return target.exists() and target.stat().st_size == row["bytes"]


def claim(cat: Catalog, episode_file_id: int, stale_after_s: int = 3600) -> bool:
    with cat.tx() as con:
        r = con.execute("SELECT status, updated_at FROM episode_file WHERE id = ?", (episode_file_id,)).fetchone()
        if r["status"] == "running":
            age = time.time() - _epoch(r["updated_at"])
            if age < stale_after_s:
                return False
        con.execute("UPDATE episode_file SET status='running', updated_at=? WHERE id=?", (now(), episode_file_id))
    return True


def _epoch(iso: str) -> float:
    from datetime import datetime
    return datetime.fromisoformat(iso).timestamp()


def duplicate_of(cat: Catalog, version_id: int, file_id: int, content_sha: str | None):
    if content_sha is None:
        return None
    r = cat.one(
        """SELECT e.episode_index FROM episode_file f JOIN episode e ON e.id = f.episode_id
           WHERE f.dataset_version_id = ? AND f.id != ? AND f.content_sha256 = ? ORDER BY e.episode_index LIMIT 1""",
        version_id, file_id, content_sha)
    return r["episode_index"] if r else None


def finalize_version(ctx: Ctx, name: str, version: str, version_id: int) -> str:
    """A version is complete only when every registered episode converted and
    passed its error-level checks. The manifest pins exactly which files it holds."""
    cat = ctx.cat
    rows = cat.all(
        """SELECT e.episode_index, f.status, f.path, f.sha256, f.bytes FROM episode_file f
           JOIN episode e ON e.id = f.episode_id WHERE f.dataset_version_id = ? ORDER BY e.episode_index""",
        version_id)
    statuses = {r["status"] for r in rows}
    registered = cat.one("""SELECT COUNT(*) n FROM episode WHERE dataset_id =
                            (SELECT dataset_id FROM dataset_version WHERE id = ?)""", version_id)["n"]
    if rows and len(rows) == registered and statuses == {"ok"}:
        manifest = {"dataset": name, "version": version, "episodes": [dict(r) for r in rows]}
        body = json.dumps(manifest, sort_keys=True, indent=1)
        msha = sha256_text([body])
        path = ctx.paths.version_dir(name, version) / "MANIFEST.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(body)
        os.replace(tmp, path)
        cat.con.execute("UPDATE dataset_version SET status='complete', manifest_sha256=? WHERE id=?", (msha, version_id))
        return "complete"
    stale = ctx.paths.version_dir(name, version) / "MANIFEST.json"
    if stale.exists():
        stale.unlink()  # a manifest must never describe an incomplete version
    cat.con.execute("UPDATE dataset_version SET status='building', manifest_sha256=NULL WHERE id=?", (version_id,))
    return "building"


# --------------------------------------------------------------------- verify
def verify(ctx: Ctx, name: str, version: str) -> dict:
    """Re-hash stored files. A file whose bytes changed after it was written
    (bit rot, partial copy, manual edit) is marked corrupt so the next
    convert/retry rebuilds it from raw."""
    cat = ctx.cat
    v = cat.one("""SELECT v.id FROM dataset_version v JOIN dataset d ON d.id = v.dataset_id
                   WHERE d.name = ? AND v.version = ?""", name, version)
    bad = []
    rows = cat.all("SELECT f.id, f.path, f.sha256, e.episode_index FROM episode_file f JOIN episode e ON e.id=f.episode_id "
                   "WHERE f.dataset_version_id = ? AND f.status IN ('ok','invalid')", v["id"])
    for r in rows:
        p = ctx.paths.root / r["path"]
        actual = sha256_file(p) if p.exists() else None
        if actual != r["sha256"]:
            bad.append(r["episode_index"])
            cat.con.execute("UPDATE episode_file SET status='corrupt', last_error=?, updated_at=? WHERE id=?",
                            (f"checksum mismatch: expected {r['sha256'][:12]}, got {(actual or 'missing')[:12]}", now(), r["id"]))
    finalize_version(ctx, name, version, v["id"])
    ctx.metrics.inc("files_corrupt", len(bad))
    log_event("verify done", dataset=name, version=version, checked=len(rows), corrupt=bad)
    return {"checked": len(rows), "corrupt_episodes": bad}
