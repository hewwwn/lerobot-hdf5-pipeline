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


# OSErrors that mean the input is not there. They fail the episode at once
# instead of using up the retries; `retry` picks it up after the file (or the
# mount) is back.
MISSING_INPUT = (FileNotFoundError, NotADirectoryError, IsADirectoryError)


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
            backoff_s: float = 0.5, max_invalid_fraction: float | None = None) -> dict:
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
    version_id = cat.get_or_create_version(ds_row["id"], version, CONVERTER_VERSION, params, max_invalid_fraction)
    source = LeRobotV3(ctx.paths.raw_dataset(name))
    by_index = {e["episode_index"]: e for e in source.episodes()}
    out_dir = ctx.paths.version_dir(name, version)

    eps = cat.all("SELECT * FROM episode WHERE dataset_id = ? ORDER BY episode_index", ds_row["id"])
    if episodes is not None:
        eps = [e for e in eps if e["episode_index"] in set(episodes)]
    for e in eps:
        cat.con.execute(
            "INSERT INTO episode_file (episode_id, dataset_version_id, updated_at) VALUES (?,?,?) ON CONFLICT DO NOTHING",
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
        if not claim(cat, row["id"], row):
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
        with cat.tx() as con:
            lock_version(cat, version_id)  # duplicate check and write as one step per version
            dup = duplicate_of(cat, version_id, row["id"], report.content_sha256, e["episode_index"])
            report.results.append(Result("duplicate_episode", dup is None,
                                         detail={"same_content_as_episode": dup} if dup is not None else {}))
            status = "ok" if report.ok else "invalid"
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
            if report.content_sha256 is not None:
                mark_later_duplicates(cat, version_id, row["id"], report.content_sha256, e["episode_index"])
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
        except MISSING_INPUT as e:  # a raw file is gone: retrying now will not bring it back
            last_error = f"{type(e).__name__}: {e}"
            if run_id:
                ctx.cat.event(run_id, "convert", "failed", episode_id, None, last_error)
            log_event("episode input missing", episode=ep_meta["episode_index"], error=last_error)
            return {"status": "failed", "attempts": attempts, "error": last_error}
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


def claim(cat: Catalog, episode_file_id: int, seen=None, stale_after_s: int = 3600) -> bool:
    """Mark an episode file as `running` for this worker, or say no.

    No if another worker is running it (unless its claim is older than
    `stale_after_s`: that worker died), or if the row changed since this
    worker read it as `seen` (another worker finished or retried it in
    between; the next run looks at it again)."""
    with cat.tx() as con:
        r = con.execute("SELECT status, attempts, updated_at FROM episode_file WHERE id = ?" + cat.lock_row,
                        (episode_file_id,)).fetchone()
        if r["status"] == "running":
            if time.time() - _epoch(r["updated_at"]) < stale_after_s:
                return False
        elif seen is not None and (r["status"], r["attempts"], r["updated_at"]) != (seen["status"], seen["attempts"], seen["updated_at"]):
            return False
        con.execute("UPDATE episode_file SET status='running', updated_at=? WHERE id=?", (now(), episode_file_id))
    return True


def _epoch(iso: str) -> float:
    from datetime import datetime
    return datetime.fromisoformat(iso).timestamp()


def lock_version(cat: Catalog, version_id: int) -> None:
    """Inside cat.tx(): hold the version row until commit. On SQLite the
    transaction already has the database write lock."""
    if cat.is_pg:
        cat.execute("SELECT id FROM dataset_version WHERE id = ? FOR UPDATE", version_id)


def duplicate_of(cat: Catalog, version_id: int, file_id: int, content_sha: str | None, episode_index: int):
    """The lowest-numbered other episode in the version with the same state
    and action, if it comes before this one. Which copy is kept does not
    depend on which worker finished first: always the lowest index."""
    if content_sha is None:
        return None
    r = cat.one(
        """SELECT MIN(e.episode_index) AS first FROM episode_file f JOIN episode e ON e.id = f.episode_id
           WHERE f.dataset_version_id = ? AND f.id != ? AND f.content_sha256 = ?""",
        version_id, file_id, content_sha)
    first = r["first"] if r else None
    return first if first is not None and first < episode_index else None


def mark_later_duplicates(cat: Catalog, version_id: int, file_id: int, content_sha: str, episode_index: int) -> None:
    """Episodes with the same content but a higher index that were accepted
    before this one finished become duplicates of it."""
    for r in cat.all(
            """SELECT f.id FROM episode_file f JOIN episode e ON e.id = f.episode_id
               WHERE f.dataset_version_id = ? AND f.id != ? AND f.content_sha256 = ? AND e.episode_index > ?
                 AND f.status = 'ok'""",
            version_id, file_id, content_sha, episode_index):
        cat.execute("""UPDATE validation_result SET passed = 0, detail_json = ?, checked_at = ?
                       WHERE episode_file_id = ? AND check_name = 'duplicate_episode'""",
                    json.dumps({"same_content_as_episode": episode_index}), now(), r["id"])
        cat.execute("UPDATE episode_file SET status = 'invalid', updated_at = ? WHERE id = ?", now(), r["id"])


def finalize_version(ctx: Ctx, name: str, version: str, version_id: int) -> str:
    """Decide whether a version can be released.

    building  some episode is not finished yet (pending, running, failed, corrupt)
    held      every episode is finished, but more episodes failed validation
              than the version allows (max_invalid_fraction); nothing is released
    complete  every episode is finished and the invalid ones fit the allowance:
              they are quarantined, i.e. left out of the manifest and listed in
              it with the checks they failed, so the release is not blocked by a
              few bad recordings and nobody has to guess what was dropped

    The manifest pins exactly which files the version holds."""
    with ctx.cat.tx():
        lock_version(ctx.cat, version_id)  # workers finishing at once decide one after another
        return _finalize(ctx, name, version, version_id)


def _finalize(ctx: Ctx, name: str, version: str, version_id: int) -> str:
    cat = ctx.cat
    rows = cat.all(
        """SELECT f.id, e.episode_index, f.status, f.path, f.sha256, f.bytes FROM episode_file f
           JOIN episode e ON e.id = f.episode_id WHERE f.dataset_version_id = ? ORDER BY e.episode_index""",
        version_id)
    v = cat.one("""SELECT max_invalid_fraction, (SELECT COUNT(*) FROM episode e WHERE e.dataset_id = dv.dataset_id) n
                   FROM dataset_version dv WHERE dv.id = ?""", version_id)
    registered = v["n"]
    unfinished = [r for r in rows if r["status"] not in ("ok", "invalid")]
    invalid = [r for r in rows if r["status"] == "invalid"]
    allowed = int(v["max_invalid_fraction"] * registered + 1e-9)  # floor: 5% of 19 episodes is 0

    if not rows or len(rows) < registered or unfinished:
        status = "building"
    elif len(invalid) > allowed:
        status = "held"
        log_event("version held: too many invalid episodes", dataset=name, version=version,
                  invalid=len(invalid), allowed=allowed, registered=registered)
    else:
        status = "complete"

    path = ctx.paths.version_dir(name, version) / "MANIFEST.json"
    if status != "complete":
        if path.exists():
            path.unlink()  # a manifest must never describe an unreleased version
        cat.con.execute("UPDATE dataset_version SET status=?, manifest_sha256=NULL WHERE id=?", (status, version_id))
        return status

    keep = ("episode_index", "status", "path", "sha256", "bytes")
    manifest = {
        "dataset": name, "version": version,
        "episodes": [{k: r[k] for k in keep} for r in rows if r["status"] == "ok"],
        "quarantined": [{"episode_index": r["episode_index"], "failed_checks": failed_checks(cat, r["id"])}
                        for r in invalid],
        "policy": {"max_invalid_fraction": v["max_invalid_fraction"], "registered": registered, "allowed_invalid": allowed},
    }
    body = json.dumps(manifest, sort_keys=True, indent=1)
    msha = sha256_text([body])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".MANIFEST.{os.getpid()}.tmp")
    tmp.write_text(body)
    os.replace(tmp, path)
    cat.con.execute("UPDATE dataset_version SET status='complete', manifest_sha256=? WHERE id=?", (msha, version_id))
    ctx.metrics.inc("episodes_quarantined", len(invalid))
    return "complete"


def failed_checks(cat: Catalog, episode_file_id: int) -> list[str]:
    return [r["check_name"] for r in cat.all(
        """SELECT check_name FROM validation_result WHERE episode_file_id = ? AND passed = 0 AND severity = 'error'
           ORDER BY check_name""", episode_file_id)]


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
