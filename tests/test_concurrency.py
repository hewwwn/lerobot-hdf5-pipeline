"""Several worker processes converting the same version at once.

Each worker is a separate process with its own catalog connection, as when
several containers share one NAS and one PostgreSQL catalog. Writing an
episode is slowed down so that the workers really overlap.
"""
import json
import multiprocessing as mp
import time

from pipeline.catalog import Catalog
from pipeline.common import Metrics, Paths
from pipeline.jobs import Ctx, claim, convert, ingest

from test_pipeline import DS

WORKERS = 4


def _worker(root, target, start, out):
    import pipeline.jobs as jobs

    real = jobs.write_episode

    def slow(*a, **k):
        time.sleep(0.4)
        return real(*a, **k)

    jobs.write_episode = slow
    paths = Paths(root)
    cat = Catalog(target or paths.db)
    ctx = Ctx(paths, cat, Metrics())
    run_id = cat.start_run("convert", {})
    start.wait()
    counts = convert(ctx, DS, "v1", backoff_s=0, max_invalid_fraction=0.4, run_id=run_id)
    cat.close()
    out.put(counts)


def _run_workers(root, target, n=WORKERS):
    mpc = mp.get_context("spawn")
    start, out = mpc.Event(), mpc.Queue()
    procs = [mpc.Process(target=_worker, args=(root, target, start, out)) for _ in range(n)]
    for p in procs:
        p.start()
    time.sleep(1.5)  # let every worker import and connect before they all start
    start.set()
    results = [out.get(timeout=120) for _ in procs]
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    return results


def test_workers_convert_each_episode_once(lerobot_root, catalog_target):
    root = lerobot_root.parent.parent
    cat = Catalog(catalog_target or Paths(root).db)
    ingest(Ctx(Paths(root), cat, Metrics()), DS)

    results = _run_workers(root, catalog_target)

    assert sum(r["converted"] for r in results) == 3  # nobody converted an episode twice
    per_ep = cat.all("""SELECT e.episode_index, COUNT(*) AS n FROM run_event r JOIN episode e ON e.id = r.episode_id
                        WHERE r.step = 'convert' AND r.status = 'ok' GROUP BY e.episode_index ORDER BY e.episode_index""")
    assert [(r["episode_index"], r["n"]) for r in per_ep] == [(0, 1), (1, 1), (2, 1)]
    rows = cat.all("SELECT status, attempts FROM episode_file ORDER BY episode_id")
    assert [r["status"] for r in rows] == ["ok", "ok", "invalid"]  # the duplicate is still caught
    assert all(r["attempts"] == 1 for r in rows)
    v = cat.one("SELECT status, manifest_sha256 FROM dataset_version WHERE version = 'v1'")
    assert v["status"] == "complete" and v["manifest_sha256"]  # whoever finished last released it
    m = json.loads((Paths(root).version_dir(DS, "v1") / "MANIFEST.json").read_text())
    assert [e["episode_index"] for e in m["episodes"]] == [0, 1]
    cat.close()


def test_stale_running_claim_is_taken_over(ctx):
    ingest(ctx, DS)
    convert(ctx, DS, "v1", backoff_s=0, episodes=[0])
    row = ctx.cat.one("SELECT id, status, attempts, updated_at FROM episode_file")
    ctx.cat.execute("UPDATE episode_file SET status='running', updated_at='2000-01-01T00:00:00+00:00' WHERE id=?", row["id"])
    seen = ctx.cat.one("SELECT * FROM episode_file WHERE id=?", row["id"])
    assert claim(ctx.cat, row["id"], seen) is True  # a worker that died an hour ago does not block it forever
    seen = ctx.cat.one("SELECT * FROM episode_file WHERE id=?", row["id"])
    assert claim(ctx.cat, row["id"], seen) is False  # a fresh claim is respected


def test_claim_refuses_a_row_that_changed_since_it_was_read(ctx):
    ingest(ctx, DS)
    convert(ctx, DS, "v1", backoff_s=0, episodes=[0])
    stale = ctx.cat.one("SELECT * FROM episode_file")
    ctx.cat.execute("UPDATE episode_file SET status='ok', attempts=attempts+1 WHERE id=?", stale["id"])
    assert claim(ctx.cat, stale["id"], stale) is False  # another worker finished it in between
