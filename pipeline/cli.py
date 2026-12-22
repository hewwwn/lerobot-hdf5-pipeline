"""Command line entry point.

  python -m pipeline.cli ingest   koch_pick_place_5_lego
  python -m pipeline.cli convert  koch_pick_place_5_lego --version v1
  python -m pipeline.cli retry    koch_pick_place_5_lego --version v1
  python -m pipeline.cli backfill koch_pick_place_5_lego --version v2 --resize 224
  python -m pipeline.cli verify   koch_pick_place_5_lego --version v1
  python -m pipeline.cli report   koch_pick_place_5_lego
  python -m pipeline.cli serve    --port 8000      # read-only catalog API (pipeline/api.py)
"""
from __future__ import annotations

import argparse
import json
import sys

from .catalog import Catalog, catalog_target
from .common import Metrics, Paths, storage_root
from .jobs import Ctx, convert, ingest, verify


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pipeline")
    ap.add_argument("--root", default=None, help="storage root (default $NAS_ROOT)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest"); p.add_argument("dataset")

    for name in ("convert", "backfill"):
        p = sub.add_parser(name)
        p.add_argument("dataset"); p.add_argument("--version", required=True)
        p.add_argument("--codec", choices=["jpeg", "raw"], default="jpeg")
        p.add_argument("--quality", type=int, default=90)
        p.add_argument("--compression", choices=["none", "gzip", "lzf"], default="lzf")
        p.add_argument("--chunk-frames", type=int, default=1)
        p.add_argument("--resize", type=int, default=None, help="also store a square resized copy")
        p.add_argument("--episodes", type=str, default=None, help="comma separated episode indices")
        p.add_argument("--max-attempts", type=int, default=3)
        p.add_argument("--max-invalid-fraction", type=float, default=None,
                       help="share of episodes a new version may quarantine (default 0.05); fixed per version")

    p = sub.add_parser("retry"); p.add_argument("dataset"); p.add_argument("--version", required=True)
    p.add_argument("--max-attempts", type=int, default=6)

    p = sub.add_parser("verify"); p.add_argument("dataset"); p.add_argument("--version", required=True)
    p = sub.add_parser("report"); p.add_argument("dataset")
    p = sub.add_parser("serve"); p.add_argument("--host", default="0.0.0.0"); p.add_argument("--port", type=int, default=8000)

    a = ap.parse_args(argv)
    paths = Paths(storage_root() if a.root is None else __import__("pathlib").Path(a.root))
    if a.cmd == "serve":
        import uvicorn

        from .api import create_app
        uvicorn.run(create_app(catalog_target(paths)), host=a.host, port=a.port)
        return 0
    cat = Catalog(catalog_target(paths))
    ctx = Ctx(paths, cat, Metrics())
    run_id = cat.start_run(a.cmd, vars(a))
    status = "ok"
    try:
        if a.cmd == "ingest":
            out = ingest(ctx, a.dataset)
        elif a.cmd in ("convert", "backfill"):
            out = convert(ctx, a.dataset, a.version, build_params(a), max_attempts=a.max_attempts,
                          episodes=[int(x) for x in a.episodes.split(",")] if a.episodes else None, run_id=run_id,
                          max_invalid_fraction=a.max_invalid_fraction)
        elif a.cmd == "retry":
            v = cat.one("""SELECT params_json FROM dataset_version v JOIN dataset d ON d.id=v.dataset_id
                           WHERE d.name=? AND v.version=?""", a.dataset, a.version)
            out = convert(ctx, a.dataset, a.version, json.loads(v["params_json"]), max_attempts=a.max_attempts,
                          only_status=("failed", "corrupt", "pending", "running"), run_id=run_id)
        elif a.cmd == "verify":
            out = verify(ctx, a.dataset, a.version)
        else:
            out = report(cat, a.dataset)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    except BaseException:
        status = "failed"
        raise
    finally:
        cat.finish_run(run_id, status)
        ctx.metrics.write(paths.metrics(a.cmd))


def build_params(a) -> dict:
    if a.codec == "jpeg":
        image = {"codec": "jpeg", "quality": a.quality}
    else:
        image = {"codec": "raw", "compression": None if a.compression == "none" else a.compression,
                 "chunk_frames": a.chunk_frames}
    params = {"image": image}
    if a.resize:
        params["resize"] = a.resize
    return params


def report(cat: Catalog, name: str) -> dict:
    out = {"versions": []}
    for v in cat.all("""SELECT v.* FROM dataset_version v JOIN dataset d ON d.id=v.dataset_id
                        WHERE d.name=? ORDER BY v.id""", name):
        st = {r["status"]: r["n"] for r in cat.all(
            "SELECT status, COUNT(*) n FROM episode_file WHERE dataset_version_id=? GROUP BY status", v["id"])}
        size = cat.one("SELECT CAST(COALESCE(SUM(bytes),0) AS BIGINT) b FROM episode_file WHERE dataset_version_id=?", v["id"])["b"]
        fails = {r["check_name"]: r["n"] for r in cat.all(
            """SELECT r.check_name, COUNT(*) n FROM validation_result r JOIN episode_file f ON f.id=r.episode_file_id
               WHERE f.dataset_version_id=? AND r.passed=0 GROUP BY r.check_name""", v["id"])}
        out["versions"].append({"version": v["version"], "status": v["status"], "params": json.loads(v["params_json"]),
                                "episodes": st, "bytes": size, "failed_checks": fails,
                                "manifest_sha256": v["manifest_sha256"]})
    return out


if __name__ == "__main__":
    sys.exit(main())
