"""Build a tiny LeRobot v3.0 dataset on disk: 3 episodes, 2 cameras, 10 fps.

Episodes 0 and 1 share one video file per camera (as in real v3 datasets);
episode 2 is in a second file. Episode 2 copies episode 0's state/action so
the duplicate check has something to find.
"""
import json
import os
import uuid
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

FPS = 10
LENGTHS = [12, 15, 12]
CAMS = ["observation.images.left", "observation.images.right"]
H, W = 48, 64


def _encode(path: Path, n_frames: int, seed: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=FPS)
        s.codec_context.width, s.codec_context.height, s.codec_context.pix_fmt = W, H, "yuv420p"
        s.codec_context.qscale = 1
        for i in range(n_frames):
            img = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
            img[:8, :8] = (i * 7) % 255  # frames differ from each other
            for p in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


@pytest.fixture
def lerobot_root(tmp_path):
    root = tmp_path / "nas" / "raw" / "toy"
    info = {
        "codebase_version": "v3.0", "fps": FPS,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {**{c: {"dtype": "video", "shape": [H, W, 3]} for c in CAMS},
                     "observation.state": {"dtype": "float32", "shape": [3]},
                     "action": {"dtype": "float32", "shape": [3]}},
    }
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(info))
    (root / "SOURCE.json").write_text(json.dumps({"repo": "test/toy", "revision": "abc123", "license": "apache-2.0"}))

    rng = np.random.default_rng(0)
    rows = {k: [] for k in ["observation.state", "action", "episode_index", "frame_index", "timestamp", "index"]}
    states = {}
    idx = 0
    eps = []
    file_of = [0, 0, 1]
    video_t = {0: 0.0, 1: 0.0}
    for e, n in enumerate(LENGTHS):
        if e == 2:
            st, ac = states[0]
        else:
            st = rng.normal(size=(n, 3)).astype(np.float32)
            ac = rng.normal(size=(n, 3)).astype(np.float32)
            states[e] = (st, ac)
        start = idx
        for i in range(n):
            rows["observation.state"].append(st[i].tolist())
            rows["action"].append(ac[i].tolist())
            rows["episode_index"].append(e)
            rows["frame_index"].append(i)
            rows["timestamp"].append(i / FPS)
            rows["index"].append(idx)
            idx += 1
        fi = file_of[e]
        t0 = video_t[fi]
        video_t[fi] = t0 + n / FPS
        ep = {"episode_index": e, "data/chunk_index": 0, "data/file_index": 0,
              "dataset_from_index": start, "dataset_to_index": idx, "tasks": ["pick"], "length": n}
        for c in CAMS:
            ep.update({f"videos/{c}/chunk_index": 0, f"videos/{c}/file_index": fi,
                       f"videos/{c}/from_timestamp": t0, f"videos/{c}/to_timestamp": t0 + n / FPS})
        eps.append(ep)
    (root / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(pa.table(rows), root / "data" / "chunk-000" / "file-000.parquet")
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(eps), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    for c in CAMS:
        _encode(root / "videos" / c / "chunk-000" / "file-000.mp4", LENGTHS[0] + LENGTHS[1], seed=1)
        _encode(root / "videos" / c / "chunk-000" / "file-001.mp4", LENGTHS[2], seed=2)
    return root


# Every pipeline test runs on SQLite, and also on PostgreSQL when PG_TEST_URL
# points at a server where the user may create databases (CI starts one).
BACKENDS = ["sqlite"] + (["postgres"] if os.environ.get("PG_TEST_URL") else [])


@pytest.fixture(params=BACKENDS)
def catalog_target(request):
    if request.param == "sqlite":
        yield None  # the test uses the SQLite file on its storage root
        return
    import psycopg

    admin = os.environ["PG_TEST_URL"]
    name = "lhp_" + uuid.uuid4().hex[:12]
    with psycopg.connect(admin, autocommit=True) as c:
        c.execute(f"CREATE DATABASE {name}")
    base = admin.rsplit("/", 1)[0]
    yield f"{base}/{name}"
    with psycopg.connect(admin, autocommit=True) as c:
        c.execute(f"DROP DATABASE {name} WITH (FORCE)")
