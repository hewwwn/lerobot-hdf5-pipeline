import json

import h5py
import numpy as np
import pytest

from pipeline.catalog import Catalog
from pipeline.common import Metrics, Paths
from pipeline.h5store import read_frame
from pipeline.jobs import Ctx, convert, ingest, verify
from pipeline.validate import validate_episode

DS = "toy"


@pytest.fixture
def ctx(lerobot_root, catalog_target):
    paths = Paths(lerobot_root.parent.parent)
    cat = Catalog(catalog_target or paths.db)
    yield Ctx(paths, cat, Metrics())
    cat.close()


def statuses(ctx, version):
    return {r["episode_index"]: r["status"] for r in ctx.cat.all(
        """SELECT e.episode_index, f.status FROM episode_file f JOIN episode e ON e.id=f.episode_id
           JOIN dataset_version v ON v.id=f.dataset_version_id WHERE v.version=?""", version)}


def test_ingest_registers_files_and_episodes(ctx):
    out = ingest(ctx, DS)
    assert out["episodes_registered"] == 3
    assert out["raw_files_new"] >= 7
    again = ingest(ctx, DS)
    assert again["raw_files_new"] == 0  # idempotent


def test_raw_file_change_is_refused(ctx, lerobot_root):
    ingest(ctx, DS)
    with open(lerobot_root / "meta" / "info.json", "a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="raw file changed"):
        ingest(ctx, DS)


def test_convert_writes_hdf5_with_provenance_and_sync(ctx):
    ingest(ctx, DS)
    out = convert(ctx, DS, "v1", backoff_s=0)
    assert out["converted"] == 3
    p = ctx.paths.version_dir(DS, "v1") / "episode_000001.h5"
    with h5py.File(p) as f:
        assert f["timestamp"].shape == (15,)
        assert f["observation/images/left"].shape == (15,)
        frame = read_frame(f["observation/images/left"], 3)
        assert frame.shape == (48, 64, 3)
        prov = json.loads(f.attrs["provenance"])
        assert prov["source_revision"] == "abc123"
        assert set(prov["raw_inputs"]) == {"data/chunk-000/file-000.parquet",
                                           "videos/observation.images.left/chunk-000/file-000.mp4",
                                           "videos/observation.images.right/chunk-000/file-000.mp4"}
        # episode 1 starts 1.2 s into the shared video file; timestamps must be re-based
        assert np.allclose(f["observation/images/left_timestamp"][:], f["timestamp"][:], atol=1e-3)


def test_too_many_invalid_episodes_hold_the_version(ctx):
    ingest(ctx, DS)
    out = convert(ctx, DS, "v1", backoff_s=0)  # default allowance 5% of 3 episodes = 0
    st = statuses(ctx, "v1")
    assert st[0] == "ok" and st[1] == "ok"
    assert st[2] == "invalid"  # same state/action as episode 0
    assert out["version_status"] == "held"
    assert not (ctx.paths.version_dir(DS, "v1") / "MANIFEST.json").exists()


def test_invalid_episode_is_quarantined_within_allowance(ctx):
    ingest(ctx, DS)
    out = convert(ctx, DS, "v1", backoff_s=0, max_invalid_fraction=0.4)  # 1 of 3 allowed
    assert out["version_status"] == "complete"
    m = json.loads((ctx.paths.version_dir(DS, "v1") / "MANIFEST.json").read_text())
    assert [e["episode_index"] for e in m["episodes"]] == [0, 1]
    assert m["quarantined"] == [{"episode_index": 2, "failed_checks": ["duplicate_episode"]}]
    assert m["policy"]["allowed_invalid"] == 1


def test_unfinished_episode_keeps_version_building(ctx, monkeypatch):
    ingest(ctx, DS)
    monkeypatch.setenv("FAULT_TRANSIENT", "1:5")
    out = convert(ctx, DS, "v1", max_attempts=2, backoff_s=0, max_invalid_fraction=0.4)
    assert out["version_status"] == "building"  # a failed episode is not a quarantined one


def test_quarantine_allowance_is_fixed_per_version(ctx):
    ingest(ctx, DS)
    convert(ctx, DS, "v1", backoff_s=0)
    with pytest.raises(ValueError, match="different settings"):
        convert(ctx, DS, "v1", backoff_s=0, max_invalid_fraction=0.4)


def test_claim_is_exclusive(ctx, catalog_target):
    from pipeline.catalog import Catalog
    from pipeline.jobs import claim

    ingest(ctx, DS)
    convert(ctx, DS, "v1", backoff_s=0)
    fid = ctx.cat.one("SELECT id FROM episode_file ORDER BY id LIMIT 1")["id"]
    other = Catalog(catalog_target or ctx.paths.db)  # a second worker with its own connection
    try:
        assert claim(ctx.cat, fid) is True
        assert claim(other, fid) is False  # still running and fresh: the second worker backs off
    finally:
        other.close()


def test_rerun_skips_finished_episodes(ctx):
    ingest(ctx, DS)
    convert(ctx, DS, "v1", backoff_s=0)
    out = convert(ctx, DS, "v1", backoff_s=0)
    assert out["converted"] == 0 and out["skipped_up_to_date"] == 3


def test_transient_errors_are_retried(ctx, monkeypatch):
    ingest(ctx, DS)
    monkeypatch.setenv("FAULT_TRANSIENT", "1:2")  # episode 1 fails its first two attempts
    convert(ctx, DS, "v1", max_attempts=3, backoff_s=0)
    row = ctx.cat.one("SELECT f.status, f.attempts FROM episode_file f JOIN episode e ON e.id=f.episode_id WHERE e.episode_index=1")
    assert row["status"] == "ok" and row["attempts"] == 3


def test_failed_after_max_attempts_then_retry_command_recovers(ctx, monkeypatch):
    ingest(ctx, DS)
    monkeypatch.setenv("FAULT_TRANSIENT", "1:5")
    convert(ctx, DS, "v1", max_attempts=2, backoff_s=0)
    assert statuses(ctx, "v1")[1] == "failed"
    monkeypatch.delenv("FAULT_TRANSIENT")
    convert(ctx, DS, "v1", max_attempts=6, only_status=("failed",), backoff_s=0)
    assert statuses(ctx, "v1")[1] == "ok"


def test_verify_detects_corruption_and_convert_rebuilds(ctx):
    ingest(ctx, DS)
    convert(ctx, DS, "v1", backoff_s=0)
    p = ctx.paths.version_dir(DS, "v1") / "episode_000000.h5"
    data = bytearray(p.read_bytes())
    data[len(data) // 2] ^= 0xFF
    p.write_bytes(bytes(data))
    assert verify(ctx, DS, "v1")["corrupt_episodes"] == [0]
    convert(ctx, DS, "v1", only_status=("corrupt",), backoff_s=0)
    assert verify(ctx, DS, "v1")["corrupt_episodes"] == []


def test_backfill_new_version_leaves_old_version_untouched(ctx):
    ingest(ctx, DS)
    convert(ctx, DS, "v1", backoff_s=0)
    v1 = ctx.paths.version_dir(DS, "v1")
    before = {p.name: p.read_bytes() for p in v1.glob("*.h5")}
    convert(ctx, DS, "v2", {"image": {"codec": "jpeg", "quality": 90}, "resize": 32}, backoff_s=0)
    assert {p.name: p.read_bytes() for p in v1.glob("*.h5")} == before
    with h5py.File(ctx.paths.version_dir(DS, "v2") / "episode_000000.h5") as f:
        assert read_frame(f["observation/images_32/left"], 0).shape == (32, 32, 3)


def test_version_params_cannot_change_silently(ctx):
    ingest(ctx, DS)
    convert(ctx, DS, "v1", backoff_s=0)
    with pytest.raises(ValueError, match="different settings"):
        convert(ctx, DS, "v1", {"image": {"codec": "jpeg", "quality": 50}}, backoff_s=0)


def test_raw_codec_roundtrip(ctx):
    ingest(ctx, DS)
    convert(ctx, DS, "raw", {"image": {"codec": "raw", "compression": "gzip", "chunk_frames": 4}}, backoff_s=0)
    p = ctx.paths.version_dir(DS, "raw") / "episode_000000.h5"
    with h5py.File(p) as f:
        ds = f["observation/images/left"]
        assert ds.chunks == (4, 48, 64, 3) and ds.compression == "gzip"
    assert validate_episode(p, 10).ok


def test_missing_raw_file_fails_without_retrying(ctx, lerobot_root):
    ingest(ctx, DS)
    (lerobot_root / "videos" / "observation.images.left" / "chunk-000" / "file-001.mp4").unlink()
    convert(ctx, DS, "v1", backoff_s=0, max_invalid_fraction=0.4)
    row = ctx.cat.one("""SELECT f.status, f.attempts, f.last_error FROM episode_file f JOIN episode e ON e.id=f.episode_id
                         WHERE e.episode_index = 2""")
    assert row["status"] == "failed" and row["attempts"] == 1
    assert "FileNotFoundError" in row["last_error"]
    assert ctx.metrics.counters.get("retries", 0) == 0
