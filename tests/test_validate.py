import h5py
import numpy as np

from pipeline.validate import validate_episode

FPS = 10.0


def make(path, n=30, *, drop=None, offset=0.0, nan=False, freeze=0, short=0, swap=False):
    ts = np.arange(n) / FPS
    keep = np.ones(n, bool)
    if drop:
        keep[drop[0]:drop[1]] = False
    ts = ts[keep]
    m = len(ts)
    if swap:
        ts[5], ts[6] = ts[6], ts[5]
    rng = np.random.default_rng(0)
    state = rng.normal(size=(m, 3)).astype(np.float32)
    action = rng.normal(size=(m, 3)).astype(np.float32)
    if nan:
        action[3, 1] = np.nan
    imgs = rng.integers(0, 255, (m, 4, 4, 3), dtype=np.uint8)
    for i in range(1, freeze):
        imgs[i] = imgs[0]
    with h5py.File(path, "w") as f:
        f["timestamp"] = ts
        f["frame_index"] = np.arange(m)
        f["observation/state"] = state
        f["action"] = action
        f["observation/images/cam"] = imgs[: m - short]
        f["observation/images/cam_timestamp"] = (ts + offset)[: m - short]
    return path


def failed(path):
    return [r.check for r in validate_episode(path, FPS).failed()]


def test_clean(tmp_path):
    assert failed(make(tmp_path / "a.h5")) == []


def test_frame_drop(tmp_path):
    rep = validate_episode(make(tmp_path / "a.h5", drop=(10, 13)), FPS)
    r = next(x for x in rep.results if x.check == "frame_drop")
    assert not r.passed and r.detail["missing_frames"] == 3


def test_camera_offset(tmp_path):
    assert failed(make(tmp_path / "a.h5", offset=0.08)) == ["camera_sync"]


def test_small_offset_within_tolerance(tmp_path):
    assert failed(make(tmp_path / "a.h5", offset=0.02)) == []  # tolerance is half a frame (50 ms at 10 fps)


def test_nan(tmp_path):
    assert failed(make(tmp_path / "a.h5", nan=True)) == ["finite_values"]


def test_frozen_camera_is_warning(tmp_path):
    rep = validate_episode(make(tmp_path / "a.h5", freeze=20), FPS)
    assert [r.check for r in rep.failed()] == ["frozen_camera"]
    assert rep.ok  # warning only


def test_short_camera(tmp_path):
    assert "length_consistency" in failed(make(tmp_path / "a.h5", short=2))


def test_non_monotonic(tmp_path):
    assert "timestamp_monotonic" in failed(make(tmp_path / "a.h5", swap=True))


def test_truncated(tmp_path):
    p = make(tmp_path / "a.h5")
    data = p.read_bytes()
    p.write_bytes(data[: len(data) // 2])
    assert failed(p) == ["readable"]


def test_missing_dataset(tmp_path):
    p = tmp_path / "a.h5"
    with h5py.File(p, "w") as f:
        f["timestamp"] = np.arange(3) / FPS
    rep = validate_episode(p, FPS)
    assert not rep.ok and rep.results[0].detail["missing"]
