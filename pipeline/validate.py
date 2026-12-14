"""Checks run on every converted episode before it can enter a dataset version.

Each check returns a result row; an episode with any failed `error` check is
kept out of the version manifest. `warning` checks are recorded for review.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import h5py
import numpy as np

from .h5store import IMAGE_GROUP, cameras_in

REQUIRED = ("timestamp", "frame_index", "observation/state", "action")


@dataclass
class Result:
    check: str
    passed: bool
    severity: str = "error"
    detail: dict = field(default_factory=dict)


@dataclass
class Report:
    results: list[Result]
    content_sha256: str | None  # hash of state+action, used to find duplicate episodes

    @property
    def ok(self) -> bool:
        return all(r.passed or r.severity != "error" for r in self.results)

    def failed(self) -> list[Result]:
        return [r for r in self.results if not r.passed]


def validate_episode(path, fps: float, sync_tolerance_s: float | None = None, freeze_frames: int = 15) -> Report:
    tol = sync_tolerance_s if sync_tolerance_s is not None else 0.5 / fps
    period = 1.0 / fps
    results: list[Result] = []
    try:
        f = h5py.File(path, "r")
    except Exception as e:  # truncated or overwritten file
        return Report([Result("readable", False, detail={"error": f"{type(e).__name__}: {e}"})], None)

    with f:
        missing = [k for k in REQUIRED if k not in f]
        cams = cameras_in(f)
        if not cams:
            missing.append(IMAGE_GROUP)
        results.append(Result("readable", not missing, detail={"missing": missing}))
        if missing:
            return Report(results, None)

        ts = f["timestamp"][:]
        state = f["observation/state"][:]
        action = f["action"][:]
        n = len(ts)

        lengths = {"timestamp": n, "state": len(state), "action": len(action)}
        for cam in cams:
            lengths[cam] = f[f"{IMAGE_GROUP}/{cam}"].shape[0]
            lengths[f"{cam}_timestamp"] = f[f"{IMAGE_GROUP}/{cam}_timestamp"].shape[0]
        results.append(Result("length_consistency", len(set(lengths.values())) == 1, detail=lengths))

        d = np.diff(ts)
        results.append(Result("timestamp_monotonic", bool(np.all(d > 0)),
                              detail={"non_increasing_at": np.where(d <= 0)[0][:20].tolist()}))

        gaps = np.where(d > 1.5 * period)[0]
        results.append(Result("frame_drop", len(gaps) == 0, detail={
            "gaps": len(gaps),
            "missing_frames": int(np.round(d[gaps] / period).sum() - len(gaps)) if len(gaps) else 0,
            "first_gap_at_s": [round(float(ts[i]), 4) for i in gaps[:10]],
        }))

        sync = {}
        sync_ok = True
        cam_ts = {}
        for cam in cams:
            ct = f[f"{IMAGE_GROUP}/{cam}_timestamp"][:]
            cam_ts[cam] = ct
            if len(ct) != n:
                sync[cam] = {"max_offset_ms": None, "reason": "length mismatch"}
                sync_ok = False
                continue
            off = np.abs(ct - ts)
            sync[cam] = {"max_offset_ms": round(float(off.max()) * 1000, 3),
                         "frames_over_tolerance": int((off > tol).sum())}
            sync_ok &= bool(off.max() <= tol)
        results.append(Result("camera_sync", sync_ok, detail={"tolerance_ms": round(tol * 1000, 3), **sync}))

        bad_state = int((~np.isfinite(state)).sum())
        bad_action = int((~np.isfinite(action)).sum())
        results.append(Result("finite_values", bad_state == 0 and bad_action == 0,
                              detail={"state_non_finite": bad_state, "action_non_finite": bad_action}))

        frozen = {}
        for cam in cams:
            run = longest_identical_run(f[f"{IMAGE_GROUP}/{cam}"])
            frozen[cam] = run
        results.append(Result("frozen_camera", all(v["frames"] < freeze_frames for v in frozen.values()),
                              severity="warning", detail={"limit_frames": freeze_frames, **frozen}))

        h = hashlib.sha256()
        h.update(np.ascontiguousarray(state).tobytes())
        h.update(np.ascontiguousarray(action).tobytes())
        return Report(results, h.hexdigest())


def longest_identical_run(ds: h5py.Dataset) -> dict:
    """Longest run of byte-identical consecutive frames (a stalled camera
    keeps resending the same image)."""
    best, cur, start, best_start = 1, 1, 0, 0
    prev = None
    for i in range(ds.shape[0]):
        digest = hashlib.blake2b(np.asarray(ds[i]).tobytes(), digest_size=16).digest()
        if digest == prev:
            cur += 1
        else:
            cur, start = 1, i
        if cur > best:
            best, best_start = cur, start
        prev = digest
    return {"frames": best, "from_frame": best_start}
