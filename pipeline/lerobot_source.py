"""Read one episode out of a LeRobot v3.0 dataset directory.

In v3.0 several episodes share one parquet file and one mp4 per camera, so an
episode is a row range in the parquet plus a time range in each video.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq


@dataclass
class CameraClip:
    frames: np.ndarray        # (T, H, W, 3) uint8
    timestamps: np.ndarray    # (T,) seconds from episode start, from the video pts


@dataclass
class Episode:
    index: int
    task: str
    timestamp: np.ndarray     # (T,) seconds, from the parquet
    frame_index: np.ndarray   # (T,)
    state: np.ndarray         # (T, D)
    action: np.ndarray        # (T, D)
    cameras: dict[str, CameraClip]


class LeRobotV3:
    def __init__(self, root: Path):
        self.root = root
        self.info = json.loads((root / "meta" / "info.json").read_text())
        if not str(self.info.get("codebase_version", "")).startswith("v3"):
            raise ValueError(f"expected LeRobot v3 dataset, got {self.info.get('codebase_version')}")
        self.fps = float(self.info["fps"])
        self.cameras = sorted(k for k, v in self.info["features"].items() if v["dtype"] == "video")
        self._episodes = None
        self._data_cache: dict[Path, object] = {}

    # -- metadata --------------------------------------------------------
    def episodes(self) -> list[dict]:
        if self._episodes is None:
            rows = []
            for f in sorted((self.root / "meta" / "episodes").rglob("*.parquet")):
                rows.extend(pq.read_table(f).to_pylist())
            self._episodes = sorted(rows, key=lambda r: r["episode_index"])
        return self._episodes

    def data_path(self, ep: dict) -> Path:
        tpl = self.info["data_path"]
        return self.root / tpl.format(chunk_index=ep["data/chunk_index"], file_index=ep["data/file_index"])

    def video_path(self, ep: dict, cam: str) -> Path:
        tpl = self.info["video_path"]
        return self.root / tpl.format(
            video_key=cam,
            chunk_index=ep[f"videos/{cam}/chunk_index"],
            file_index=ep[f"videos/{cam}/file_index"],
        )

    def source_of(self, ep: dict) -> dict:
        """Where this episode lives in the raw files (stored in the catalog)."""
        src = {
            "data": str(self.data_path(ep).relative_to(self.root)),
            "rows": [ep["dataset_from_index"], ep["dataset_to_index"]],
            "videos": {},
        }
        for cam in self.cameras:
            src["videos"][cam] = {
                "path": str(self.video_path(ep, cam).relative_to(self.root)),
                "from": ep[f"videos/{cam}/from_timestamp"],
                "to": ep[f"videos/{cam}/to_timestamp"],
            }
        return src

    # -- payload ---------------------------------------------------------
    def read(self, ep: dict) -> Episode:
        path = self.data_path(ep)
        table = self._data_cache.get(path)
        if table is None:
            table = pq.read_table(path)
            self._data_cache = {path: table}
        lo, hi = ep["dataset_from_index"], ep["dataset_to_index"]
        part = table.slice(lo, hi - lo).to_pydict()
        if any(i != ep["episode_index"] for i in part["episode_index"]):
            raise ValueError(f"row range {lo}:{hi} does not belong to episode {ep['episode_index']}")
        cameras = {}
        for cam in self.cameras:
            cameras[cam] = decode_clip(
                self.video_path(ep, cam),
                ep[f"videos/{cam}/from_timestamp"],
                ep[f"videos/{cam}/to_timestamp"],
            )
        tasks = ep.get("tasks") or [""]
        return Episode(
            index=ep["episode_index"],
            task=tasks[0],
            timestamp=np.asarray(part["timestamp"], dtype=np.float64),
            frame_index=np.asarray(part["frame_index"], dtype=np.int64),
            state=np.asarray(part["observation.state"], dtype=np.float32),
            action=np.asarray(part["action"], dtype=np.float32),
            cameras=cameras,
        )


def decode_clip(path: Path, t_from: float, t_to: float) -> CameraClip:
    """Decode frames whose pts falls in [t_from, t_to). Timestamps are returned
    relative to t_from so they can be compared with the parquet timestamps."""
    eps = 1e-4
    frames, ts = [], []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.codec_context.thread_type = "AUTO"
        tb = s.time_base
        c.seek(int(max(t_from - 1.0, 0) / tb), stream=s, backward=True)
        for frame in c.decode(s):
            if frame.pts is None:
                continue
            t = float(frame.pts * tb)
            if t < t_from - eps:
                continue
            if t >= t_to - eps:
                break
            frames.append(frame.to_ndarray(format="rgb24"))
            ts.append(t - t_from)
    if not frames:
        raise ValueError(f"no frames in {path.name} between {t_from} and {t_to}")
    return CameraClip(np.stack(frames), np.asarray(ts, dtype=np.float64))
