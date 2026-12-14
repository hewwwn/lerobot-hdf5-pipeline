"""Per-episode HDF5 layout.

/timestamp                         (T,)        float64  seconds from episode start
/frame_index                       (T,)        int64
/observation/state                 (T, D)      float32
/action                            (T, D)      float32
/observation/images/<cam>          (T, H, W, 3) uint8   codec "raw"
                                   (T,) vlen uint8      codec "jpeg" (one JPEG per frame)
/observation/images/<cam>_timestamp (T,)       float64  frame pts from the video
/observation/images_224/<cam>      optional resized copy (backfilled in v2)

Root attributes carry provenance: source repo and revision, raw file hashes,
converter version, code commit and the conversion parameters.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from .lerobot_source import Episode

IMAGE_GROUP = "observation/images"


def cam_name(key: str) -> str:
    return key.split(".")[-1]


def write_episode(path: Path, ep: Episode, params: dict, provenance: dict) -> None:
    """Write to a temp file in the same directory, fsync, then rename, so a
    reader never sees a half-written episode and a failed write leaves the
    previous file untouched."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    try:
        with h5py.File(tmp, "w") as f:
            f.create_dataset("timestamp", data=ep.timestamp)
            f.create_dataset("frame_index", data=ep.frame_index)
            f.create_dataset("observation/state", data=ep.state)
            f.create_dataset("action", data=ep.action)
            for key, clip in ep.cameras.items():
                name = cam_name(key)
                write_images(f, f"{IMAGE_GROUP}/{name}", clip.frames, params["image"])
                f.create_dataset(f"{IMAGE_GROUP}/{name}_timestamp", data=clip.timestamps)
                if params.get("resize"):
                    small = resize_frames(clip.frames, params["resize"])
                    write_images(f, f"observation/images_{params['resize']}/{name}", small, params["image"])
            f.attrs["episode_index"] = ep.index
            f.attrs["task"] = ep.task
            f.attrs["provenance"] = json.dumps(provenance, sort_keys=True)
            f.attrs["params"] = json.dumps(params, sort_keys=True)
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_images(f: h5py.File, name: str, frames: np.ndarray, opt: dict) -> None:
    codec = opt["codec"]
    if codec == "raw":
        t, h, w, c = frames.shape
        chunk = (min(opt.get("chunk_frames", 1), t), h, w, c)
        comp = opt.get("compression")
        kwargs = {}
        if comp == "gzip":
            kwargs = {"compression": "gzip", "compression_opts": opt.get("level", 4)}
        elif comp == "lzf":
            kwargs = {"compression": "lzf"}
        if opt.get("shuffle"):
            kwargs["shuffle"] = True
        f.create_dataset(name, data=frames, chunks=chunk, **kwargs)
    elif codec == "jpeg":
        dt = h5py.vlen_dtype(np.dtype("uint8"))
        ds = f.create_dataset(name, shape=(len(frames),), dtype=dt)
        q = opt.get("quality", 90)
        for i, fr in enumerate(frames):
            buf = io.BytesIO()
            Image.fromarray(fr).save(buf, format="JPEG", quality=q)
            ds[i] = np.frombuffer(buf.getvalue(), dtype=np.uint8)
        ds.attrs["codec"] = "jpeg"
        ds.attrs["shape"] = frames.shape[1:]
    else:
        raise ValueError(f"unknown image codec {codec}")


def read_frame(ds: h5py.Dataset, i: int) -> np.ndarray:
    """Read one frame. Keep the dataset handle open across reads: HDF5's chunk
    cache lives on the handle, so reopening it per frame re-decompresses the
    whole chunk every time."""
    if ds.attrs.get("codec") == "jpeg":
        return np.asarray(Image.open(io.BytesIO(ds[i].tobytes())).convert("RGB"))
    return ds[i]


def num_frames(f: h5py.File, name: str) -> int:
    return f[name].shape[0]


def resize_frames(frames: np.ndarray, size: int) -> np.ndarray:
    return np.stack([np.asarray(Image.fromarray(fr).resize((size, size), Image.BILINEAR)) for fr in frames])


def cameras_in(f: h5py.File) -> list[str]:
    g = f.get(IMAGE_GROUP)
    if g is None:
        return []
    return sorted(k for k in g.keys() if not k.endswith("_timestamp"))
