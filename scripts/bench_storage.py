"""Compare HDF5 image storage layouts on one real episode (one camera).

For each layout: file size, write time, random single-frame read latency
(what a training data loader does), full sequential read, and for lossy
layouts the PSNR against the decoded source frames.
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import h5py
import numpy as np

from pipeline.h5store import read_frame, write_images
from pipeline.lerobot_source import LeRobotV3

LAYOUTS = [
    ("raw · 무압축 · 청크 1프레임", {"codec": "raw", "compression": None, "chunk_frames": 1}),
    ("raw · lzf · 청크 1프레임", {"codec": "raw", "compression": "lzf", "chunk_frames": 1}),
    ("raw · gzip-4 · 청크 1프레임", {"codec": "raw", "compression": "gzip", "level": 4, "chunk_frames": 1}),
    ("raw · gzip-4 · 청크 32프레임", {"codec": "raw", "compression": "gzip", "level": 4, "chunk_frames": 32}),
    ("raw · gzip-4 · 청크 32프레임 · 읽기 캐시 64MB", {"codec": "raw", "compression": "gzip", "level": 4, "chunk_frames": 32, "read_cache_mb": 64}),
    ("jpeg · q95", {"codec": "jpeg", "quality": 95}),
    ("jpeg · q90", {"codec": "jpeg", "quality": 90}),
    ("jpeg · q75", {"codec": "jpeg", "quality": 75}),
]


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def drop_cache(path):
    # Best effort: ask the kernel to forget the file's pages so reads hit disk.
    try:
        fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    except (AttributeError, OSError):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/home/user/nas/raw/koch_pick_place_5_lego")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--camera", default="observation.images.laptop")
    ap.add_argument("--out", default="/home/user/nas/bench")
    ap.add_argument("--random-reads", type=int, default=200)
    a = ap.parse_args()

    ds = LeRobotV3(Path(a.raw))
    ep = ds.read(ds.episodes()[a.episode])
    frames = ep.cameras[a.camera].frames
    t, h, w, c = frames.shape
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    idx = [rng.randrange(t) for _ in range(a.random_reads)]
    sample = idx[:30]
    rows = []
    for label, opt in LAYOUTS:
        p = out / "bench.h5"
        if p.exists():
            p.unlink()
        t0 = time.perf_counter()
        wopt = {k: v for k, v in opt.items() if k != "read_cache_mb"}
        with h5py.File(p, "w") as f:
            write_images(f, "img", frames, wopt)
        write_s = time.perf_counter() - t0
        size = p.stat().st_size
        drop_cache(p)
        cache = {"rdcc_nbytes": opt["read_cache_mb"] << 20, "rdcc_nslots": 10007} if opt.get("read_cache_mb") else {}
        with h5py.File(p, "r", **cache) as f:
            ds = f["img"]
            t0 = time.perf_counter()
            for i in idx:
                read_frame(ds, i)
            rand_ms = (time.perf_counter() - t0) / len(idx) * 1000
            t0 = time.perf_counter()
            for i in range(t):
                read_frame(ds, i)
            seq_fps = t / (time.perf_counter() - t0)
            q = [psnr(read_frame(ds, i), frames[i]) for i in sample]
        rows.append({
            "layout": label, "params": opt,
            "mb_per_episode_camera": round(size / 1e6, 1),
            "ratio_vs_raw": round(frames.nbytes / size, 2),
            "write_s": round(write_s, 2),
            "random_read_ms": round(rand_ms, 2),
            "sequential_read_fps": round(seq_fps, 1),
            "psnr_db": None if np.isinf(np.mean(q)) else round(float(np.mean(q)), 2),
        })
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
        p.unlink()
    meta = {"episode": a.episode, "camera": a.camera, "frames": t, "frame_shape": [h, w, c],
            "raw_mb": round(frames.nbytes / 1e6, 1), "rows": rows}
    Path("docs/bench_storage.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
