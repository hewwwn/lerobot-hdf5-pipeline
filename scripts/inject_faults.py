"""Fault injection: copy a good episode, break it in one known way, and check
that validation reports exactly that problem.

  python scripts/inject_faults.py --source /home/user/nas/processed/koch_pick_place_5_lego/v1/episode_000000.h5
"""
import argparse
import json
import shutil
from pathlib import Path

import h5py
import numpy as np

from pipeline.validate import validate_episode

FPS = 30.0


def per_frame_datasets(f):
    n = f["timestamp"].shape[0]
    out = []
    f.visititems(lambda name, obj: out.append(name) if isinstance(obj, h5py.Dataset) and obj.shape[:1] == (n,) else None)
    return out


def rewrite(src, dst, edit):
    """Copy src to dst, letting edit(name, array) change any per-frame dataset."""
    with h5py.File(src, "r") as fi, h5py.File(dst, "w") as fo:
        for k, v in fi.attrs.items():
            fo.attrs[k] = v
        names = per_frame_datasets(fi)
        for name in names:
            arr = fi[name][:]
            arr = edit(name, arr)
            if arr is None:
                continue
            ds = fo.create_dataset(name, data=arr, dtype=fi[name].dtype)
            for k, v in fi[name].attrs.items():
                ds.attrs[k] = v


def drop_frames(src, dst):
    keep = np.ones(h5py.File(src, "r")["timestamp"].shape[0], bool)
    keep[300:305] = False  # 5 frames lost in transfer
    rewrite(src, dst, lambda n, a: a[keep])


def camera_offset(src, dst):
    rewrite(src, dst, lambda n, a: a + 0.050 if n.endswith("phone_timestamp") else a)  # 50 ms clock offset


def nan_action(src, dst):
    def e(n, a):
        if n == "action":
            a = a.copy(); a[100, 2] = np.nan
        return a
    rewrite(src, dst, e)


def frozen_camera(src, dst):
    def e(n, a):
        if n == "observation/images/laptop":
            a = a.copy()
            for i in range(200, 260):
                a[i] = a[200]  # camera stalls for 2 s and resends the same JPEG
        return a
    rewrite(src, dst, e)


def short_camera(src, dst):
    def e(n, a):
        if n.startswith("observation/images/phone"):
            return a[:-10]  # last 10 frames of one camera missing
        return a
    rewrite(src, dst, e)


def non_monotonic(src, dst):
    def e(n, a):
        if n == "timestamp":
            a = a.copy(); a[400], a[401] = a[401], a[400]
        return a
    rewrite(src, dst, e)


def truncated(src, dst):
    shutil.copy(src, dst)
    size = dst.stat().st_size
    with open(dst, "r+b") as f:
        f.truncate(size // 2)  # copy to NAS interrupted halfway


CASES = [
    ("프레임 5개 누락", drop_frames, "frame_drop"),
    ("카메라 한 대 시각 50ms 어긋남", camera_offset, "camera_sync"),
    ("action에 NaN 1개", nan_action, "finite_values"),
    ("카메라 2초 멈춤(같은 이미지 반복)", frozen_camera, "frozen_camera"),
    ("카메라 한 대 마지막 10프레임 없음", short_camera, "length_consistency"),
    ("타임스탬프 순서 뒤바뀜", non_monotonic, "timestamp_monotonic"),
    ("복사 중단으로 파일 절반만 기록", truncated, "readable"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--work", default="/home/user/nas/faults")
    a = ap.parse_args()
    src = Path(a.source)
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)

    base = validate_episode(src, FPS)
    assert base.ok and not base.failed(), "source episode must be clean"
    rows = []
    for label, fn, expected in CASES:
        dst = work / f"{fn.__name__}.h5"
        fn(src, dst)
        rep = validate_episode(dst, FPS)
        failed = [r.check for r in rep.failed()]
        detail = next((r.detail for r in rep.results if r.check == expected), {})
        rows.append({"fault": label, "expected_check": expected, "failed_checks": failed,
                     "detected": expected in failed, "only_expected": failed == [expected],
                     "kept_out_of_version": not rep.ok, "detail": detail})
        print(json.dumps(rows[-1], ensure_ascii=False, default=str))
        dst.unlink()
    Path("docs/fault_injection.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=str))
    print(f"detected {sum(r['detected'] for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
