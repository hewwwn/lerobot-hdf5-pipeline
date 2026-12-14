"""Download part of a LeRobot v3 dataset from the Hugging Face Hub onto the
storage root, pinned to one revision, and write SOURCE.json next to it.

  python scripts/fetch_lerobot.py lerobot/koch_pick_place_5_lego --files 0
    -> metadata, all parquet data, and video file-000 of every camera
"""
import argparse
import json
import os
import urllib.request
from pathlib import Path

API = "https://huggingface.co/api/datasets/{repo}"
FILE = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--root", default=os.environ.get("NAS_ROOT", "/home/user/nas"))
    ap.add_argument("--revision", default=None, help="git sha; default = current main, then pinned")
    ap.add_argument("--files", default="0", help="comma separated video file indices to fetch")
    a = ap.parse_args()

    meta = json.load(urllib.request.urlopen(API.format(repo=a.repo) + ("/revision/" + a.revision if a.revision else "")))
    rev = meta["sha"]
    name = a.repo.split("/")[-1]
    root = Path(a.root) / "raw" / name
    wanted = {f"file-{int(i):03d}.mp4" for i in a.files.split(",")}
    for s in meta["siblings"]:
        p = s["rfilename"]
        if p.startswith("videos/") and Path(p).name not in wanted:
            continue
        if p in (".gitattributes",):
            continue
        dst = root / p
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        with urllib.request.urlopen(FILE.format(repo=a.repo, rev=rev, path=p)) as r, open(tmp, "wb") as f:
            while block := r.read(1 << 20):
                f.write(block)
        os.replace(tmp, dst)
        print("fetched", p)
    source = {"repo": a.repo, "revision": rev, "license": (meta.get("cardData") or {}).get("license")}
    (root / "SOURCE.json").write_text(json.dumps(source, indent=1) + "\n")
    print(json.dumps(source))


if __name__ == "__main__":
    main()
