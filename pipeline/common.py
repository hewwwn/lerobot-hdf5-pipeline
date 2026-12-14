"""Shared helpers: paths, hashing, timestamps, structured logging, metrics."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

CONVERTER_VERSION = "1.0.0"


@dataclass(frozen=True)
class Paths:
    """Layout on the storage root (a NAS mount in production, a local directory here)."""

    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def processed(self) -> Path:
        return self.root / "processed"

    @property
    def db(self) -> Path:
        return self.root / "meta" / "catalog.sqlite"

    def metrics(self, command: str) -> Path:
        # One textfile per command, for the Prometheus node_exporter textfile collector.
        return self.root / "meta" / "metrics" / f"{command}.prom"

    def raw_dataset(self, name: str) -> Path:
        return self.raw / name

    def version_dir(self, name: str, version: str) -> Path:
        return self.processed / name / version


def storage_root() -> Path:
    return Path(os.environ.get("NAS_ROOT", "/home/user/nas"))


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_text(parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode())
        h.update(b"\n")
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        repo = Path(__file__).resolve().parent.parent
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
        if out.returncode != 0:
            return None
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except OSError:
        return None


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": now(), "level": record.levelname, "msg": record.getMessage()}
        payload.update(getattr(record, "fields", {}))
        return json.dumps(payload, ensure_ascii=False)


def get_logger() -> logging.Logger:
    log = logging.getLogger("pipeline")
    if not log.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(JsonFormatter())
        log.addHandler(h)
        log.setLevel(os.environ.get("LOG_LEVEL", "INFO"))
    return log


def log_event(msg: str, level: int = logging.INFO, **fields) -> None:
    get_logger().log(level, msg, extra={"fields": fields})


@dataclass
class Metrics:
    """Counters and timings for one run, written as a Prometheus textfile."""

    counters: dict[str, float] = field(default_factory=dict)
    timings: dict[str, list[float]] = field(default_factory=dict)

    def inc(self, name: str, value: float = 1, **labels) -> None:
        key = name + _labels(labels)
        self.counters[key] = self.counters.get(key, 0) + value

    def observe(self, name: str, seconds: float) -> None:
        self.timings.setdefault(name, []).append(seconds)

    @contextmanager
    def timer(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.observe(name, time.perf_counter() - t)

    def write(self, path: Path) -> None:
        if not self.counters and not self.timings:
            return
        lines = []
        for key, v in sorted(self.counters.items()):
            lines.append(f"pipeline_{key} {v:g}")
        for name, xs in sorted(self.timings.items()):
            xs = sorted(xs)
            for q in (0.5, 0.95):
                idx = min(len(xs) - 1, int(round(q * (len(xs) - 1))))
                lines.append(f'pipeline_{name}_seconds{{quantile="{q}"}} {xs[idx]:.4f}')
            lines.append(f"pipeline_{name}_seconds_count {len(xs)}")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text("\n".join(lines) + "\n")
        os.replace(tmp, path)


def _labels(labels: dict) -> str:
    if not labels:
        return ""
    return "{" + ",".join(f'{k}="{v}"' for k, v in sorted(labels.items())) + "}"
