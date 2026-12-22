"""Fixtures: the toy LeRobot dataset (tests/toy_dataset.py) and the catalog backends."""
import os
import sys
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from toy_dataset import build  # noqa: E402

from pipeline.catalog import Catalog  # noqa: E402
from pipeline.common import Metrics, Paths  # noqa: E402
from pipeline.jobs import Ctx  # noqa: E402


@pytest.fixture
def lerobot_root(tmp_path):
    return build(tmp_path / "nas" / "raw" / "toy")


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


@pytest.fixture
def ctx(lerobot_root, catalog_target):
    """Storage root with the toy dataset and a catalog on the chosen backend."""
    paths = Paths(lerobot_root.parent.parent)
    cat = Catalog(catalog_target or paths.db)
    yield Ctx(paths, cat, Metrics())
    cat.close()
