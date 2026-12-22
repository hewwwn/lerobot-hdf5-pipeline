"""The read-only catalog API, on the same backends as the pipeline tests."""
import pytest
from fastapi.testclient import TestClient

from pipeline.api import create_app
from pipeline.jobs import convert, ingest

from test_pipeline import DS, ctx  # noqa: F401  (fixture)


@pytest.fixture
def client(ctx, catalog_target):  # noqa: F811
    ingest(ctx, DS)
    convert(ctx, DS, "v1", backoff_s=0, max_invalid_fraction=0.4)  # episode 2 is quarantined
    with TestClient(create_app(catalog_target or ctx.paths.db)) as c:
        yield c


def test_health_and_datasets(client):
    assert client.get("/health").json()["status"] == "ok"
    [d] = client.get("/datasets").json()
    assert d["name"] == DS and d["source_revision"] == "abc123" and d["episodes"] == 3


def test_version_summary_shows_quarantine(client):
    [v] = client.get(f"/datasets/{DS}/versions").json()
    assert v["status"] == "complete" and v["episodes"] == {"ok": 2, "invalid": 1}
    detail = client.get(f"/datasets/{DS}/versions/v1").json()
    assert detail["quarantined"] == [2]
    assert detail["failed_checks"] == {"duplicate_episode": 1}
    assert detail["source"]["repo"] == "test/toy"


def test_episode_list_filters_and_pages(client):
    ok = client.get(f"/datasets/{DS}/versions/v1/episodes", params={"status": "ok"}).json()
    assert [e["episode_index"] for e in ok] == [0, 1]
    assert client.get(f"/datasets/{DS}/versions/v1/episodes", params={"task": "pick", "limit": 1, "offset": 2}).json()[0]["episode_index"] == 2
    assert client.get(f"/datasets/{DS}/versions/v1/episodes", params={"task": "place"}).json() == []
    assert client.get(f"/datasets/{DS}/versions/v1/episodes", params={"status": "nope"}).status_code == 422


def test_episode_lineage_reaches_raw_files(client):
    e = client.get(f"/datasets/{DS}/versions/v1/episodes/1").json()
    assert e["file"]["status"] == "ok" and len(e["file"]["sha256"]) == 64
    assert {c["check"] for c in e["checks"]} >= {"camera_sync", "duplicate_episode"}
    raw = {r["path"]: r["sha256"] for r in e["lineage"]["raw_files"]}
    assert "data/chunk-000/file-000.parquet" in raw and all(len(s) == 64 for s in raw.values())
    assert len(raw) == 3  # parquet + one video per camera
    assert e["lineage"]["source_revision"] == "abc123"


def test_unknown_names_are_404(client):
    assert client.get("/datasets/nope/versions").status_code == 404
    assert client.get(f"/datasets/{DS}/versions/v9").status_code == 404
    assert client.get(f"/datasets/{DS}/versions/v1/episodes/99").status_code == 404
