"""Day 15 tests: routing + dependency override (no real file needed)."""
import json

import pytest
from fastapi.testclient import TestClient

from app.api import NewsStore, Settings, app, get_news_store, get_settings

ITEMS = [
    {"title": "A", "url": "https://a.example/1", "source": "arxiv", "published": "2026-12-08"},
    {"title": "B", "url": "https://b.example/2", "source": "openai", "published": "2026-12-08"},
    {"title": "C", "url": "https://c.example/3", "source": "arxiv", "published": "2026-12-07"},
]


@pytest.fixture()
def client(tmp_path):
    path = tmp_path / "news.jsonl"
    path.write_text("\n".join(json.dumps(i) for i in ITEMS), encoding="utf-8")
    app.dependency_overrides[get_settings] = lambda: Settings(news_path=str(path))
    app.dependency_overrides[get_news_store] = lambda: NewsStore(str(path))
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_list_news_default(client):
    body = client.get("/news").json()
    assert body["total"] == 3
    assert [i["title"] for i in body["items"]] == ["A", "B", "C"]


def test_list_news_limit_and_source(client):
    body = client.get("/news", params={"limit": 1}).json()
    assert body["total"] == 3 and len(body["items"]) == 1
    body = client.get("/news", params={"source": "arxiv"}).json()
    assert body["total"] == 2
    assert all(i["source"] == "arxiv" for i in body["items"])


def test_list_news_bad_limit_422(client):
    assert client.get("/news", params={"limit": 0}).status_code == 422


def test_get_item_and_404(client):
    assert client.get("/news/1").json()["title"] == "B"
    assert client.get("/news/99").status_code == 404


def test_missing_file_is_empty_not_crash(tmp_path):
    app.dependency_overrides[get_news_store] = lambda: NewsStore(str(tmp_path / "nope.jsonl"))
    try:
        body = TestClient(app).get("/news").json()
        assert body == {"total": 0, "items": []}
    finally:
        app.dependency_overrides.clear()


def test_post_news_valid_and_invalid(client):
    ok = client.post("/news", json={"title": "New", "url": "https://x.example/1", "source": "manual"})
    assert ok.status_code == 201
    assert ok.json()["title"] == "New"
    bad_url = client.post("/news", json={"title": "New", "url": "ftp://x", "source": "manual"})
    assert bad_url.status_code == 422
    empty = client.post("/news", json={"title": "", "url": "https://x.example", "source": "m"})
    assert empty.status_code == 422
    missing = client.post("/news", json={"url": "https://x.example"})
    assert missing.status_code == 422
