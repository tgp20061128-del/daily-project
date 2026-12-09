import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.api import app
from app.db import get_session, list_news_db, make_engine, upsert_news

ITEM = {"title": "T", "url": "https://x.example/1", "source": "arxiv", "published": "2026-12-08", "summary": "s"}


@pytest.fixture()
def session(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path}/t.db")
    with sessionmaker(bind=engine)() as s:
        yield s


def test_upsert_dedupes_by_url(session):
    a = upsert_news(session, ITEM)
    b = upsert_news(session, ITEM)
    assert a.id == b.id
    assert len(list_news_db(session)) == 1


def test_db_endpoints(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path}/api.db")
    Maker = sessionmaker(bind=engine)

    def override():
        with Maker() as s:
            yield s

    app.dependency_overrides[get_session] = override
    try:
        c = TestClient(app)
        assert c.post("/db/news", json=ITEM).status_code == 201
        assert c.post("/db/news", json=ITEM).status_code == 201  # dedupe, no crash
        body = c.get("/db/news").json()
        assert body["total"] == 1 and body["items"][0]["title"] == "T"
        assert c.get("/db/news", params={"source": "openai"}).json()["total"] == 0
    finally:
        app.dependency_overrides.clear()


def test_v1_import_flow(tmp_path, monkeypatch):
    import json as _json
    from app.api import get_news_store, NewsStore
    monkeypatch.setenv("JWT_SECRET", "test-secret-for-unit-tests-only")
    from app.auth import create_token
    jsonl = tmp_path / "news.jsonl"
    jsonl.write_text("\n".join(_json.dumps({"title": f"T{i}", "url": f"https://x.example/{i}", "source": "s"}) for i in range(3)))
    engine = make_engine(f"sqlite:///{tmp_path}/v1.db")
    Maker = sessionmaker(bind=engine)
    def override():
        with Maker() as s:
            yield s
    app.dependency_overrides[get_session] = override
    app.dependency_overrides[get_news_store] = lambda: NewsStore(str(jsonl))
    try:
        c = TestClient(app)
        assert c.post("/api/v1/news/import").status_code == 401  # 未登录拦下
        h = {"Authorization": f"Bearer {create_token('u')}"}
        assert c.post("/api/v1/news/import", headers=h).json() == {"imported": 3, "skipped": 0}
        assert c.post("/api/v1/news/import", headers=h).json() == {"imported": 0, "skipped": 3}
        assert c.get("/api/v1/news").json()["total"] == 3
    finally:
        app.dependency_overrides.clear()
