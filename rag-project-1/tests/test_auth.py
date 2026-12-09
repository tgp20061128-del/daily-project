import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api import app
from app.auth import RateLimiter, create_token


@pytest.fixture(autouse=True)
def secret(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "test-secret-for-unit-tests-only")


def test_me_requires_valid_token():
    c = TestClient(app)
    assert c.get("/me").status_code == 401
    assert c.get("/me", headers={"Authorization": "Bearer garbage"}).status_code == 401
    token = create_token("tianguangpu")
    r = c.get("/me", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200 and r.json() == {"user": "tianguangpu"}


def test_expired_token_rejected():
    c = TestClient(app)
    token = create_token("x", expires_minutes=-1)
    assert c.get("/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_rate_limiter_sliding_window():
    limiter = RateLimiter(limit=3, window=60)
    for t in (0.0, 1.0, 2.0):
        limiter.check("ip", now=t)
    with pytest.raises(HTTPException) as exc:
        limiter.check("ip", now=3.0)
    assert exc.value.status_code == 429
    limiter.check("ip", now=61.0)  # 窗口滑过后恢复
    limiter.check("other-ip", now=3.0)  # 按 key 隔离
