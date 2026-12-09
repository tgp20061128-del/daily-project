from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import app

pytestmark = pytest.mark.skipif(not Path("data/source_clf.pkl").exists(), reason="model not trained")


def test_predict_source():
    c = TestClient(app)
    r = c.post("/api/v1/predict/source", json={"text": "New open-source LLM released on the Hub"})
    assert r.status_code == 200
    body = r.json()
    assert body["source"] in {"Hugging Face", "OpenAI", "Google DeepMind", "MIT Technology Review"}
    assert 0 < body["confidence"] <= 1
    assert c.post("/api/v1/predict/source", json={"text": ""}).status_code == 422
