import asyncio
import os
import sys
import pytest
from fastapi.testclient import TestClient

sys.path.append(os.path.dirname(os.path.dirname(__file__)) + "/app")

from app.main import app


@pytest.mark.asyncio
async def test_health():
    client = TestClient(app)
    r = client.get("/v1/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_completion_openai():
    payload = {"prompt": "hello world", "max_tokens": 10, "stream": False}
    client = TestClient(app)
    r = client.post("/v1/completions", json=payload)
    assert r.status_code == 200
    data = r.json()
    # Since OpenAI client is configured, it should return real response, not mock
    assert "text" in data
    assert isinstance(data["text"], str)
    assert len(data["text"]) > 0
