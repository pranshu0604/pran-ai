import json
import threading
from http.server import ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from app import langchain_service
from app.main import app
from tests.provider_stub import FIXTURE_KEY, FIXTURE_MODEL, Provider

TOKEN = "local-tests-only-00000000000000000000"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
PROFILE = {"user_data": {"username": "portfolio"}, "target_tier": "BEGINNER"}
CONTRACTS = {
    "/v1/reports/github": (
        {**PROFILE, "repos_data": [{"name": "repo", "description": None, "language": None}]},
        "overall_score",
        73,
    ),
    "/v1/reports/twitter": ({**PROFILE, "posts_data": []}, "overall_score", 73),
    "/v1/suggestions/github": (PROFILE, "growth_strategy", "Write a quickstart"),
    "/v1/suggestions/twitter": (PROFILE, "engagement_strategy", "Share project progress"),
}
STREAMS = {
    "/v1/reports/twitter/stream": (CONTRACTS["/v1/reports/twitter"][0], "report", "overall_score", 73),
    "/v1/suggestions/twitter/stream": (PROFILE, "suggestions", "engagement_strategy", "Share project progress"),
}


@pytest.fixture(scope="module")
def provider_url():
    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        yield f"http://127.0.0.1:{server.server_port}/v1"
        server.shutdown()
        thread.join()


@pytest.fixture
def settings(monkeypatch, provider_url):
    for name, value in {
        "AI_SERVICE_TOKEN": TOKEN,
        "MODEL_API_KEY": FIXTURE_KEY,
        "MODEL_NAME": FIXTURE_MODEL,
        "OPENAI_COMPAT_BASE_URL": provider_url,
        "OPENAI_API_KEY": "must-not-be-used",
        "LANGSMITH_TRACING": "false",
        "LANGCHAIN_TRACING_V2": "false",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(langchain_service, "_langchain_service", None)


@pytest.fixture
def client(settings):
    with TestClient(app) as client:
        yield client


def events(response):
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_health(client):
    response = client.get("/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.parametrize("path", [
    *CONTRACTS, *STREAMS, "/v1/suggestions/reply", "/v1/custom-prompt", "/v1/completions",
])
def test_model_endpoints_require_service_token(client, path):
    response = client.post(path, headers={"Authorization": "Bearer wrong"}, json={})
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert client.post(path, json={}).status_code == 401


@pytest.mark.parametrize("path", CONTRACTS)
def test_json_contract(client, path):
    payload, key, expected = CONTRACTS[path]
    response = client.post(path, json=payload, headers=AUTH)
    assert response.status_code == 200, response.text
    assert response.json()[key] == expected


@pytest.mark.parametrize("path", STREAMS)
def test_twitter_stream_contract(client, path):
    payload, done_key, field, expected = STREAMS[path]
    messages = events(client.post(path, json=payload, headers=AUTH))
    assert [msg["type"] for msg in messages] == ["token", "done"]
    assert messages[-1][done_key][field] == expected


def test_completion_uses_provider_for_json_and_streaming(client):
    payload = {"prompt": "test", "max_tokens": 10}
    response = client.post("/v1/completions", json=payload, headers=AUTH)
    assert response.status_code == 200
    assert response.json() == {"text": "fixture completion"}
    stream = events(client.post("/v1/completions", json={**payload, "stream": True}, headers=AUTH))
    assert stream == [
        {"type": "token", "content": "fixture "},
        {"type": "token", "content": "completion"},
        {"type": "done"},
    ]


def test_upstream_error_is_redacted(client):
    response = client.post("/v1/completions", json={"prompt": "provider-failure"}, headers=AUTH)
    assert response.status_code == 502
    assert response.json() == {"detail": "AI provider request failed"}


@pytest.mark.parametrize("name", ["MODEL_API_KEY", "MODEL_NAME", "OPENAI_COMPAT_BASE_URL", "AI_SERVICE_TOKEN"])
def test_missing_settings_stop_startup(settings, monkeypatch, name):
    monkeypatch.delenv(name)
    with pytest.raises(RuntimeError, match=name):
        with TestClient(app):
            pytest.fail("misconfigured service started")
