"""Request ids and the one-line structured access log."""
import json
import re

import pytest

from app.observability import MAX_BODY_BYTES
from evals.stub_provider import FIXTURE_KEY, Provider
from tests.conftest import AUTH, TOKEN
from tests.payloads import REPORT


def access(log_lines):
    return [e for e in log_lines.refresh() if e.get("logger") == "pran.access"]


def test_incoming_request_id_is_echoed(client):
    assert client.get("/v1/health", headers={"X-Request-ID": "req-abc_1.2"}).headers["x-request-id"] == "req-abc_1.2"


@pytest.mark.parametrize("bad", ["bad id!", "x" * 65, "a\tb", "<script>", ""])
def test_unsafe_request_ids_are_replaced(client, bad):
    got = client.get("/v1/health", headers={"X-Request-ID": bad}).headers["x-request-id"]
    assert got != bad and re.fullmatch(r"[0-9a-f]{32}", got)


def test_request_id_is_generated_and_unique(client):
    ids = {client.get("/v1/health").headers["x-request-id"] for _ in range(3)}
    assert len(ids) == 3


def test_request_id_is_on_error_responses_too(client):
    assert client.post("/v1/reports/twitter", json={}, headers=AUTH).headers["x-request-id"]  # 422
    assert client.post("/v1/reports/twitter", json={}).headers["x-request-id"]  # 401


def test_one_access_line_per_request_with_expected_fields(client, log_lines):
    response = client.post("/v1/reports/twitter", json=REPORT, headers={**AUTH, "X-Request-ID": "trace-1"})
    assert response.status_code == 200
    (line,) = access(log_lines)
    assert line["request_id"] == "trace-1" and line["method"] == "POST"
    assert line["endpoint"] == "/v1/reports/twitter" and line["status"] == 200
    assert line["outcome"] == "ok" and line["model"] == "pran-fixture"
    assert line["prompt_tokens"] == 100 and line["completion_tokens"] == 50
    assert isinstance(line["latency_ms"], int) and line["latency_ms"] >= 0


def test_stream_access_line_has_tokens_and_ok(client, log_lines):
    client.post("/v1/reports/twitter/stream", json=REPORT, headers=AUTH)
    (line,) = access(log_lines)
    assert line["status"] == 200 and line["outcome"] == "ok" and line["prompt_tokens"] == 100


@pytest.mark.parametrize("script,kind", [(["500", "500"], "provider_error"), (["bad_json", "bad_json"], "invalid_output"),
                                         (["length"], "truncated")])
def test_failures_are_logged_with_an_outcome(client, log_lines, script, kind):
    Provider.script[:] = script
    assert client.post("/v1/reports/twitter", json=REPORT, headers=AUTH).status_code == 502
    (line,) = access(log_lines)
    assert line["status"] == 502 and line["outcome"] == kind


def test_stream_failure_is_logged_as_failure(client, log_lines):
    Provider.script[:] = ["cut_stream"]
    client.post("/v1/reports/twitter/stream", json=REPORT, headers=AUTH)
    (line,) = access(log_lines)
    assert line["outcome"] == "provider_error"


def test_auth_and_validation_failures_are_logged_as_rejected(client, log_lines):
    client.post("/v1/reports/twitter", json=REPORT)
    client.post("/v1/reports/twitter", json={}, headers=AUTH)
    assert [(e["status"], e["outcome"]) for e in access(log_lines)] == [(401, "rejected"), (422, "rejected")]


def test_oversized_body_is_logged_and_rejected(client, log_lines):
    big = '{"x": "' + "a" * MAX_BODY_BYTES + '"}'
    assert client.post("/v1/custom-prompt", content=big, headers={**AUTH, "Content-Type": "application/json"}
                       ).status_code == 413
    (line,) = access(log_lines)
    assert line["status"] == 413 and line["outcome"] == "rejected"


def test_no_secret_or_user_text_is_ever_logged(client, log_lines):
    tweet = "PRIVATE-TWEET-TEXT-98765"
    bio = "PRIVATE-BIO-TEXT-13579"
    body = {**REPORT, "user_data": {**REPORT["user_data"], "bio": bio},
            "posts_data": [{"content": tweet, "likes": 1}], "previous_reports": [tweet]}
    client.post("/v1/reports/twitter", json=body, headers=AUTH)
    client.post("/v1/reports/twitter/stream", json=body, headers=AUTH)
    for script in (["bad_json", "bad_json"], ["500", "500"], ["cut_stream"], ["length"]):
        Provider.script[:] = script
        client.post("/v1/reports/twitter", json=body, headers=AUTH)
        client.post("/v1/reports/twitter/stream", json=body, headers=AUTH)
    client.post("/v1/reports/twitter", json={**body, "posts_data": [{"content": tweet * 1000}]}, headers=AUTH)
    client.post("/v1/reports/twitter", json=body, headers={"Authorization": "Bearer wrong-secret-token"})
    assert log_lines.raw  # something was logged
    for secret in (tweet, bio, TOKEN, FIXTURE_KEY, "wrong-secret-token", "Bearer"):
        assert secret not in log_lines.raw, secret


def test_log_lines_are_json_objects(client, log_lines):
    client.get("/v1/health")
    for raw in log_lines.raw.splitlines():
        assert isinstance(json.loads(raw), dict)
