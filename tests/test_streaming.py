"""Server-Sent Events behaviour for the two streaming endpoints."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from app import routes, service
from app.llm import LLMClient
from app.models import TwitterPerformanceRequest
from evals.stub_provider import Provider
from tests.conftest import AUTH
from tests.payloads import REPORT, STREAM_ENDPOINTS, SUGGESTIONS, sse_events

ERROR_EVENT = {"type": "error", "message": "AI provider request failed"}


@pytest.mark.parametrize("path", STREAM_ENDPOINTS)
def test_sse_responses_are_not_cached_or_buffered(client, path):
    response = client.post(path, json={"/v1/reports/twitter/stream": REPORT}.get(path, SUGGESTIONS), headers=AUTH)
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-accel-buffering"] == "no"
    assert response.headers["content-type"].startswith("text/event-stream")


def test_token_events_reassemble_into_the_model_json(client):
    events = sse_events(client.post("/v1/reports/twitter/stream", json=REPORT, headers=AUTH))
    streamed = "".join(e["content"] for e in events if e["type"] == "token")
    assert json.loads(streamed)["overall_score"] == 73
    assert events[-1]["report"]["overall_score"] == 73
    assert events[-1]["report"]["metrics"]["total_tweets"] == 3


def test_cut_stream_ends_with_an_sse_error_event(client):
    Provider.script[:] = ["cut_stream"]
    response = client.post("/v1/reports/twitter/stream", json=REPORT, headers=AUTH)
    events = sse_events(response)
    assert events[0]["type"] == "token"
    assert events[-1] == ERROR_EVENT
    assert [e["type"] for e in events].count("error") == 1 and "done" not in [e["type"] for e in events]
    assert response.headers["cache-control"] == "no-store"


def test_failure_before_any_output_is_an_sse_error_not_an_http_error(client):
    Provider.script[:] = ["500", "500"]
    assert sse_events(client.post("/v1/reports/twitter/stream", json=REPORT, headers=AUTH)) == [ERROR_EVENT]


def test_stream_429_is_retried_before_streaming_starts(client):
    Provider.script[:] = ["429"]
    events = sse_events(client.post("/v1/suggestions/twitter/stream", json=SUGGESTIONS, headers=AUTH))
    assert events[-1]["type"] == "done" and len(Provider.requests) == 2


def test_stream_bad_json_is_repaired_then_done(client):
    Provider.script[:] = ["bad_json"]
    events = sse_events(client.post("/v1/reports/twitter/stream", json=REPORT, headers=AUTH))
    assert events[-1]["type"] == "done" and len(Provider.requests) == 2
    assert Provider.requests[1].get("stream") is None  # the repair is a plain call


def test_stream_bad_json_twice_is_an_error_event(client):
    Provider.script[:] = ["bad_json", "bad_json"]
    assert sse_events(client.post("/v1/reports/twitter/stream", json=REPORT, headers=AUTH))[-1] == ERROR_EVENT


def test_client_disconnect_mid_stream_is_handled_cleanly(settings):
    """Closing the generator after the first token (what Starlette does when the client goes away)
    must not raise, must record the outcome, and must not emit an error event."""
    request_model = TwitterPerformanceRequest.model_validate(REPORT)

    async def scenario():
        llm = LLMClient()
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(llm=llm)), state=SimpleNamespace())
        try:
            job = service.report_job(request_model)
            response = routes._stream(request, job, "report")
            events = response.body_iterator
            first = await events.__anext__()
            await events.aclose()
            return first, request.state
        finally:
            await llm.close()

    first, state = asyncio.run(scenario())
    assert json.loads(first[6:])["type"] == "token"
    assert state.outcome == "client_disconnected"


def test_outcome_is_ok_after_a_full_stream(settings):
    request_model = TwitterPerformanceRequest.model_validate(REPORT)

    async def scenario():
        llm = LLMClient()
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(llm=llm)), state=SimpleNamespace())
        try:
            response = routes._stream(request, service.report_job(request_model), "report")
            chunks = [c async for c in response.body_iterator]
            return chunks, request.state
        finally:
            await llm.close()

    chunks, state = asyncio.run(scenario())
    assert json.loads(chunks[-1][6:])["type"] == "done"
    assert state.outcome == "ok" and state.usage.prompt_tokens == 100
