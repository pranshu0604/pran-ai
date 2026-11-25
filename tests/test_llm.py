"""Provider client behaviour against the scripted loopback provider."""
import asyncio

import pytest

from app import llm as llm_module
from app.llm import LLMClient, LLMError, strict_schema
from app.output_schemas import (
    CustomPromptDraft,
    ReplyDraft,
    ReportDraft,
    TwitterContentSuggestions,
)
from evals.stub_provider import Provider, strict_problems
from tests.conftest import AUTH
from tests.payloads import CUSTOM, REPLY, REPORT, SUGGESTIONS

BAD_GATEWAY = {"detail": "AI provider request failed"}


def report(client):
    return client.post("/v1/reports/twitter", json=REPORT, headers=AUTH)


@pytest.mark.parametrize("model", [ReportDraft, TwitterContentSuggestions, ReplyDraft, CustomPromptDraft])
def test_wire_schema_satisfies_strict_mode(model):
    assert strict_problems(strict_schema(model)) == []


def test_blocking_calls_use_strict_json_schema_and_a_token_budget(client):
    report(client)
    request = Provider.requests[0]
    assert request["response_format"]["type"] == "json_schema"
    assert request["response_format"]["json_schema"]["strict"] is True
    assert request["response_format"]["json_schema"]["name"] == "ReportDraft"
    assert request["reasoning_effort"] == "low"
    assert request["max_completion_tokens"] == 3000
    assert "max_tokens" not in request and "reasoning_format" not in request


@pytest.mark.parametrize("path,body,budget", [
    ("/v1/reports/twitter", REPORT, 3000), ("/v1/suggestions/twitter", SUGGESTIONS, 3500),
    ("/v1/suggestions/reply", REPLY, 1500), ("/v1/custom-prompt", CUSTOM, 3000),
])
def test_each_endpoint_has_its_own_budget(client, path, body, budget):
    client.post(path, json=body, headers=AUTH)
    assert Provider.requests[0]["max_completion_tokens"] == budget


def test_streaming_uses_json_object_not_json_schema(client):
    client.post("/v1/reports/twitter/stream", json=REPORT, headers=AUTH)
    request = Provider.requests[0]
    assert request["response_format"] == {"type": "json_object"}
    assert request["stream"] is True and request["max_completion_tokens"] == 3000


def test_bad_json_is_repaired_once(client):
    Provider.script[:] = ["bad_json"]
    assert report(client).status_code == 200
    assert len(Provider.requests) == 2
    repair = Provider.requests[1]["messages"]
    assert repair[-2] == {"role": "assistant", "content": "this is not json {"}
    assert "rejected" in repair[-1]["content"]


def test_schema_invalid_json_is_repaired_with_field_paths_only(client):
    Provider.script[:] = ["bad_schema"]
    assert report(client).status_code == 200
    assert "sentiment" in Provider.requests[1]["messages"][-1]["content"]


def test_bad_json_twice_is_502(client):
    Provider.script[:] = ["bad_json", "bad_json"]
    response = report(client)
    assert response.status_code == 502 and response.json() == BAD_GATEWAY
    assert len(Provider.requests) == 2  # exactly one repair, no loop


def test_provider_json_validate_failed_goes_through_repair(client):
    Provider.script[:] = ["validate_failed"]
    assert report(client).status_code == 200
    assert len(Provider.requests) == 2


def test_429_then_success(client):
    Provider.script[:] = ["429"]
    assert report(client).status_code == 200
    assert len(Provider.requests) == 2


def test_500_twice_is_502_with_two_attempts(client):
    Provider.script[:] = ["500", "500"]
    response = report(client)
    assert response.status_code == 502 and response.json() == BAD_GATEWAY
    assert len(Provider.requests) == 2


def test_long_retry_after_is_not_waited_for(client):
    Provider.script[:] = ["429_long"]
    assert report(client).status_code == 502
    assert len(Provider.requests) == 1


def test_plain_400_is_not_retried_and_changes_nothing(client):
    Provider.script[:] = ["400"]
    assert report(client).status_code == 502
    assert len(Provider.requests) == 1
    assert report(client).status_code == 200
    assert Provider.requests[-1]["response_format"]["type"] == "json_schema"
    assert "reasoning_effort" in Provider.requests[-1]


def test_json_schema_rejection_falls_back_to_json_object_and_is_remembered(client):
    Provider.script[:] = ["reject_schema"]
    assert report(client).status_code == 200
    assert [r["response_format"]["type"] for r in Provider.requests] == ["json_schema", "json_object"]
    assert report(client).status_code == 200
    assert Provider.requests[-1]["response_format"]["type"] == "json_object"  # no second probe


def test_reasoning_effort_rejection_drops_only_that_option(client):
    Provider.script[:] = ["reject_reasoning"]
    assert report(client).status_code == 200
    assert "reasoning_effort" in Provider.requests[0] and "reasoning_effort" not in Provider.requests[1]
    assert Provider.requests[1]["response_format"]["type"] == "json_schema"


def test_truncated_completion_is_502_without_a_pointless_repair(client):
    Provider.script[:] = ["length"]
    assert report(client).status_code == 502
    assert len(Provider.requests) == 1


def test_stream_truncation_is_an_error_without_repair(client):
    Provider.script[:] = ["length"]
    response = client.post("/v1/reports/twitter/stream", json=REPORT, headers=AUTH)
    assert '"type": "error"' in response.text and '"type": "done"' not in response.text
    assert len(Provider.requests) == 1


def test_overall_time_budget(client, monkeypatch):
    async def slow(*args, **kwargs):
        await asyncio.sleep(5)

    monkeypatch.setattr(LLMClient, "_chat", slow)
    monkeypatch.setattr(llm_module, "TOTAL_BUDGET_SECONDS", 0.05)
    response = report(client)
    assert response.status_code == 502 and response.json() == BAD_GATEWAY


def test_llm_errors_never_carry_prompt_or_output_text(client):
    body = {**REPORT, "posts_data": [{"content": "CANARY-IN-TWEET"}]}
    Provider.script[:] = ["bad_json", "bad_json"]
    response = client.post("/v1/reports/twitter", json=body, headers=AUTH)
    assert "CANARY-IN-TWEET" not in response.text and "not json" not in response.text


def test_llm_error_kind_is_set():
    assert LLMError("x").kind == "provider_error"
    assert LLMError("x", kind="timeout").kind == "timeout"
