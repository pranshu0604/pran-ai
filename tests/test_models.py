"""Request caps: each limit is enforced, rejected with a 422 that never echoes the input."""
import pytest

from app import models as m
from evals.stub_provider import Provider
from tests.conftest import AUTH
from tests.payloads import CUSTOM, REPLY, REPORT_MINIMAL, SUGGESTIONS_MINIMAL

MARK = "ZQXMARKER"


def big(limit, extra=1):
    """A string `extra` characters over `limit`, made of a recognisable marker."""
    return (MARK * (limit // len(MARK) + 2))[: limit + extra]


def report(**patch):
    return {**REPORT_MINIMAL, **patch}


def report_user(**user):
    return report(user_data={**REPORT_MINIMAL["user_data"], **user})


def suggestions(**patch):
    return {**SUGGESTIONS_MINIMAL, **patch}


R, S = "/v1/reports/twitter", "/v1/suggestions/twitter"
RS, SS = R + "/stream", S + "/stream"

# (id, path, builder(oversize_value), limit)
CASES = [
    ("post_content", R, lambda v: report(posts_data=[{"content": v}]), m.MAX_POST_CHARS),
    ("username", R, lambda v: report_user(username=v), m.MAX_USERNAME_CHARS),
    ("bio", R, lambda v: report_user(bio=v), m.MAX_BIO_CHARS),
    ("role_aspiration", S, lambda v: suggestions(user_data={"role_aspiration": v}), m.MAX_ROLE_CHARS),
    ("role", "/v1/suggestions/reply", lambda v: {**REPLY, "user_profile": {"role": v}}, m.MAX_ROLE_CHARS),
    ("previous_report_item", R, lambda v: report(previous_reports=[v]), m.MAX_CONTEXT_ITEM_CHARS),
    ("previous_suggestion_item", "/v1/custom-prompt", lambda v: {**CUSTOM, "previous_suggestions": [v]},
     m.MAX_CONTEXT_ITEM_CHARS),
    ("based_on_report", S, lambda v: suggestions(based_on_report=v), m.MAX_CONTEXT_ITEM_CHARS),
    ("suggestions_custom_prompt", S, lambda v: suggestions(custom_prompt=v), m.MAX_CUSTOM_PROMPT_CHARS),
    ("custom_prompt", "/v1/custom-prompt", lambda v: {**CUSTOM, "custom_prompt": v}, m.MAX_CUSTOM_PROMPT_CHARS),
    ("tweet_context", "/v1/suggestions/reply", lambda v: {**REPLY, "tweet_context": v}, m.MAX_TWEET_CONTEXT_CHARS),
    ("stream_post_content", RS, lambda v: report(posts_data=[{"content": v}]), m.MAX_POST_CHARS),
    ("stream_custom_prompt", SS, lambda v: suggestions(custom_prompt=v), m.MAX_CUSTOM_PROMPT_CHARS),
]


@pytest.mark.parametrize("name,path,build,limit", CASES, ids=[c[0] for c in CASES])
def test_field_over_cap_is_422_without_echo(client, name, path, build, limit):
    response = client.post(path, json=build(big(limit)), headers=AUTH)
    assert response.status_code == 422
    assert MARK not in response.text
    assert len(response.text) < 1000  # nothing close to the size of what was sent
    assert Provider.requests == []  # rejected before any model call


@pytest.mark.parametrize("name,path,build,limit", CASES[:11], ids=[c[0] for c in CASES[:11]])
def test_field_at_cap_is_accepted(client, name, path, build, limit):
    assert client.post(path, json=build(big(limit, extra=0)), headers=AUTH).status_code == 200


def test_error_body_has_only_location_message_type(client):
    response = client.post(R, json=report(posts_data=[{"content": big(m.MAX_POST_CHARS)}]), headers=AUTH)
    detail = response.json()["detail"]
    assert detail and all(set(item) == {"loc", "msg", "type"} for item in detail)
    assert detail[0]["loc"][-1] == "content"


def test_too_many_posts(client):
    response = client.post(R, json=report(posts_data=[{"content": "x"}] * (m.MAX_POSTS + 1)), headers=AUTH)
    assert response.status_code == 422
    assert client.post(R, json=report(posts_data=[{"content": "x"}] * m.MAX_POSTS), headers=AUTH).status_code == 200


@pytest.mark.parametrize("path,body_for", [
    (R, lambda items: report(previous_reports=items)),
    (S, lambda items: suggestions(previous_suggestions=items)),
    ("/v1/custom-prompt", lambda items: {**CUSTOM, "previous_reports": items}),
])
def test_too_many_context_items(client, path, body_for):
    too_many = ["old"] * (m.MAX_CONTEXT_ITEMS + 1)
    assert client.post(path, json=body_for(too_many), headers=AUTH).status_code == 422
    assert client.post(path, json=body_for(too_many[:-1]), headers=AUTH).status_code == 200


@pytest.mark.parametrize("value", [-1, m.MAX_COUNT + 1])
def test_counts_out_of_range(client, value):
    assert client.post(R, json=report_user(followers=value), headers=AUTH).status_code == 422
    assert client.post(R, json=report(posts_data=[{"content": "x", "likes": value}]), headers=AUTH).status_code == 422


def test_empty_required_text_and_bad_enums(client):
    assert client.post("/v1/suggestions/reply", json={**REPLY, "tweet_context": ""}, headers=AUTH).status_code == 422
    assert client.post("/v1/custom-prompt", json={**CUSTOM, "custom_prompt": ""}, headers=AUTH).status_code == 422
    assert client.post("/v1/custom-prompt", json={**CUSTOM, "platform_type": "LINKEDIN"}, headers=AUTH).status_code == 422
    assert client.post(R, json=report(target_tier="GOD"), headers=AUTH).status_code == 422
    assert Provider.requests == []


def test_body_over_size_guard_is_413_and_not_echoed(client):
    from app.observability import MAX_BODY_BYTES

    body = '{"custom_prompt": "' + MARK * (MAX_BODY_BYTES // len(MARK) + 1) + '"}'
    response = client.post("/v1/custom-prompt", content=body, headers={**AUTH, "Content-Type": "application/json"})
    assert response.status_code == 413
    assert MARK not in response.text


def test_largest_legal_payload_fits_under_the_body_guard():
    """MAX_BODY_BYTES must never reject something the models accept."""
    import json

    from app.observability import MAX_BODY_BYTES

    worst = report(
        posts_data=[{"content": '"' * m.MAX_POST_CHARS}] * m.MAX_POSTS,  # '"' doubles when JSON-escaped
        previous_reports=['"' * m.MAX_CONTEXT_ITEM_CHARS] * m.MAX_CONTEXT_ITEMS,
    )
    assert len(json.dumps(worst)) < MAX_BODY_BYTES
