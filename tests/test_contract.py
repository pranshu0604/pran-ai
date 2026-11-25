"""The Next.js client's exact payload shapes against every endpoint (backward-compatibility guard)."""
import pytest

from app import service
from app.models import TwitterPerformanceRequest
from evals.stub_provider import Provider
from tests.conftest import AUTH
from tests.payloads import (
    CUSTOM,
    ENDPOINTS,
    REPLY,
    REPORT,
    REPORT_MINIMAL,
    REPORT_NULLS,
    STREAM_ENDPOINTS,
    SUGGESTIONS,
    SUGGESTIONS_MINIMAL,
    sse_events,
)

REPORT_KEYS = {"metrics", "sentiment", "relevance_score", "overall_score", "strengths",
               "areas_for_improvement", "summary"}
METRIC_KEYS = {"total_tweets", "avg_likes", "avg_retweets", "avg_replies", "engagement_rate",
               "follower_count", "following_count"}
SUGGESTION_KEYS = {"bio_suggestion", "tweet_suggestions", "suggested_posting_volume", "accounts_to_follow",
                   "engagement_strategy"}


def post(client, path, body):
    return client.post(path, json=body, headers=AUTH)


def test_health_and_title(client):
    body = client.get("/v1/health").json()
    assert body["status"] == "ok"
    assert client.get("/openapi.json").json()["info"]["title"] == "P.R.A.N. AI Service"


def test_completions_endpoint_removed(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert "/v1/completions" not in paths
    assert post(client, "/v1/completions", {"prompt": "x"}).status_code == 404


def test_exact_route_set(client):
    paths = set(client.get("/openapi.json").json()["paths"])
    assert paths == {"/", "/v1/health", *ENDPOINTS}


@pytest.mark.parametrize("path", ENDPOINTS)
def test_endpoints_require_the_bearer_token(client, path):
    for headers in ({"Authorization": "Bearer wrong-token"}, {}, {"Authorization": "Basic abc"}):
        response = client.post(path, headers=headers, json=ENDPOINTS[path])
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"
        assert "wrong-token" not in response.text
    assert Provider.requests == []


def test_report_shape_and_deterministic_metrics(client):
    data = post(client, "/v1/reports/twitter", REPORT).json()
    assert set(data) == REPORT_KEYS
    assert set(data["metrics"]) == METRIC_KEYS
    assert data["metrics"] == {
        "total_tweets": 3, "avg_likes": 4.67, "avg_retweets": 1.0, "avg_replies": 0.33,
        "engagement_rate": 1.71,  # (16 + 2) / (900 + 150) * 100: only posts that report views
        "follower_count": 1200, "following_count": 300,
    }
    assert set(data["sentiment"]) == {"overall_sentiment", "sentiment_score", "top_keywords"}
    assert data["overall_score"] == 73


def test_suggestions_shape(client):
    data = post(client, "/v1/suggestions/twitter", SUGGESTIONS).json()
    assert set(data) == SUGGESTION_KEYS
    assert set(data["tweet_suggestions"][0]) == {"content", "hashtags", "best_time_to_post"}


def test_reply_shape_echoes_clipped_context(client):
    data = post(client, "/v1/suggestions/reply", REPLY).json()
    assert data == {
        "original_tweet_context": REPLY["tweet_context"],
        "suggested_reply": "Nice point, thanks for sharing.",
        "reasoning": "Adds a brief acknowledgement.",
    }
    long_tweet = {**REPLY, "tweet_context": "a" * 1500}
    assert len(post(client, "/v1/suggestions/reply", long_tweet).json()["original_tweet_context"]) == 200


def test_custom_prompt_shape(client):
    data = post(client, "/v1/custom-prompt", CUSTOM).json()
    assert set(data) == {"response", "context_used", "confidence_score"}
    assert data["context_used"] == []
    with_history = {**CUSTOM, "previous_reports": ["a", "b"], "previous_suggestions": ["c"]}
    assert post(client, "/v1/custom-prompt", with_history).json()["context_used"] == [
        "2 previous report(s)", "1 previous suggestion(s)"]


@pytest.mark.parametrize("path", STREAM_ENDPOINTS)
def test_stream_events_match_what_the_frontend_parses(client, path):
    done_key = "report" if "reports" in path else "suggestions"
    events = sse_events(post(client, path, ENDPOINTS[path]))
    assert events[0]["type"] == "token" and isinstance(events[0]["content"], str)
    assert all(e["type"] == "token" and set(e) == {"type", "content"} for e in events[:-1])
    assert events[-1]["type"] == "done" and set(events[-1]) == {"type", done_key}
    assert set(events[-1][done_key]) == (REPORT_KEYS if done_key == "report" else SUGGESTION_KEYS)


@pytest.mark.parametrize("path,body", [
    ("/v1/reports/twitter", REPORT_MINIMAL),
    ("/v1/reports/twitter", REPORT_NULLS),
    ("/v1/suggestions/twitter", SUGGESTIONS_MINIMAL),
    ("/v1/reports/twitter/stream", REPORT_NULLS),
])
def test_sparse_and_null_payloads_are_accepted(client, path, body):
    assert post(client, path, body).status_code == 200


def test_null_and_missing_fields_become_defaults():
    req = TwitterPerformanceRequest.model_validate(REPORT_NULLS)
    assert req.user_data.username == "Unknown" and req.user_data.followers == 0
    assert req.posts_data[0].content == "" and req.posts_data[0].views is None
    assert req.previous_reports is None


def test_unknown_fields_are_ignored(client):
    body = {**REPORT, "user_data": {**REPORT["user_data"], "avatar": "x"}, "extra_top_level": 1}
    assert post(client, "/v1/reports/twitter", body).status_code == 200


def test_role_or_role_aspiration_reach_the_prompt(client):
    post(client, "/v1/suggestions/reply", REPLY)  # profile.role
    post(client, "/v1/suggestions/twitter", SUGGESTIONS)  # profile.role_aspiration
    users = [r["messages"][1]["content"] for r in Provider.requests]
    assert "Backend engineer" in users[0] and "Staff engineer" in users[1]


def test_only_handles_present_in_input_survive(client):
    assert post(client, "/v1/suggestions/twitter", SUGGESTIONS).json()["accounts_to_follow"] == []
    body = {**SUGGESTIONS, "custom_prompt": "I admire @made_up_handle and @someone_else"}
    assert post(client, "/v1/suggestions/twitter", body).json()["accounts_to_follow"] == ["@made_up_handle"]


@pytest.mark.parametrize("candidates,source,own,expected", [
    (["@Alice", "alice", "@bob"], "follow @alice", "", ["@Alice"]),   # case-insensitive, de-duplicated
    (["@me"], "I am @me", "me", []),                                  # never the account itself
    (["@a_very_long_handle_over_15"], "@a_very_long_handle_over_15", "", []),
    (["@bad handle"], "@bad", "", []),
    (["@real"], "email me@real.com", "", []),                         # not a mention
])
def test_filter_handles(candidates, source, own, expected):
    assert service.filter_handles(candidates, source, own) == expected
