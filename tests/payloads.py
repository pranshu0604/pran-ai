"""Request bodies shaped exactly like the ones the Next.js app builds.

Copied from the frontend repo (lib/ai-client.ts and app/api/**/route.ts). `JSON.stringify`
drops keys whose value is `undefined`, so optional fields are simply absent below, and the
frontend's `?? undefined` / `|| ''` conventions are reproduced.
"""
import json

SAVED_REPORT = json.dumps({
    "metrics": {"total_tweets": 3, "avg_likes": 4.0, "avg_retweets": 1.0, "avg_replies": 0.33,
                "engagement_rate": 3.2, "follower_count": 1200, "following_count": 300},
    "sentiment": {"overall_sentiment": "positive", "sentiment_score": 0.4, "top_keywords": ["python", "api"]},
    "relevance_score": 70, "overall_score": 64, "strengths": ["Consistent shipping"],
    "areas_for_improvement": ["Ask more questions"], "summary": "Solid base.",
})
SAVED_SUGGESTION = json.dumps({
    "bio_suggestion": None, "tweet_suggestions": [{"content": "hi", "hashtags": [], "best_time_to_post": "9am"}],
    "suggested_posting_volume": "3/week", "accounts_to_follow": [], "engagement_strategy": "Reply more",
})

# app/api/reports/twitter/route.ts and .../stream/route.ts
REPORT = {
    "user_data": {"username": "demo_user", "bio": "Building in public", "followers": 1200, "following": 300},
    "posts_data": [
        {"content": "Shipped v2 today", "likes": 12, "retweets": 3, "replies": 1, "views": 900,
         "isPinned": True, "isRetweet": False, "isQuote": False, "hasMedia": True},
        {"content": "", "likes": 0, "retweets": 0, "replies": 0},  # no views / flags: undefined in JS
        {"content": "RT @someone: nice", "likes": 2, "retweets": 0, "replies": 0, "views": 150, "isRetweet": True},
    ],
    "target_tier": "INTERMEDIATE",
    "previous_reports": [SAVED_REPORT, SAVED_REPORT],
}
REPORT_MINIMAL = {  # new connection: no bio, no posts, previous_reports undefined
    "user_data": {"username": "Unknown", "bio": "", "followers": 0, "following": 0},
    "posts_data": [], "target_tier": "BEGINNER",
}

# app/api/suggestions/twitter/route.ts and .../stream/route.ts
SUGGESTIONS = {
    "user_data": {"username": "demo_user", "bio": "Building in public", "role_aspiration": "Staff engineer"},
    "target_tier": "ADVANCED",
    "based_on_report": SAVED_REPORT,
    "custom_prompt": "Focus on developer tooling threads",
    "previous_suggestions": [SAVED_SUGGESTION],
}
SUGGESTIONS_MINIMAL = {  # no report, no custom prompt, no history
    "user_data": {"username": "demo_user", "bio": "", "role_aspiration": ""},
    "target_tier": "BEGINNER", "previous_suggestions": [],
}

# app/api/suggestions/reply/route.ts
REPLY = {
    "tweet_context": "Anyone have tips for writing better commit messages?",
    "user_profile": {"username": "demo_user", "bio": "Building in public", "role": "Backend engineer"},
}

# app/actions/onboardingActions.ts (welcome greeting)
CUSTOM = {
    "custom_prompt": 'Write a single warm, energetic, 2-sentence welcome message. Their role is "Dev" and '
                     'their goal is "ship more". Speak directly to them. No preamble, just the message.',
    "platform_type": "X",
    "user_context": {"username": "Pranshu Pandey", "role_aspiration": "ship more"},
}

# Same shapes with JSON nulls where the frontend might serialise them.
REPORT_NULLS = {
    "user_data": {"username": None, "bio": None, "followers": None, "following": None},
    "posts_data": [{"content": None, "likes": None, "retweets": None, "replies": None, "views": None,
                    "isPinned": None, "isRetweet": None, "isQuote": None, "hasMedia": None}],
    "target_tier": "EXPERT", "previous_reports": None,
}

ENDPOINTS = {
    "/v1/reports/twitter": REPORT,
    "/v1/reports/twitter/stream": REPORT,
    "/v1/suggestions/twitter": SUGGESTIONS,
    "/v1/suggestions/twitter/stream": SUGGESTIONS,
    "/v1/suggestions/reply": REPLY,
    "/v1/custom-prompt": CUSTOM,
}
STREAM_ENDPOINTS = [path for path in ENDPOINTS if path.endswith("/stream")]


def sse_events(response):
    """Parse an SSE body the way the Next.js stream routes do: split on blank line, `data: ` + JSON."""
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = []
    for part in response.text.split("\n\n"):
        if part.startswith("data: "):
            events.append(json.loads(part[6:]))
    return events
