"""Response schemas (the public HTTP contract) and the model-facing subsets.

Fields that can be computed deterministically (metrics, follower counts, the quoted
tweet context, the list of context sources) are NOT requested from the model; the
``*Draft`` classes below are what the model is asked to produce.
"""
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, Field


def _clamped(low: float, high: float, as_int: bool = False) -> BeforeValidator:
    """Bring out-of-range numbers back into range instead of failing the whole request.

    Strict decoding does not enforce numeric bounds (they are not sent on the wire), so a
    model that answers 105 for a 0-100 score is corrected here rather than repaired.
    """

    def convert(value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return value
        value = min(high, max(low, value))
        return round(value) if as_int else float(value)

    return BeforeValidator(convert)


Score = Annotated[int, _clamped(0, 100, as_int=True)]
UnitInterval = Annotated[float, _clamped(0, 1)]
SignedUnit = Annotated[float, _clamped(-1, 1)]


# X/Twitter Performance Report Schemas
class TwitterMetrics(BaseModel):
    """Metrics for Twitter performance analysis"""
    total_tweets: int = Field(description="Total number of tweets in analysis period")
    avg_likes: float = Field(description="Average likes per tweet")
    avg_retweets: float = Field(description="Average retweets per tweet")
    avg_replies: float = Field(description="Average replies per tweet")
    engagement_rate: float = Field(description="Overall engagement rate percentage")
    follower_count: int = Field(description="Current follower count")
    following_count: int = Field(description="Current following count")


class SentimentAnalysis(BaseModel):
    """Sentiment analysis of content"""
    overall_sentiment: Literal["positive", "neutral", "negative"] = Field(
        description="Overall sentiment classification"
    )
    sentiment_score: SignedUnit = Field(
        description="Sentiment score from -1 (very negative) to 1 (very positive)"
    )
    top_keywords: list[str] = Field(
        description="Top keywords identified in content"
    )


class TwitterPerformanceReport(BaseModel):
    """Complete performance report for X/Twitter"""
    metrics: TwitterMetrics
    sentiment: SentimentAnalysis
    relevance_score: Score = Field(
        ge=0, le=100,
        description="Relevance score based on target tier (0-100)"
    )
    overall_score: Score = Field(
        ge=0, le=100,
        description="Overall performance score relative to target tier (0-100)"
    )
    strengths: list[str] = Field(
        description="Key strengths identified in the profile"
    )
    areas_for_improvement: list[str] = Field(
        description="Areas that need improvement"
    )
    summary: str = Field(
        description="Brief summary of the performance analysis"
    )


# Content Suggestion Schemas
class TwitterBioSuggestion(BaseModel):
    """Bio suggestion for Twitter"""
    suggested_bio: str = Field(
        max_length=160,
        description="Suggested Twitter bio (max 160 chars)"
    )
    reasoning: str = Field(
        description="Explanation for why this bio would be effective"
    )


class TweetSuggestion(BaseModel):
    """Individual tweet suggestion"""
    content: str = Field(
        max_length=280,
        description="Tweet content (max 280 chars)"
    )
    hashtags: list[str] = Field(
        description="Suggested hashtags to include"
    )
    best_time_to_post: str = Field(
        description="Recommended posting time"
    )


class TwitterContentSuggestions(BaseModel):
    """Content suggestions for X/Twitter"""
    bio_suggestion: TwitterBioSuggestion | None = None
    tweet_suggestions: list[TweetSuggestion] = Field(
        description="List of suggested tweets"
    )
    suggested_posting_volume: str = Field(
        description="Recommended posting frequency"
    )
    accounts_to_follow: list[str] = Field(
        description="Suggested accounts to follow for growth"
    )
    engagement_strategy: str = Field(
        description="Strategy for increasing engagement"
    )


class ReplySuggestion(BaseModel):
    """Suggested reply to a specific tweet"""
    original_tweet_context: str = Field(
        description="Context of the tweet being replied to"
    )
    suggested_reply: str = Field(
        max_length=280,
        description="Suggested reply content"
    )
    reasoning: str = Field(
        description="Why this reply would be effective"
    )


# Custom Prompt Response (for paid users)
class CustomPromptResponse(BaseModel):
    """Response to a custom user prompt"""
    response: str = Field(
        description="AI-generated response to custom prompt"
    )
    context_used: list[str] = Field(
        description="List of previous reports/suggestions used for context"
    )
    confidence_score: UnitInterval = Field(
        ge=0, le=1,
        description="Confidence in the response (0-1)"
    )


# ---- Model-facing drafts (qualitative parts only) ----
class ReportDraft(BaseModel):
    sentiment: SentimentAnalysis
    relevance_score: Score = Field(description="Relevance to the target tier (0-100)")
    overall_score: Score = Field(description="Overall performance vs the target tier (0-100)")
    strengths: list[str] = Field(description="3-5 concise strengths grounded in the data")
    areas_for_improvement: list[str] = Field(description="3-5 concise, actionable improvements")
    summary: str = Field(description="2-4 sentence summary of the analysis")


class ReplyDraft(BaseModel):
    suggested_reply: str = Field(max_length=280, description="Reply text, at most 280 characters")
    reasoning: str = Field(description="Why this reply works")


class CustomPromptDraft(BaseModel):
    response: str = Field(description="Answer to the user's request")
    confidence_score: UnitInterval = Field(description="Self-assessed confidence (0-1)")
