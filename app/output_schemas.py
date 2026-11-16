"""
Structured output schemas for AI-generated content using LangChain.
These schemas ensure consistent, validated outputs from the LLM.
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from enum import Enum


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
    sentiment_score: float = Field(
        description="Sentiment score from -1 (very negative) to 1 (very positive)"
    )
    top_keywords: List[str] = Field(
        description="Top keywords identified in content"
    )


class TwitterPerformanceReport(BaseModel):
    """Complete performance report for X/Twitter"""
    metrics: TwitterMetrics
    sentiment: SentimentAnalysis
    relevance_score: int = Field(
        ge=0, le=100,
        description="Relevance score based on target tier (0-100)"
    )
    overall_score: int = Field(
        ge=0, le=100,
        description="Overall performance score relative to target tier (0-100)"
    )
    strengths: List[str] = Field(
        description="Key strengths identified in the profile"
    )
    areas_for_improvement: List[str] = Field(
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
    hashtags: List[str] = Field(
        description="Suggested hashtags to include"
    )
    best_time_to_post: str = Field(
        description="Recommended posting time"
    )


class TwitterContentSuggestions(BaseModel):
    """Content suggestions for X/Twitter"""
    bio_suggestion: Optional[TwitterBioSuggestion] = None
    tweet_suggestions: List[TweetSuggestion] = Field(
        description="List of suggested tweets"
    )
    suggested_posting_volume: str = Field(
        description="Recommended posting frequency"
    )
    accounts_to_follow: List[str] = Field(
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
    context_used: List[str] = Field(
        description="List of previous reports/suggestions used for context"
    )
    confidence_score: float = Field(
        ge=0, le=1,
        description="Confidence in the response (0-1)"
    )
