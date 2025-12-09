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


# GitHub Performance Report Schemas
class GitHubMetrics(BaseModel):
    """Metrics for GitHub performance analysis"""
    total_commits: int = Field(description="Total commits in analysis period")
    total_prs: int = Field(description="Total pull requests")
    total_issues: int = Field(description="Total issues created/participated in")
    total_stars: int = Field(description="Total stars across repositories")
    total_forks: int = Field(description="Total forks across repositories")
    follower_count: int = Field(description="Current follower count")
    following_count: int = Field(description="Current following count")
    active_repos: int = Field(description="Number of active repositories")
    contribution_streak: int = Field(description="Current contribution streak in days")


class GitHubPerformanceReport(BaseModel):
    """Complete performance report for GitHub"""
    metrics: GitHubMetrics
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
    top_languages: List[str] = Field(
        description="Top programming languages used"
    )
    activity_pattern: str = Field(
        description="Description of contribution activity pattern"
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


class GitHubBioSuggestion(BaseModel):
    """Bio suggestion for GitHub"""
    suggested_bio: str = Field(
        description="Suggested GitHub bio"
    )
    reasoning: str = Field(
        description="Explanation for why this bio would be effective"
    )


class CommitSuggestion(BaseModel):
    """Commit best practices suggestion"""
    focus_area: str = Field(
        description="Area of improvement for commits"
    )
    specific_suggestion: str = Field(
        description="Specific actionable suggestion"
    )
    example: str = Field(
        description="Example commit message or practice"
    )


class PRSuggestion(BaseModel):
    """Pull request suggestion"""
    focus_area: str = Field(
        description="Area of improvement for PRs"
    )
    specific_suggestion: str = Field(
        description="Specific actionable suggestion"
    )
    example: str = Field(
        description="Example PR title or description"
    )


class IssueSuggestion(BaseModel):
    """Issue participation suggestion"""
    suggestion_type: Literal["create", "participate", "organize"] = Field(
        description="Type of issue suggestion"
    )
    specific_suggestion: str = Field(
        description="Specific actionable suggestion"
    )
    impact: str = Field(
        description="Expected impact of following this suggestion"
    )


class GitHubContentSuggestions(BaseModel):
    """Content suggestions for GitHub"""
    bio_suggestion: Optional[GitHubBioSuggestion] = None
    commit_suggestions: List[CommitSuggestion] = Field(
        description="Suggestions for improving commit practices"
    )
    pr_suggestions: List[PRSuggestion] = Field(
        description="Suggestions for pull requests"
    )
    issue_suggestions: List[IssueSuggestion] = Field(
        description="Suggestions for issue participation"
    )
    accounts_to_follow: List[str] = Field(
        description="Suggested developers to follow for growth"
    )
    recommended_projects: List[str] = Field(
        description="Types of projects to contribute to"
    )
    growth_strategy: str = Field(
        description="Overall strategy for GitHub growth"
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
