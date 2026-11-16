"""
API routes for AI service endpoints.
Handles performance reports, content suggestions, and custom prompts.
"""
import json
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any, Literal
from .config import require_service_token
from .langchain_service import get_langchain_service
from .output_schemas import (
    TwitterPerformanceReport,
    GitHubPerformanceReport,
    TwitterContentSuggestions,
    GitHubContentSuggestions,
    ReplySuggestion,
    CustomPromptResponse,
)
import logging

log = logging.getLogger("uvicorn.error")
router = APIRouter(prefix="/v1", tags=["AI"], dependencies=[Depends(require_service_token)])


def sse(event: Dict[str, Any]) -> str:
    return f"data: {json.dumps(event)}\n\n"


# Request Models
class TwitterPerformanceRequest(BaseModel):
    """Request for Twitter performance report"""
    user_data: Dict[str, Any] = Field(
        description="User profile data (username, bio, followers, following)"
    )
    posts_data: List[Dict[str, Any]] = Field(
        description="Recent posts with metrics (content, likes, retweets, replies)"
    )
    target_tier: Literal["BEGINNER", "INTERMEDIATE", "ADVANCED", "EXPERT"]
    previous_reports: Optional[List[str]] = Field(
        default=None,
        description="Previous reports for context"
    )


class GitHubPerformanceRequest(BaseModel):
    """Request for GitHub performance report"""
    user_data: Dict[str, Any] = Field(
        description="User profile data (username, bio, followers, following, stats)"
    )
    repos_data: List[Dict[str, Any]] = Field(
        description="Repository data (name, description, stars, language)"
    )
    target_tier: Literal["BEGINNER", "INTERMEDIATE", "ADVANCED", "EXPERT"]
    previous_reports: Optional[List[str]] = Field(
        default=None,
        description="Previous reports for context"
    )


class TwitterSuggestionsRequest(BaseModel):
    """Request for Twitter content suggestions"""
    user_data: Dict[str, Any] = Field(
        description="User profile data (username, bio, role_aspiration)"
    )
    target_tier: Literal["BEGINNER", "INTERMEDIATE", "ADVANCED", "EXPERT"]
    based_on_report: Optional[str] = Field(
        default=None,
        description="Performance report to base suggestions on"
    )
    custom_prompt: Optional[str] = Field(
        default=None,
        description="Custom user prompt (paid feature)"
    )
    previous_suggestions: Optional[List[str]] = Field(
        default=None,
        description="Previous suggestions for context"
    )


class GitHubSuggestionsRequest(BaseModel):
    """Request for GitHub content suggestions"""
    user_data: Dict[str, Any] = Field(
        description="User profile data (username, bio, role_aspiration)"
    )
    target_tier: Literal["BEGINNER", "INTERMEDIATE", "ADVANCED", "EXPERT"]
    based_on_report: Optional[str] = Field(
        default=None,
        description="Performance report to base suggestions on"
    )
    custom_prompt: Optional[str] = Field(
        default=None,
        description="Custom user prompt (paid feature)"
    )
    previous_suggestions: Optional[List[str]] = Field(
        default=None,
        description="Previous suggestions for context"
    )


class ReplySuggestionRequest(BaseModel):
    """Request for tweet reply suggestion"""
    tweet_context: str = Field(description="The tweet to reply to")
    user_profile: Dict[str, Any] = Field(
        description="User profile data (username, bio, role)"
    )


class CustomPromptRequest(BaseModel):
    """Request for custom prompt response (paid feature)"""
    custom_prompt: str = Field(description="User's custom request")
    platform_type: Literal["X", "GITHUB"]
    user_context: Dict[str, Any] = Field(
        description="User context (username, role_aspiration, etc.)"
    )
    previous_reports: Optional[List[str]] = Field(
        default=None,
        description="Previous reports for context"
    )
    previous_suggestions: Optional[List[str]] = Field(
        default=None,
        description="Previous suggestions for context"
    )


# Routes
@router.post(
    "/reports/twitter",
    response_model=TwitterPerformanceReport,
    status_code=status.HTTP_200_OK,
    summary="Generate Twitter Performance Report"
)
async def generate_twitter_report(request: TwitterPerformanceRequest):
    """
    Generate a comprehensive performance report for a Twitter/X account.

    The report includes:
    - Detailed metrics analysis
    - Sentiment analysis of content
    - Relevance and overall scores based on target tier
    - Strengths and areas for improvement
    - Actionable insights
    """
    try:
        service = get_langchain_service()
        result = await service.generate_twitter_performance_report(
            user_data=request.user_data,
            posts_data=request.posts_data,
            target_tier=request.target_tier,
            previous_reports=request.previous_reports,
        )
        return result
    except Exception as e:
        log.warning("Error generating Twitter report: %s", type(e).__name__)
        raise HTTPException(502, "AI provider request failed") from None


@router.post(
    "/reports/twitter/stream",
    status_code=status.HTTP_200_OK,
    summary="Stream Twitter Performance Report"
)
async def stream_twitter_report(request: TwitterPerformanceRequest):
    """
    SSE wrapper for the dashboard's streaming report UI.

    The current LangChain report generator returns a validated structured object,
    so this endpoint streams status tokens while generating, then emits the final
    `done` event shape expected by the Next.js route.
    """
    async def event_stream():
        try:
            yield sse({"type": "token", "content": "Analyzing profile and recent posts...\n"})
            service = get_langchain_service()
            result = await service.generate_twitter_performance_report(
                user_data=request.user_data,
                posts_data=request.posts_data,
                target_tier=request.target_tier,
                previous_reports=request.previous_reports,
            )
            yield sse({"type": "done", "report": result.model_dump()})
        except Exception as e:
            log.warning("Error streaming Twitter report: %s", type(e).__name__)
            yield sse({"type": "error", "message": "AI provider request failed"})

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


@router.post(
    "/reports/github",
    response_model=GitHubPerformanceReport,
    status_code=status.HTTP_200_OK,
    summary="Generate GitHub Performance Report"
)
async def generate_github_report(request: GitHubPerformanceRequest):
    """
    Generate a comprehensive performance report for a GitHub account.

    The report includes:
    - Detailed metrics analysis (commits, PRs, issues, etc.)
    - Overall performance score based on target tier
    - Strengths and areas for improvement
    - Top programming languages
    - Activity patterns
    - Actionable insights
    """
    try:
        service = get_langchain_service()
        result = await service.generate_github_performance_report(
            user_data=request.user_data,
            repos_data=request.repos_data,
            target_tier=request.target_tier,
            previous_reports=request.previous_reports,
        )
        return result
    except Exception as e:
        log.warning("Error generating GitHub report: %s", type(e).__name__)
        raise HTTPException(502, "AI provider request failed") from None


@router.post(
    "/suggestions/twitter",
    response_model=TwitterContentSuggestions,
    status_code=status.HTTP_200_OK,
    summary="Generate Twitter Content Suggestions"
)
async def generate_twitter_suggestions(request: TwitterSuggestionsRequest):
    """
    Generate personalized content suggestions for Twitter/X.

    Includes:
    - Bio suggestions
    - Tweet ideas
    - Posting volume recommendations
    - Accounts to follow
    - Engagement strategies
    """
    try:
        service = get_langchain_service()
        result = await service.generate_twitter_content_suggestions(
            user_data=request.user_data,
            target_tier=request.target_tier,
            based_on_report=request.based_on_report,
            custom_prompt=request.custom_prompt,
            previous_suggestions=request.previous_suggestions,
        )
        return result
    except Exception as e:
        log.warning("Error generating Twitter suggestions: %s", type(e).__name__)
        raise HTTPException(502, "AI provider request failed") from None


@router.post(
    "/suggestions/twitter/stream",
    status_code=status.HTTP_200_OK,
    summary="Stream Twitter Content Suggestions"
)
async def stream_twitter_suggestions(request: TwitterSuggestionsRequest):
    """
    SSE wrapper for the dashboard's streaming suggestions UI.
    Emits the `done` event shape expected by the Next.js route.
    """
    async def event_stream():
        try:
            yield sse({"type": "token", "content": "Creating tailored content suggestions...\n"})
            service = get_langchain_service()
            result = await service.generate_twitter_content_suggestions(
                user_data=request.user_data,
                target_tier=request.target_tier,
                based_on_report=request.based_on_report,
                custom_prompt=request.custom_prompt,
                previous_suggestions=request.previous_suggestions,
            )
            yield sse({"type": "done", "suggestions": result.model_dump()})
        except Exception as e:
            log.warning("Error streaming Twitter suggestions: %s", type(e).__name__)
            yield sse({"type": "error", "message": "AI provider request failed"})

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


@router.post(
    "/suggestions/github",
    response_model=GitHubContentSuggestions,
    status_code=status.HTTP_200_OK,
    summary="Generate GitHub Content Suggestions"
)
async def generate_github_suggestions(request: GitHubSuggestionsRequest):
    """
    Generate personalized content suggestions for GitHub.

    Includes:
    - Bio suggestions
    - Commit best practices
    - PR suggestions
    - Issue participation ideas
    - Accounts to follow
    - Growth strategies
    """
    try:
        service = get_langchain_service()
        result = await service.generate_github_content_suggestions(
            user_data=request.user_data,
            target_tier=request.target_tier,
            based_on_report=request.based_on_report,
            custom_prompt=request.custom_prompt,
            previous_suggestions=request.previous_suggestions,
        )
        return result
    except Exception as e:
        log.warning("Error generating GitHub suggestions: %s", type(e).__name__)
        raise HTTPException(502, "AI provider request failed") from None


@router.post(
    "/suggestions/reply",
    response_model=ReplySuggestion,
    status_code=status.HTTP_200_OK,
    summary="Generate Tweet Reply Suggestion"
)
async def generate_reply_suggestion(request: ReplySuggestionRequest):
    """
    Generate a suggested reply to a specific tweet.

    Provides:
    - Contextual reply content
    - Reasoning for the suggestion
    """
    try:
        service = get_langchain_service()
        result = await service.generate_reply_suggestion(
            tweet_context=request.tweet_context,
            user_profile=request.user_profile,
        )
        return result
    except Exception as e:
        log.warning("Error generating reply suggestion: %s", type(e).__name__)
        raise HTTPException(502, "AI provider request failed") from None


@router.post(
    "/custom-prompt",
    response_model=CustomPromptResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate Custom Prompt Response (Paid Feature)"
)
async def generate_custom_response(request: CustomPromptRequest):
    """
    Generate a response to a custom user prompt (paid feature only).

    Provides:
    - Detailed response to custom request
    - Context-aware insights
    - Confidence score
    """
    try:
        service = get_langchain_service()
        result = await service.generate_custom_prompt_response(
            custom_prompt=request.custom_prompt,
            platform_type=request.platform_type,
            user_context=request.user_context,
            previous_reports=request.previous_reports,
            previous_suggestions=request.previous_suggestions,
        )
        return result
    except Exception as e:
        log.warning("Error generating custom response: %s", type(e).__name__)
        raise HTTPException(502, "AI provider request failed") from None
