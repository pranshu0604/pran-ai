"""
API routes for AI service endpoints.
Handles performance reports, content suggestions, and custom prompts.
"""
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any, Literal
from .config import require_service_token
from .langchain_service import get_langchain_service
from .output_schemas import (
    TwitterPerformanceReport,
    TwitterContentSuggestions,
    ReplySuggestion,
    CustomPromptResponse,
)
import json
import logging

log = logging.getLogger("uvicorn.error")
router = APIRouter(prefix="/v1", tags=["AI"], dependencies=[Depends(require_service_token)])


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


class ReplySuggestionRequest(BaseModel):
    """Request for tweet reply suggestion"""
    tweet_context: str = Field(description="The tweet to reply to")
    user_profile: Dict[str, Any] = Field(
        description="User profile data (username, bio, role)"
    )


class CustomPromptRequest(BaseModel):
    """Request for custom prompt response (paid feature)"""
    custom_prompt: str = Field(description="User's custom request")
    platform_type: Literal["X"]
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


def _sse(event_type: str, payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps({'type': event_type, **payload})}\n\n"


@router.post(
    "/reports/twitter/stream",
    summary="Generate Twitter Performance Report (streaming)"
)
async def stream_twitter_report(request: TwitterPerformanceRequest):
    """
    Same report as /reports/twitter, but streams raw tokens as Server-Sent Events
    while the model writes, then emits a final 'done' event with the parsed report.
    """
    service = get_langchain_service()

    async def event_stream():
        accumulated = ""
        try:
            async for token in service.stream_twitter_performance_report(
                user_data=request.user_data,
                posts_data=request.posts_data,
                target_tier=request.target_tier,
                previous_reports=request.previous_reports,
            ):
                accumulated += token
                yield _sse("token", {"content": token})

            report = service.parse_twitter_report(accumulated)
            yield _sse("done", {"report": report.model_dump()})
        except Exception as e:
            log.warning("Error streaming Twitter report: %s", type(e).__name__)
            yield _sse("error", {"message": "AI provider request failed"})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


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
    summary="Generate Twitter Content Suggestions (streaming)"
)
async def stream_twitter_suggestions(request: TwitterSuggestionsRequest):
    """
    Same suggestions as /suggestions/twitter, but streams raw tokens as Server-Sent
    Events while the model writes, then emits a final 'done' event with the parsed result.
    """
    service = get_langchain_service()

    async def event_stream():
        accumulated = ""
        try:
            async for token in service.stream_twitter_content_suggestions(
                user_data=request.user_data,
                target_tier=request.target_tier,
                based_on_report=request.based_on_report,
                custom_prompt=request.custom_prompt,
                previous_suggestions=request.previous_suggestions,
            ):
                accumulated += token
                yield _sse("token", {"content": token})

            suggestions = service.parse_twitter_suggestions(accumulated)
            yield _sse("done", {"suggestions": suggestions.model_dump()})
        except Exception as e:
            log.warning("Error streaming Twitter suggestions: %s", type(e).__name__)
            yield _sse("error", {"message": "AI provider request failed"})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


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
