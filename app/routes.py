"""HTTP routes. Paths, request fields and response shapes are the contract used by the Next.js app.

Streaming endpoints send Server-Sent Events whose data lines are JSON objects:
``{"type": "token", "content": str}`` while the model writes, then exactly one of
``{"type": "done", "<report|suggestions>": {...}}`` or ``{"type": "error", "message": str}``.
"""
import json
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from . import service
from .config import require_service_token
from .llm import LLMClient, LLMError, StreamRun, Usage
from .models import (
    CustomPromptRequest,
    ReplySuggestionRequest,
    TwitterPerformanceRequest,
    TwitterSuggestionsRequest,
)
from .output_schemas import (
    CustomPromptResponse,
    ReplySuggestion,
    TwitterContentSuggestions,
    TwitterPerformanceReport,
)

log = logging.getLogger("pran.routes")
router = APIRouter(prefix="/v1", tags=["AI"], dependencies=[Depends(require_service_token)])

PROVIDER_FAILED = "AI provider request failed"
SSE_HEADERS = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"}


def _sse(event_type: str, payload: dict[str, Any]) -> str:
    return f"data: {json.dumps({'type': event_type, **payload})}\n\n"


def _note(request: Request, llm: LLMClient, usage: Usage | None, outcome: str) -> None:
    """Hand model/usage/outcome to the access-log middleware."""
    request.state.model = llm.model
    request.state.usage = usage
    request.state.outcome = outcome


def _failure_kind(error: Exception) -> str:
    return error.kind if isinstance(error, LLMError) else "error"


async def _run(request: Request, job: service.Job):
    llm: LLMClient = request.app.state.llm
    try:
        draft, usage = await llm.complete_json(job.messages, job.schema_model, job.max_tokens)
        result = job.finalize(draft)
    except Exception as error:  # every failure maps to one sanitized 502
        kind = _failure_kind(error)
        log.warning("%s failed: %s (%s)", job.endpoint, kind, type(error).__name__)
        _note(request, llm, None, kind)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, PROVIDER_FAILED) from None
    _note(request, llm, usage, "ok")
    return result


def _stream(request: Request, job: service.Job, done_key: str) -> StreamingResponse:
    llm: LLMClient = request.app.state.llm

    async def events():
        run = StreamRun()
        # Stays "client_disconnected" if the generator is cancelled or closed while the
        # stream is running (no `except` below sees CancelledError / GeneratorExit).
        outcome = "client_disconnected"
        try:
            async for piece in llm.stream_json(job.messages, job.schema_model, job.max_tokens, run):
                yield _sse("token", {"content": piece})
            final = job.finalize(run.result)
            outcome = "ok"
            yield _sse("done", {done_key: final.model_dump()})
        except Exception as error:
            outcome = _failure_kind(error)
            log.warning("%s stream failed: %s (%s)", job.endpoint, outcome, type(error).__name__)
            yield _sse("error", {"message": PROVIDER_FAILED})
        finally:
            _note(request, llm, run.usage, outcome)

    return StreamingResponse(events(), media_type="text/event-stream", headers=SSE_HEADERS)


@router.post("/reports/twitter", response_model=TwitterPerformanceReport, status_code=status.HTTP_200_OK,
             summary="Generate X performance report")
async def generate_twitter_report(body: TwitterPerformanceRequest, request: Request):
    """Metrics are computed deterministically; the model writes sentiment, scores and prose."""
    return await _run(request, service.report_job(body))


@router.post("/reports/twitter/stream", summary="Generate X performance report (SSE)")
async def stream_twitter_report(body: TwitterPerformanceRequest, request: Request):
    """Streams `token` events, then `done` with {report}; or `error`."""
    return _stream(request, service.report_job(body), "report")


@router.post("/suggestions/twitter", response_model=TwitterContentSuggestions, status_code=status.HTTP_200_OK,
             summary="Generate X content suggestions")
async def generate_twitter_suggestions(body: TwitterSuggestionsRequest, request: Request):
    return await _run(request, service.suggestions_job(body))


@router.post("/suggestions/twitter/stream", summary="Generate X content suggestions (SSE)")
async def stream_twitter_suggestions(body: TwitterSuggestionsRequest, request: Request):
    """Streams `token` events, then `done` with {suggestions}; or `error`."""
    return _stream(request, service.suggestions_job(body), "suggestions")


@router.post("/suggestions/reply", response_model=ReplySuggestion, status_code=status.HTTP_200_OK,
             summary="Generate a reply suggestion")
async def generate_reply_suggestion(body: ReplySuggestionRequest, request: Request):
    return await _run(request, service.reply_job(body))


@router.post("/custom-prompt", response_model=CustomPromptResponse, status_code=status.HTTP_200_OK,
             summary="Answer a custom growth question")
async def generate_custom_response(body: CustomPromptRequest, request: Request):
    return await _run(request, service.custom_job(body))
