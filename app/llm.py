"""Provider client: structured output, bounded retries, one repair, streaming.

Request modes (Groq docs: console.groq.com/docs/structured-outputs and
/docs/model/openai/gpt-oss-20b):

* Non-streaming calls send ``response_format`` = ``json_schema`` with ``strict: true``
  (constrained decoding; every property required, ``additionalProperties: false``).
* Structured outputs do not support streaming, so streaming calls use ``json_object``
  and the result is validated with Pydantic once the stream ends.
* Either way an invalid result gets exactly one repair round-trip, then a clean failure.
* ``reasoning_effort`` is sent for GPT-OSS ("low"). ``reasoning_format`` is not supported by
  gpt-oss and is never sent. ``include_reasoning`` is deliberately not sent either: reasoning
  tokens still count against ``max_completion_tokens`` whether or not they are returned, so
  it would only trim the payload and would be one more unverified parameter.
* The token limit parameter is ``max_completion_tokens`` with a per-endpoint budget.
  Because reasoning shares that budget, a reply that stops with ``finish_reason == "length"``
  and no usable JSON is reported as a truncation (``LLMError.kind == "truncated"``)
  instead of being repaired with the same, too-small budget.

Failure handling, all bounded:

* 429/5xx/timeouts/connection errors: ``TRANSIENT_ATTEMPTS`` (2) attempts in total with
  exponential backoff; a ``Retry-After`` longer than ``MAX_RETRY_AFTER_SECONDS`` is not waited for.
* Other 4xx are never retried. A 400 that names ``response_format``/``json_schema`` or
  ``reasoning_effort`` switches that option off (and the client remembers it for the life of
  the process, since the provider said it does not support it). Any other 400 fails at once
  and does not change process state.
* The whole non-streaming call, repair included, is limited to ``TOTAL_BUDGET_SECONDS``.

Error messages raised here never contain prompt or response text.
"""
import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field, replace
from typing import Any, TypeVar

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError

from .config import provider_settings

log = logging.getLogger("pran.llm")

T = TypeVar("T", bound=BaseModel)

REQUEST_TIMEOUT_SECONDS = 30.0
TOTAL_BUDGET_SECONDS = 75.0  # the Next.js caller gives up after 90 s
TRANSIENT_ATTEMPTS = 2
BACKOFF_SECONDS = 0.75
MAX_RETRY_AFTER_SECONDS = 5.0
REASONING_EFFORT = "low"
TEMPERATURE = 0.3
TRANSIENT = (RateLimitError, InternalServerError, APITimeoutError, APIConnectionError)

# Per-endpoint completion budgets. Reasoning tokens share this budget, so each is generous
# relative to the JSON actually produced.
MAX_TOKENS = {"report": 3000, "suggestions": 3500, "reply": 1500, "custom": 3000}


class LLMError(Exception):
    """Clean failure. ``kind`` feeds the access log; the message never contains user text."""

    def __init__(self, message: str, kind: str = "provider_error") -> None:
        super().__init__(message)
        self.kind = kind


class _OutputRejected(Exception):
    """The provider itself refused to return the model's invalid JSON (HTTP 400 json_validate_failed)."""


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0

    def add(self, raw: Any) -> None:
        self.calls += 1
        for name in ("prompt_tokens", "completion_tokens"):
            value = raw.get(name) if isinstance(raw, dict) else getattr(raw, name, None)
            setattr(self, name, getattr(self, name) + int(value or 0))

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class StreamRun:
    usage: Usage = field(default_factory=Usage)
    result: BaseModel | None = None


@dataclass
class Capabilities:
    json_schema: bool = True
    reasoning_effort: bool = True


_STRIP = {"title", "default", "maxLength", "minLength", "minimum", "maximum", "maxItems", "minItems"}


def strict_schema(model: type[BaseModel]) -> dict:
    """JSON schema in the shape Groq strict mode requires: every property required,
    additionalProperties false. Numeric/length bounds are dropped from the wire schema
    (not relied on in strict mode) and enforced by Pydantic after decoding."""

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(item) for item in node]
        if not isinstance(node, dict):
            return node
        out = {key: walk(value) for key, value in node.items() if key not in _STRIP and key != "properties"}
        if "properties" in node:
            # Property *names* may collide with keywords such as "title"; only their schemas are walked.
            out["properties"] = {name: walk(schema) for name, schema in node["properties"].items()}
            out["required"] = list(out["properties"])
            out["additionalProperties"] = False
        return out

    return walk(model.model_json_schema())


def _error_summary(error: ValidationError) -> str:
    # Field paths and messages only: never the submitted values.
    return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'root'}: {e['msg']}" for e in error.errors()[:8])


def _chunk_usage(chunk: Any) -> Any:
    usage = getattr(chunk, "usage", None)
    if usage:
        return usage
    groq = (getattr(chunk, "model_extra", None) or {}).get("x_groq")
    return groq.get("usage") if isinstance(groq, dict) else None


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def parse_model(text: str, model: type[T]) -> T:
    cleaned = _FENCE.sub("", text.strip())
    return model.model_validate(json.loads(cleaned))


def _retry_delay(error: Exception, attempt: int) -> float | None:
    """Seconds to wait before the next attempt, or None when waiting is pointless."""
    delay = BACKOFF_SECONDS * 2 ** (attempt - 1)
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    try:
        retry_after = float(headers.get("retry-after"))
    except (TypeError, ValueError):
        return delay
    if retry_after > MAX_RETRY_AFTER_SECONDS:
        return None
    return max(delay, retry_after)


def _rejected_option(message: str, caps: Capabilities, stream: bool) -> str | None:
    """Which option the provider says it cannot handle, judged from the 400 message."""
    text = message.lower()
    if caps.json_schema and not stream and ("response_format" in text or "json_schema" in text or "schema" in text):
        return "json_schema"
    if caps.reasoning_effort and "reasoning" in text:
        return "reasoning_effort"
    return None


class LLMClient:
    def __init__(self) -> None:
        api_key, base_url, self.model = provider_settings()
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=REQUEST_TIMEOUT_SECONDS, max_retries=0)
        self.caps = Capabilities()

    # -- request plumbing -------------------------------------------------
    def _kwargs(self, messages: list, max_tokens: int, schema_model: type[BaseModel], stream: bool,
                caps: Capabilities) -> dict:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens": max_tokens,
            "temperature": TEMPERATURE,
        }
        if caps.json_schema and not stream:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema_model.__name__, "strict": True, "schema": strict_schema(schema_model)},
            }
        else:
            kwargs["response_format"] = {"type": "json_object"}
        if caps.reasoning_effort:
            kwargs["reasoning_effort"] = REASONING_EFFORT
        if stream:
            kwargs["stream"] = True
        return kwargs

    async def _chat(self, messages: list, max_tokens: int, schema_model: type[BaseModel], stream: bool = False):
        caps = replace(self.caps)  # this request's view; the shared copy changes only on a named rejection
        attempt = 0
        while True:
            try:
                return await self.client.chat.completions.create(
                    **self._kwargs(messages, max_tokens, schema_model, stream, caps)
                )
            except BadRequestError as error:
                if getattr(error, "code", None) == "json_validate_failed":
                    raise _OutputRejected from error
                option = _rejected_option(str(getattr(error, "message", "")), caps, stream)
                if option is None:
                    raise LLMError("provider rejected the request (400)") from error
                log.warning("provider rejected %s; switching it off", option)
                setattr(caps, option, False)
                setattr(self.caps, option, False)
            except TRANSIENT as error:
                attempt += 1
                delay = _retry_delay(error, attempt) if attempt < TRANSIENT_ATTEMPTS else None
                if delay is None:
                    raise LLMError(f"provider unavailable ({type(error).__name__})") from error
                await asyncio.sleep(delay)
            except APIStatusError as error:  # other 4xx (auth, not found, ...): never retried
                raise LLMError(f"provider returned {error.status_code}") from error

    async def _once(
        self, messages: list, max_tokens: int, schema_model: type[BaseModel], usage: Usage
    ) -> tuple[str, str | None]:
        try:
            response = await self._chat(messages, max_tokens, schema_model)
        except _OutputRejected:
            usage.add(None)
            return "", None
        usage.add(getattr(response, "usage", None))
        choice = response.choices[0] if response.choices else None
        if choice is None:
            return "", None
        return choice.message.content or "", choice.finish_reason

    # -- public API ---------------------------------------------------------
    async def complete_json(self, messages: list, schema_model: type[T], max_tokens: int) -> tuple[T, Usage]:
        usage = Usage()
        try:
            async with asyncio.timeout(TOTAL_BUDGET_SECONDS):
                text, finish = await self._once(messages, max_tokens, schema_model, usage)
                try:
                    return parse_model(text, schema_model), usage
                except (ValueError, ValidationError) as error:
                    _raise_if_truncated(finish)
                    result = await self._repair(messages, text, error, schema_model, max_tokens, usage)
                    return result, usage
        except TimeoutError as error:
            raise LLMError("provider call exceeded the time budget", kind="timeout") from error

    async def _repair(self, messages: list, bad_text: str, error: Exception, schema_model: type[T],
                      max_tokens: int, usage: Usage) -> T:
        problem = _error_summary(error) if isinstance(error, ValidationError) else "the reply was not valid JSON"
        log.info("repairing invalid model output (%s)", type(error).__name__)
        repair = messages + [
            {"role": "assistant", "content": bad_text[:6000] or "(empty reply)"},
            {"role": "user", "content": f"Your previous reply was rejected ({problem}). "
                                        "Reply again with only the corrected JSON object."},
        ]
        text, finish = await self._once(repair, max_tokens, schema_model, usage)
        try:
            return parse_model(text, schema_model)
        except (ValueError, ValidationError) as second:
            _raise_if_truncated(finish)
            raise LLMError("model output failed validation after one repair", kind="invalid_output") from second

    async def stream_json(
        self, messages: list, schema_model: type[T], max_tokens: int, run: StreamRun
    ) -> AsyncIterator[str]:
        """Yield raw text pieces; when the stream ends validate (with one repair) into run.result.

        A failure after the first piece cannot be retried (the caller already has partial text),
        so it surfaces as LLMError and the route turns it into an SSE ``error`` event.
        """
        try:
            stream = await self._chat(messages, max_tokens, schema_model, stream=True)
        except _OutputRejected as error:  # not expected before any output, but keep it clean
            raise LLMError("provider rejected the request (400)") from error
        text, finish, last_usage = "", None, None
        try:
            async with stream:
                async for chunk in stream:
                    last_usage = _chunk_usage(chunk) or last_usage
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    finish = choice.finish_reason or finish
                    if choice.delta.content:
                        text += choice.delta.content
                        yield choice.delta.content
        except Exception as error:  # provider error event, dropped connection, read timeout
            raise LLMError(f"stream interrupted ({type(error).__name__})") from error
        run.usage.add(last_usage)
        try:
            run.result = parse_model(text, schema_model)
        except (ValueError, ValidationError) as error:
            _raise_if_truncated(finish)
            run.result = await self._repair(messages, text, error, schema_model, max_tokens, run.usage)

    async def close(self) -> None:
        await self.client.close()


def _raise_if_truncated(finish_reason: str | None) -> None:
    if finish_reason == "length":
        raise LLMError("completion hit max_completion_tokens before finishing the JSON", kind="truncated")
