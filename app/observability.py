"""Request ids, a body-size guard and one structured JSON log line per request.

Every log line is a JSON object on stderr. The per-request access line carries: request id,
method, endpoint, status, latency in ms, model, token counts when the provider reported them
and an outcome (ok, rejected, provider_error, invalid_output, truncated, timeout,
client_disconnected, error). Never logged: request bodies, tweet text, bearer tokens, API keys.
"""
import json
import logging
import re
import sys
import time
import uuid
from contextvars import ContextVar

log = logging.getLogger("pran.access")
request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
_ID_OK = re.compile(r"[A-Za-z0-9._-]{1,64}")

# Sized for the largest legal payload (see models.py) with JSON escaping overhead.
MAX_BODY_BYTES = 4 * 1024 * 1024


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "level": record.levelname.lower(),
            "logger": record.name,
            "request_id": request_id_var.get(),
            "message": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        return json.dumps(entry)


def configure_logging() -> None:
    logger = logging.getLogger("pran")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(logging.INFO)


async def _too_large(send) -> None:
    body = json.dumps({"detail": "Request body too large"}).encode()
    await send({"type": "http.response.start", "status": 413,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


class RequestContextMiddleware:
    """Pure ASGI middleware (safe for streaming responses)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        headers = dict(scope["headers"])
        incoming = headers.get(b"x-request-id", b"").decode("latin-1")
        request_id = incoming if _ID_OK.fullmatch(incoming) else uuid.uuid4().hex
        request_id_var.set(request_id)
        state = scope.setdefault("state", {})
        state.update(request_id=request_id, outcome=None, model=None, usage=None)
        started = time.perf_counter()
        status = {"code": 0}

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
                message.setdefault("headers", []).append((b"x-request-id", request_id.encode()))
            await send(message)

        outcome = None
        try:
            declared = headers.get(b"content-length", b"0")
            if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
                outcome = "rejected"
                await _too_large(send_wrapper)
            else:
                await self.app(scope, receive, send_wrapper)
        except BaseException as error:
            outcome = "client_disconnected" if type(error).__name__ == "CancelledError" else "error"
            if outcome == "error" and not status["code"]:
                status["code"] = 500
            raise
        finally:
            usage = state.get("usage")
            log.info("request", extra={"fields": {
                "event": "request",
                "method": scope["method"],
                "endpoint": scope["path"],
                "status": status["code"],
                "latency_ms": round((time.perf_counter() - started) * 1000),
                "model": state.get("model"),
                "prompt_tokens": usage.prompt_tokens if usage else None,
                "completion_tokens": usage.completion_tokens if usage else None,
                "outcome": outcome or state.get("outcome") or ("ok" if status["code"] < 400 else "rejected"),
            }})
