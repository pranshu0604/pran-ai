import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from .config import provider_settings, require_service_token, service_token
from .llm import LLMClient
from .routes import router as ai_router, sse
from .schemas import CompletionRequest, CompletionResponse

load_dotenv()
log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    service_token()
    provider_settings()
    app.state.llm = LLMClient()
    try:
        yield
    finally:
        await app.state.llm.client.close()


app = FastAPI(title="ORM AI Service", version="1.0.0", lifespan=lifespan)
app.include_router(ai_router)


@app.get("/")
async def root():
    return {"service": app.title, "version": app.version, "status": "running"}


@app.get("/v1/health")
async def health():
    return {"status": "ok", "service": app.title, "version": app.version}


@app.post(
    "/v1/completions",
    response_model=CompletionResponse,
    dependencies=[Depends(require_service_token)],
)
async def completions(req: CompletionRequest, request: Request):
    llm = request.app.state.llm
    if req.stream:
        async def streamer():
            try:
                async for chunk in llm.stream_completion(req.prompt, req.max_tokens):
                    yield sse({"type": "token", "content": chunk})
                yield sse({"type": "done"})
            except Exception as error:
                log.warning("Completion stream failed: %s", type(error).__name__)
                yield sse({"type": "error", "message": "AI provider request failed"})

        return StreamingResponse(streamer(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})

    try:
        return CompletionResponse(text=await llm.generate_completion(req.prompt, req.max_tokens))
    except Exception as error:
        log.warning("Completion failed: %s", type(error).__name__)
        raise HTTPException(502, "AI provider request failed") from None
