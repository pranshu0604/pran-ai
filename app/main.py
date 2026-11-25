from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .config import provider_settings, service_token
from .llm import LLMClient
from .observability import RequestContextMiddleware, configure_logging
from .routes import router as ai_router

load_dotenv()
configure_logging()

TITLE = "P.R.A.N. AI Service"
VERSION = "2.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    service_token()
    provider_settings()
    app.state.llm = LLMClient()
    try:
        yield
    finally:
        await app.state.llm.close()


app = FastAPI(title=TITLE, version=VERSION, lifespan=lifespan)
app.add_middleware(RequestContextMiddleware)
app.include_router(ai_router)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    """422 listing field paths and messages only; submitted values are never echoed."""
    detail = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse({"detail": detail}, status_code=422)


@app.get("/")
async def root():
    return {"service": TITLE, "version": VERSION, "status": "running"}


@app.get("/v1/health")
async def health():
    return {"status": "ok", "service": TITLE, "version": VERSION}
