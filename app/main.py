from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from .llm import LLMClient
from .schemas import CompletionRequest, CompletionResponse
from .routes import router as ai_router
import os
from dotenv import load_dotenv
import logging

load_dotenv()

# Configure logging
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
log = logging.getLogger("ai.main")

app = FastAPI(
    title="ORM AI Service",
    description="AI-powered performance reports and content suggestions for X/Twitter and GitHub",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this based on your Next.js app URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include AI routes
app.include_router(ai_router)

# Legacy LLM client for basic completions
llm = LLMClient()


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "ORM AI Service",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "health": "/v1/health",
            "twitter_reports": "/v1/reports/twitter",
            "github_reports": "/v1/reports/github",
            "twitter_suggestions": "/v1/suggestions/twitter",
            "github_suggestions": "/v1/suggestions/github",
            "reply_suggestions": "/v1/suggestions/reply",
            "custom_prompts": "/v1/custom-prompt",
        }
    }


@app.get("/v1/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "ok",
        "service": "ORM AI Service",
        "version": "1.0.0"
    }


# Legacy completion endpoint (kept for backward compatibility)
@app.post("/v1/completions", response_model=CompletionResponse)
async def completions(req: CompletionRequest):
    """Synchronous completion endpoint. If `stream==true` the endpoint returns
    a streaming response (text/event-stream) with incremental chunks.
    """
    if req.stream:
        async def streamer():
            async for chunk in llm.stream_completion(req.prompt, max_tokens=req.max_tokens):
                yield chunk

        return StreamingResponse(streamer(), media_type="text/event-stream")

    try:
        text = await llm.generate_completion(req.prompt, max_tokens=req.max_tokens)
        return CompletionResponse(text=text)
    except Exception as e:
        log.error(f"Error in completion: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
