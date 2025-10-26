from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from .llm import LLMClient
from .schemas import CompletionRequest, CompletionResponse
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="PRAN AI Service")

llm = LLMClient()


@app.get("/v1/health")
async def health():
    return {"status": "ok"}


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
        raise HTTPException(status_code=500, detail=str(e))
