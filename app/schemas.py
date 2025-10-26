from pydantic import BaseModel
from typing import Optional


class CompletionRequest(BaseModel):
    prompt: str
    max_tokens: Optional[int] = 256
    stream: Optional[bool] = False


class CompletionResponse(BaseModel):
    text: str
