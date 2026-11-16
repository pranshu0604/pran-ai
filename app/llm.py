from typing import AsyncIterator

from openai import AsyncOpenAI

from .config import provider_settings


class LLMClient:
    def __init__(self):
        api_key, base_url, self.model = provider_settings()
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=45, max_retries=0)

    async def generate_completion(self, prompt: str, max_tokens: int) -> str:
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
        )
        text = response.choices[0].message.content
        if not text:
            raise ValueError("Provider returned an empty completion")
        return text

    async def stream_completion(self, prompt: str, max_tokens: int) -> AsyncIterator[str]:
        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            stream=True,
        )
        async with stream:
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
