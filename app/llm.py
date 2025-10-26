import os
import asyncio
import logging
from typing import AsyncIterator

# logging
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")
logging.basicConfig(level=LOG_LEVEL)
log = logging.getLogger("ai.llm")

# Try to import the OpenAI-compatible client (used by NVIDIA integrate endpoint)
try:
    from openai import OpenAI as OpenAIClient
except Exception:
    OpenAIClient = None


class LLMClient:
    """Simple LLM client that uses OpenAI-compatible client if configured.
    If not configured, returns a mocked response for local development.
    """
    def __init__(self):
        # OPENAI_COMPAT_BASE_URL: base URL for OpenAI-compatible client (e.g. NVIDIA integrate)
        self.api_key = os.environ.get("MODEL_API_KEY")
        self.openai_base = os.environ.get("OPENAI_COMPAT_BASE_URL")
        self.openai_model = os.environ.get("MODEL_NAME")

        if OpenAIClient and self.openai_base and self.openai_model:
            # Instantiate OpenAI-compatible client
            try:
                self.openai = OpenAIClient(base_url=self.openai_base, api_key=self.api_key)
                log.info("Configured OpenAI-compatible client (base=%s model=%s)", self.openai_base, self.openai_model)
            except Exception as e:
                self.openai = None
                log.exception("Failed to initialize OpenAI-compatible client: %s", e)
        else:
            self.openai = None
            log.info("OpenAI-compatible client not configured; will use mock responses")

    async def generate_completion(self, prompt: str, max_tokens: int = 256) -> str:
        # Use OpenAI-compatible client if configured
        if self.openai:
            log.info("generate_completion: using OpenAI-compatible client (model=%s)", self.openai_model)
            # Use the OpenAI client to create a chat completion
            resp = self.openai.chat.completions.create(
                model=self.openai_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.0,
                stream=False,
            )
            log.debug("generate_completion: openai response type=%s", type(resp))
            # The client returns a ChatCompletion object
            try:
                txt = resp.choices[0].message.content
                log.debug("generate_completion: openai returned text length=%d", len(txt))
                return txt
            except Exception as e:
                log.exception("Failed to extract content from OpenAI response: %s", e)
                return str(resp)

        # OpenAI client not configured -> mock response
        await asyncio.sleep(0.02)
        mock = f"[MOCK RESPONSE] Echo: {prompt[:200]}"
        log.debug("generate_completion: returning mock response (len=%d)", len(mock))
        return mock

    async def stream_completion(self, prompt: str, max_tokens: int = 256) -> AsyncIterator[str]:
        """Stream chunks. If OpenAI client not configured, yields mock chunks."""
        # If configured to use OpenAI-compatible streaming (NVIDIA integrate style), use that
        if self.openai:
            log.info("stream_completion: streaming via OpenAI-compatible client (model=%s)", self.openai_model)
            # The OpenAI client uses a blocking iterator for stream; run it in a thread
            def blocking_iter():
                completion = self.openai.chat.completions.create(
                    model=self.openai_model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=0.6,
                    top_p=0.95,
                    stream=True,
                )
                for chunk in completion:
                    # Each chunk may contain choices[0].delta.content
                    try:
                        content = chunk.choices[0].delta.content
                    except Exception:
                        content = None
                    log.debug("stream_completion: openai chunk content=%s", (content[:80] + '...') if content and len(content) > 80 else content)
                    yield content

            # Use asyncio.to_thread to iterate blocking generator without blocking event loop
            gen = blocking_iter()

            for piece in await asyncio.to_thread(lambda: list(gen)):
                if piece:
                    log.debug("stream_completion: yielding piece from openai stream len=%d", len(piece))
                    yield piece
            return

        # OpenAI client not configured -> mock chunks
        for chunk in ["[MOCK STREAM START]\n", f"Echoing: {prompt[:120]}\n", "[MOCK STREAM END]\n"]:
            await asyncio.sleep(0.02)
            log.debug("stream_completion: yielding mock chunk: %s", chunk.strip())
            yield chunk