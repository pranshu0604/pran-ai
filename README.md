PRAN AI microservice
=====================

This folder contains a minimal FastAPI microservice scaffold intended to host LangChain-style logic
and forward requests to your NVIDIA model when you have it available.

Highlights
- FastAPI app with `/v1/health` and `/v1/completions` endpoints
- Pluggable `MODEL_ENDPOINT` (set in `.env`) — if unset, the service returns a mock response
- Streaming support (SSE-style) via `stream` flag (mock stream for local dev)
- Dockerfile (CPU) and `Dockerfile.gpu` template for GPU builds
- Basic tests using pytest

Quick start (dev):

```bash
cd ai
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/v1/health
```

When you have a serving endpoint ready, set `MODEL_ENDPOINT` in `.env` to point to it.
Then the microservice will forward simple JSON requests {"prompt":"..."} to that endpoint.

To change calling semantics (gRPC/Triton), implement the call in `app/llm.py`.
