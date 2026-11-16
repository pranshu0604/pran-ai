# P.R.A.N. AI service

FastAPI provides GitHub and X performance reports, content suggestions, and text completions to the Next.js application. LangChain prompts an OpenAI-compatible provider for JSON and validates structured results with Pydantic.

Use Python 3.12. Copy [.env.example](.env.example) to `.env`, set the personal provider credentials and a shared `AI_SERVICE_TOKEN` (generate with `openssl rand -hex 32`), and run:

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The app requires `MODEL_API_KEY`, `OPENAI_COMPAT_BASE_URL`, `MODEL_NAME`, and the shared token at startup. An ambient `OPENAI_API_KEY` is ignored. Invalid provider credentials or invalid model output return a sanitized 502 (or an SSE error). Health checks only local process readiness and do not consume model quota.

- Public: `GET /v1/health` returns JSON with `status: "ok"`.
- All POST endpoints require `Authorization: Bearer <AI_SERVICE_TOKEN>`.
- JSON: `/v1/reports/{github,twitter}`, `/v1/suggestions/{github,twitter,reply}`, `/v1/custom-prompt`, `/v1/completions`.
- SSE: `/v1/reports/twitter/stream` and `/v1/suggestions/twitter/stream` send a progress token and a final `done` event with a `report` or `suggestions` object. For `/v1/completions` with `stream: true`, the backend emits `token` events followed by `done`. A failed stream ends with an `error` event. See `/docs` for request schemas.

For local automated checks, run `pip install -r requirements-dev.txt`, then `python -m pytest -q`. Tests use a loopback provider stub; no API key or network account is needed.

## Render Free

Select a native Python Web Service from the personal `pranshu0604/pran-ai` release branch. Build with `pip install -r requirements.txt`, start with `uvicorn app.main:app --host 0.0.0.0 --port $PORT`, and set the health path to `/v1/health`. Keep a single worker on the 512 MB instance. The service does not host a model or require a database. Set `MODEL_API_KEY` from a personal Groq project, `OPENAI_COMPAT_BASE_URL=https://api.groq.com/openai/v1`, `MODEL_NAME=openai/gpt-oss-20b`, and the shared `AI_SERVICE_TOKEN`. Confirm the model and free-tier availability in that project before testing it. Render Free idles after 15 minutes; warm the health endpoint before presenting the live demo.

For a one-call provider smoke check, load those values into the environment from your local, private `.env`, confirm the personal Groq project and free-tier budget, then run:

```sh
python - <<'PY'
from dotenv import load_dotenv
from os import environ
from openai import OpenAI

load_dotenv()
assert environ["OPENAI_COMPAT_BASE_URL"] == "https://api.groq.com/openai/v1"
client = OpenAI(api_key=environ["MODEL_API_KEY"], base_url=environ["OPENAI_COMPAT_BASE_URL"],
                max_retries=0, timeout=15)
result = client.chat.completions.create(
    model=environ["MODEL_NAME"], messages=[{"role": "user", "content": "Reply only with OK."}],
    max_completion_tokens=128, extra_body={"reasoning_effort": "low"},
)
assert result.choices[0].message.content
print("Groq completion received")
PY
```

The optional Docker image copies only `app/` after installing dependencies and honors `PORT`. The Docker image is not needed for the native Render deployment.
