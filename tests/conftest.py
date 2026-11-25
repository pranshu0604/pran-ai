import io
import json
import logging

import dotenv
import pytest
from fastapi.testclient import TestClient

dotenv.load_dotenv = lambda *args, **kwargs: False  # tests must never read a developer's real .env

from app import llm as llm_module  # noqa: E402
from app.main import app  # noqa: E402
from app.observability import JsonFormatter  # noqa: E402
from evals.stub_provider import FIXTURE_KEY, FIXTURE_MODEL, Provider, start_server  # noqa: E402

TOKEN = "local-tests-only-00000000000000000000"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture(scope="session")
def provider_url():
    server, url = start_server()
    yield url
    server.shutdown()


@pytest.fixture
def settings(monkeypatch, provider_url):
    for name, value in {
        "AI_SERVICE_TOKEN": TOKEN,
        "MODEL_API_KEY": FIXTURE_KEY,
        "MODEL_NAME": FIXTURE_MODEL,
        "OPENAI_COMPAT_BASE_URL": provider_url,
        "OPENAI_API_KEY": "must-not-be-used",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(llm_module, "BACKOFF_SECONDS", 0.01)
    Provider.script.clear()
    Provider.requests.clear()


@pytest.fixture
def client(settings):
    with TestClient(app) as client:
        yield client


@pytest.fixture
def log_lines():
    """Everything the service logs (all `pran.*` loggers), formatted as in production, parsed as JSON."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("pran")
    logger.addHandler(handler)
    previous_level = logger.level
    logger.setLevel(logging.DEBUG)

    class Lines(list):
        raw = property(lambda self: stream.getvalue())

        def refresh(self):
            self[:] = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
            return self

    yield Lines()
    logger.removeHandler(handler)
    logger.setLevel(previous_level)
