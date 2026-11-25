import os
from secrets import compare_digest
from urllib.parse import urlsplit

from fastapi import HTTPException, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer


def provider_settings():
    names = ("MODEL_API_KEY", "OPENAI_COMPAT_BASE_URL", "MODEL_NAME")
    values = tuple(os.getenv(name, "").strip() for name in names)
    missing = [name for name, value in zip(names, values, strict=True) if not value]
    if missing:
        raise RuntimeError("Missing AI provider settings: " + ", ".join(missing))
    key, base_url, model = values
    url = urlsplit(base_url)
    loopback = url.hostname in {"127.0.0.1", "localhost", "::1"}
    if not url.hostname or not (url.scheme == "https" or (loopback and url.scheme == "http")):
        raise RuntimeError("OPENAI_COMPAT_BASE_URL must be HTTPS or a local HTTP test endpoint")
    if url.username or url.password or url.query or url.fragment:
        raise RuntimeError("OPENAI_COMPAT_BASE_URL must not contain credentials, query, or fragment")
    return key, base_url, model


def service_token():
    token = os.getenv("AI_SERVICE_TOKEN", "")
    if len(token) < 32 or not token.isascii() or any(char.isspace() for char in token):
        raise RuntimeError("AI_SERVICE_TOKEN must be at least 32 ASCII characters without spaces")
    return token


bearer = HTTPBearer(auto_error=False)


def require_service_token(credentials: HTTPAuthorizationCredentials | None = Security(bearer)):
    expected = service_token().encode()
    if credentials is None or not compare_digest(credentials.credentials.encode(), expected):
        raise HTTPException(401, "Unauthorized", headers={"WWW-Authenticate": "Bearer"})
