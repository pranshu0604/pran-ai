"""Loopback OpenAI-compatible provider used by tests and `python -m evals.run --stub`.

It returns canned, schema-valid output chosen by the `SCHEMA_NAME:` line in the prompt.
It is NOT a model: results obtained with it say nothing about model quality.

Tests can script failures by appending to ``Provider.script`` (consumed one per request):
"429", "429_long" (429 with a Retry-After the client will not wait for), "500",
"400" (a 400 that names no option), "bad_json", "bad_schema", "validate_failed" (400
json_validate_failed, as Groq answers when json_object output is not valid JSON),
"length" (finish_reason "length": empty content, or half the JSON when streaming),
"reject_schema" (400 when json_schema is used), "reject_reasoning" (400 when reasoning_effort
is sent), "cut_stream" (provider error event after the first streamed chunk).
"""
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FIXTURE_KEY = "local-provider-test"
FIXTURE_MODEL = "pran-fixture"
USAGE = {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}  # canned, not measured

CANNED = {
    "ReportDraft": {
        "sentiment": {"overall_sentiment": "neutral", "sentiment_score": 0.1, "top_keywords": ["python", "ai"]},
        "relevance_score": 65,
        "overall_score": 73,
        "strengths": ["Consistent posting"],
        "areas_for_improvement": ["Ask questions that invite replies"],
        "summary": "Deterministic stub report.",
    },
    "TwitterContentSuggestions": {
        "bio_suggestion": None,
        "tweet_suggestions": [{"content": "Shipped a small project today.", "hashtags": ["buildinpublic"],
                               "best_time_to_post": "Weekdays 9am"}],
        "suggested_posting_volume": "Weekly",
        "accounts_to_follow": ["@made_up_handle"],
        "engagement_strategy": "Share project progress",
    },
    "ReplyDraft": {"suggested_reply": "Nice point, thanks for sharing.", "reasoning": "Adds a brief acknowledgement."},
    "CustomPromptDraft": {"response": "Post consistently about your projects.", "confidence_score": 0.6},
}


def strict_problems(node, path="$"):
    """Return violations of Groq strict-mode shape (all props required, additionalProperties false)."""
    problems = []
    if isinstance(node, dict):
        if node.get("type") == "object" and "properties" in node:
            if node.get("additionalProperties") is not False:
                problems.append(f"{path}: additionalProperties")
            if sorted(node.get("required", [])) != sorted(node["properties"]):
                problems.append(f"{path}: required")
        for key, value in node.items():
            problems += strict_problems(value, f"{path}.{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            problems += strict_problems(value, f"{path}[{i}]")
    return problems


class Provider(BaseHTTPRequestHandler):
    script: list = []
    requests: list = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if (
            self.path != "/v1/chat/completions"
            or self.headers.get("Authorization") != f"Bearer {FIXTURE_KEY}"
            or body.get("model") != FIXTURE_MODEL
        ):
            self.send_error(401)
            return
        Provider.requests.append(body)
        step = Provider.script.pop(0) if Provider.script else None
        fmt = body.get("response_format") or {}

        if step == "429":
            return self.write_json({"error": {"message": "rate limited"}}, 429)
        if step == "429_long":
            return self.write_json({"error": {"message": "rate limited"}}, 429, {"Retry-After": "60"})
        if step == "500":
            return self.write_json({"error": {"message": "boom"}}, 500)
        if step == "400":
            return self.write_json({"error": {"message": "request is invalid"}}, 400)
        if step == "validate_failed":
            failure = {"error": {"message": "Failed to generate JSON.", "code": "json_validate_failed"}}
            return self.write_json(failure, 400)
        if step == "reject_reasoning" and "reasoning_effort" in body:
            return self.write_json({"error": {"message": "reasoning_effort is not supported"}}, 400)
        if step == "reject_schema" and fmt.get("type") == "json_schema":
            return self.write_json({"error": {"message": "unsupported response_format"}}, 400)
        if fmt.get("type") == "json_schema":
            problems = strict_problems(fmt["json_schema"]["schema"])
            if problems or not fmt["json_schema"].get("strict"):
                return self.write_json({"error": {"message": f"bad strict schema {problems}"}}, 400)

        text = " ".join(str(m["content"]) for m in body["messages"])
        match = re.search(r"SCHEMA_NAME: (\w+)", text)
        if not match or match.group(1) not in CANNED:
            return self.write_json({"error": {"message": "unknown fixture contract"}}, 400)
        data = dict(CANNED[match.group(1)])
        if step == "length":
            content = json.dumps(data) if body.get("stream") else ""
        elif step == "bad_json":
            content = "this is not json {"
        elif step == "bad_schema":
            content = json.dumps({"unexpected": True})
        else:
            content = json.dumps(data)

        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            half = len(content) // 2
            for i, piece in enumerate((content[:half], content[half:])):
                chunk = self.result({"delta": {"role": "assistant", "content": piece}}, "chat.completion.chunk")
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
                if i == 0 and step == "cut_stream":
                    self.wfile.write(b'data: {"error": {"message": "upstream failure"}}\n\n')
                    return
                if step == "length":
                    break
            last = self.result({"delta": {}}, "chat.completion.chunk")
            last["choices"][0]["finish_reason"] = "length" if step == "length" else "stop"
            last["x_groq"] = {"usage": USAGE}  # Groq reports streamed usage here
            self.wfile.write(f"data: {json.dumps(last)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return

        payload = self.result({"message": {"role": "assistant", "content": content}})
        payload["choices"][0]["finish_reason"] = "length" if step == "length" else "stop"
        payload["usage"] = USAGE
        return self.write_json(payload)

    @staticmethod
    def result(choice, kind="chat.completion"):
        return {
            "id": "fixture", "object": kind, "created": 0, "model": FIXTURE_MODEL,
            "choices": [{"index": 0, "finish_reason": None, **choice}],
        }

    def write_json(self, payload, status=200, headers=None):
        raw = json.dumps(payload).encode()
        self.send_response(status)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def start_server(port: int = 0):
    """Start the stub in a daemon thread; returns (server, base_url)."""
    import threading

    server = ThreadingHTTPServer(("127.0.0.1", port), Provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/v1"
