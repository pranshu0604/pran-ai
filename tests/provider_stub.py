"""Loopback OpenAI-compatible provider for tests. Never uses live credentials."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FIXTURE_KEY = "local-provider-test"
FIXTURE_MODEL = "pran-fixture"


def report():
    names = "total_tweets avg_likes avg_retweets avg_replies engagement_rate follower_count following_count"
    return {
        "metrics": dict.fromkeys(names.split(), 3),
        "overall_score": 73,
        "strengths": ["Consistent posting"],
        "areas_for_improvement": ["Ask questions that invite replies"],
        "summary": "Deterministic Twitter report",
        "sentiment": {"overall_sentiment": "neutral", "sentiment_score": 0, "top_keywords": []},
        "relevance_score": 65,
    }


class Provider(BaseHTTPRequestHandler):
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

        text = " ".join(str(message["content"]) for message in body["messages"])
        if "provider-failure" in text:
            return self.write_json({"error": {"message": "private upstream details"}}, 401)

        if body.get("response_format") == {"type": "json_object"}:
            if "total_tweets" in text and "engagement_strategy" not in text:
                data = report()
            elif "engagement_strategy" in text:
                data = {
                    "tweet_suggestions": [], "suggested_posting_volume": "Weekly",
                    "accounts_to_follow": [], "engagement_strategy": "Share project progress",
                }
            else:
                return self.write_json({"error": {"message": "unknown fixture contract"}}, 400)
            content = json.dumps(data)
        else:
            content = "fixture completion"
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for piece in (["fixture ", "completion"] if content == "fixture completion" else [content[:30], content[30:]]):
                chunk = self.result({"delta": {"role": "assistant", "content": piece}}, "chat.completion.chunk")
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return

        return self.write_json(self.result({"message": {"role": "assistant", "content": content}}))

    @staticmethod
    def result(choice, kind="chat.completion"):
        return {
            "id": "fixture", "object": kind, "created": 0, "model": FIXTURE_MODEL,
            "choices": [{"index": 0, "finish_reason": None, **choice}],
        }

    def write_json(self, payload, status=200):
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


if __name__ == "__main__":
    import sys
    with ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Provider) as server:
        server.serve_forever()
