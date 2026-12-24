"""Real-provider path tested against an in-process mock OpenAI-compatible server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from frugal.accounting import TokenLedger
from frugal.providers.base import ModelProfile
from frugal.providers.openai_compatible import OpenAICompatibleProvider
from frugal.types import Price


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers["Content-Length"])
        _ = json.loads(self.rfile.read(length).decode("utf-8"))
        body = json.dumps({
            "choices": [{"message": {"content": "Final Answer: 42\nConfidence: 0.9"}}],
            "usage": {
                "prompt_tokens": 31,
                "completion_tokens": 9,
                "prompt_tokens_details": {"cached_tokens": 5},
            },
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def test_openai_compatible_records_real_usage():
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        provider = OpenAICompatibleProvider(
            ModelProfile(model_id="mock-model", price=Price(
                input_per_m=1_000_000, output_per_m=1_000_000,
                cached_input_per_m=100_000,
            )),
            base_url=f"http://127.0.0.1:{port}/v1",
            api_key="test-key",
        )
        ledger = TokenLedger()
        resp = provider.generate("What is 6*7?", ledger)
        assert resp.text == "Final Answer: 42\nConfidence: 0.9"
        assert resp.confidence == 0.9
        assert ledger.strict_tokens == 40
        assert ledger.cached_tokens == 5
        assert abs(ledger.cost_usd - (26 * 1.0 + 5 * 0.1 + 9 * 1.0)) < 1e-9
    finally:
        server.shutdown()
        server.server_close()
