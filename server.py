"""HTTP service for the Company Policy Q&A Assistant.

Endpoints (see api_contract.txt):
    GET  /health  -> {"status": "ok"}
    POST /ask     -> {"question", "answered", "answer", "citations"}

Run:
    python server.py            # listens on 0.0.0.0:8000
    PORT=8080 python server.py  # configurable port
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from engine import PolicyEngine

MAX_QUESTION_LEN = 1000
BASE_DIR = Path(__file__).resolve().parent
POLICIES_DIR = Path(os.environ.get("POLICIES_DIR", BASE_DIR / "policies"))
PORT = int(os.environ.get("PORT", "8000"))
HOST = os.environ.get("HOST", "0.0.0.0")

_engine: PolicyEngine | None = None
_engine_lock = threading.Lock()


def get_engine() -> PolicyEngine:
    """Load the engine once (models are downloaded on first use)."""
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = PolicyEngine(
                    POLICIES_DIR,
                    embed_model=os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
                    rerank_model=os.environ.get(
                        "RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2"
                    ),
                )
    return _engine


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    # ---- helpers -----------------------------------------------------

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str) -> None:
        self._send_json(status, {"error": message})

    def log_message(self, fmt: str, *args) -> None:  # quieter logs
        sys.stderr.write("[http] %s - %s\n" % (self.address_string(), fmt % args))

    # ---- routes --------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path == "/health":
            self._send_json(200, {"status": "ok"})
        else:
            self._error(404, "not found")

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path != "/ask":
            self._error(404, "not found")
            return

        # --- parse & validate body -------------------------------------
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._error(400, "invalid Content-Length")
            return
        raw = self.rfile.read(length) if length else b""
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else None
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._error(422, "request body must be valid JSON")
            return

        if not isinstance(payload, dict):
            self._error(422, "request body must be a JSON object")
            return
        raw_question = payload.get("question")
        if not isinstance(raw_question, str):
            self._error(422, "'question' is required and must be a string")
            return
        # Validate on the raw value (length is 1-1000 characters), but answer
        # the trimmed text; the response echoes the question exactly as sent.
        question = raw_question.strip()
        if not question:
            self._error(422, "'question' must not be empty")
            return
        if len(raw_question) > MAX_QUESTION_LEN:
            self._error(
                422, f"'question' must be at most {MAX_QUESTION_LEN} characters"
            )
            return

        # --- answer ------------------------------------------------------
        try:
            started = time.perf_counter()
            result = get_engine().answer_question(question)
            elapsed = time.perf_counter() - started
        except Exception as exc:  # internal failure -> 500, never a fake refusal
            traceback.print_exc()
            self._error(500, f"internal error: {exc}")
            return

        sys.stderr.write(
            f"[ask] {elapsed*1000:.0f} ms | answered={result.answered} | "
            f"citations={len(result.citations)} | {question[:70]!r}\n"
        )

        self._send_json(
            200,
            {
                "question": raw_question,
                "answered": result.answered,
                "answer": result.answer,
                "citations": [
                    {"doc_id": c.doc_id, "section": c.section, "quote": c.quote}
                    for c in result.citations
                ],
            },
        )


def main() -> None:
    print(
        "Loading policy engine. On the first run this downloads ~150 MB of "
        "ONNX models and can take 2-5 minutes; later starts are fast.",
        flush=True,
    )
    get_engine()  # fail fast if models/corpus are broken
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Policy Q&A service listening on http://{HOST}:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
