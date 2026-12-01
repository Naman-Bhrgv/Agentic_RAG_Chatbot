"""Chat page and evaluation dashboard in the browser.

    python web.py                chat: open http://127.0.0.1:8000
                                 dashboard: open http://127.0.0.1:8000/dashboard
    python web.py --dashboard    dashboard only; loads no models

Uses only Python's standard library and listens on this computer only.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agent import Agent
from evaluate_search import RESULTS
from qwen import Qwen, Settings, load_env_file
from search import Index

PAGE = Path(__file__).with_name("index.html")
DASHBOARD = Path(__file__).with_name("dashboard.html")
MAX_BODY = 20_000     # bytes
MAX_QUESTION = 2_000  # characters


def answer_to_json(answer) -> dict:
    return {
        "found": answer.found,
        "answer": answer.text,
        "reason": answer.reason,
        "searches": answer.queries,
        "sources": [
            {"number": number, "label": p.label, "text": p.text,
             "is_code": bool(p.url),
             # Browsers block file:// links on web pages, so we serve the PDF.
             "url": p.url or f"/pdf/{p.chunk_id}#page={p.page}"}
            for number, p in answer.sources
        ],
    }


def read_results(folder: Path) -> dict:
    """The latest evaluation runs; None for one that hasn't been run."""
    results = {}
    for name in ("search", "chat"):
        try:
            text = (folder / f"{name}.json").read_text(encoding="utf-8")
            results[name] = json.loads(text)
        except FileNotFoundError:
            results[name] = None
        except (OSError, ValueError):
            results[name] = {
                "error": f"Can't read {name}.json. Run the evaluation again."}
    return results


def make_server(agent, index, port: int,
                results: Path = RESULTS) -> ThreadingHTTPServer:
    """Without an agent and index, only the dashboard is served."""
    model_lock = threading.Lock()  # one question at a time: the model is shared

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if not self._from_this_computer():
                return
            path = self.path.split("?")[0]
            pdf = re.fullmatch(r"/pdf/(\d+)", path)
            if path == "/" and agent is None:
                self.send_response(302)
                self.send_header("Location", "/dashboard")
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif path == "/":
                self._send(200, "text/html; charset=utf-8", PAGE.read_bytes())
            elif path == "/dashboard":
                page = DASHBOARD.read_bytes()
                if agent is None:  # there is no chat page to link to
                    page = page.replace(b'id="chat-link"', b'id="chat-link" hidden')
                self._send(200, "text/html; charset=utf-8", page)
            elif path == "/api/eval":
                self._send_json(200, read_results(results))
            elif pdf:
                self._send_pdf(int(pdf.group(1)))
            else:
                self._send_json(404, {"error": "Page not found."})

        def do_POST(self):
            if not self._from_this_computer():
                return
            if self.path != "/api/ask":
                return self._send_json(404, {"error": "Page not found."})
            if agent is None:
                return self._send_json(503, {
                    "error": "Chat is off. Start web.py without --dashboard."})
            # Other websites can't send JSON here without permission we never give.
            if self.headers.get_content_type() != "application/json":
                return self._send_json(415, {"error": "Send JSON."})
            try:
                length = int(self.headers.get("Content-Length", ""))
                if not 0 < length <= MAX_BODY:
                    raise ValueError
                question = json.loads(self.rfile.read(length))["question"].strip()
                if not 0 < len(question) <= MAX_QUESTION:
                    raise ValueError
            except (ValueError, KeyError, TypeError, AttributeError):
                return self._send_json(400, {
                    "error": f"Type a question of up to {MAX_QUESTION} characters."})
            try:
                with model_lock:
                    answer = agent.ask(question)
            except Exception as error:  # report it in the page; keep serving
                traceback.print_exc()
                return self._send_json(500, {"error": str(error)})
            self._send_json(200, answer_to_json(answer))

        def _from_this_computer(self) -> bool:
            """Reject requests addressed to any other host name (DNS rebinding)."""
            port = self.server.server_port
            if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return True
            self._send_json(403, {"error": "Open the page at 127.0.0.1 or localhost."})
            return False

        def _send_pdf(self, chunk_id: int) -> None:
            # Only files that are in the index can be requested, never a raw path.
            passage = index.passages.get(chunk_id) if index else None
            # (GitHub passages have a url; their path is not a file on this computer.)
            if passage is None or passage.url or not Path(passage.path).is_file():
                return self._send_json(404, {"error": "PDF not found."})
            self._send(200, "application/pdf", Path(passage.path).read_bytes())

        def _send_json(self, status: int, data: dict) -> None:
            self._send(status, "application/json", json.dumps(data).encode())

        def _send(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> int:
    parser = argparse.ArgumentParser(description="Chat page and evaluation dashboard")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db", default="index.db", help="index file (default: index.db)")
    parser.add_argument("--top-k", type=int, default=5, help="passages per search")
    parser.add_argument("--dashboard", action="store_true",
                        help="show only the evaluation dashboard (loads no models)")
    args = parser.parse_args()

    try:
        if args.dashboard:
            server = make_server(None, None, args.port)
        else:
            load_env_file()
            qwen = Qwen(Settings.from_env())
            index = Index(args.db, qwen)
            qwen.load()
            server = make_server(Agent(qwen, index, args.top_k), index, args.port)
    except (ValueError, ImportError, RuntimeError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    page = "/dashboard" if args.dashboard else ""
    print(f"Open http://127.0.0.1:{server.server_port}{page}  (Ctrl+C to stop)",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
