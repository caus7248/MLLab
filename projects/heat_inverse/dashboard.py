"""Run locally with python -m projects.heat_inverse.dashboard."""
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from ..dashboard_registry import catalog, parse_request


class Dashboard(BaseHTTPRequestHandler):
    def reply(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/projects":
            return self.reply(200, "application/json", json.dumps(catalog()).encode())
        if self.path != "/":
            return self.send_error(404)
        self.reply(200, "text/html; charset=utf-8", Path(__file__).with_suffix(".html").read_bytes())

    def do_POST(self):
        if self.path != "/run":
            return self.send_error(404)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 2048:
                return self.send_error(413)
            runner, config = parse_request(json.loads(self.rfile.read(size)))
        except ValueError as exc:
            return self.reply(400, "text/plain", str(exc).encode())
        try:
            payload = runner(**config)
            self.reply(200, "application/json", json.dumps(payload, allow_nan=False).encode())
        except Exception as exc:
            self.reply(500, "text/plain", f"Experiment failed: {exc}".encode())


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8765"))
    host = os.environ.get("DASHBOARD_HOST", "127.0.0.1")
    with HTTPServer((host, port), Dashboard) as server:
        print(f"MLLab dashboard at http://{host}:{port}", flush=True)
        server.serve_forever()
