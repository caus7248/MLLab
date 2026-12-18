"""Run locally with python -m projects.heat_inverse.dashboard."""
import json
import os
import platform
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from time import perf_counter

import numpy
import scipy
import sklearn

from ..dashboard_registry import catalog, parse_request


def run_timed(runner, **config):
    start = perf_counter()
    result = runner(**config)
    result["runtime"] = {
        "seconds": perf_counter() - start,
        "versions": {"python": platform.python_version(), "numpy": numpy.__version__,
                     "scipy": scipy.__version__, "sklearn": sklearn.__version__},
    }
    return result


class Dashboard(BaseHTTPRequestHandler):
    def reply(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/history.js":
            script = Path(__file__).with_name("history.js").read_bytes()
            return self.reply(200, "text/javascript; charset=utf-8", script)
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
            project, config = parse_request(json.loads(self.rfile.read(size)))
        except ValueError as exc:
            return self.reply(400, "text/plain", str(exc).encode())
        runner = project["run"]
        if project.get("progress") and self.headers.get("Accept") == "application/x-ndjson":
            return self.stream_run(runner, config)
        try:
            payload = run_timed(runner, **config)
            self.reply(200, "application/json", json.dumps(payload, allow_nan=False).encode())
        except Exception as exc:
            self.reply(500, "text/plain", f"Experiment failed: {exc}".encode())

    def stream_run(self, runner, config):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

        def emit(**event):
            self.wfile.write((json.dumps(event, allow_nan=False) + "\n").encode())
            self.wfile.flush()

        try:
            result = run_timed(runner, **config, progress=lambda row: emit(progress=row))
            emit(result=result)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            emit(error=f"Experiment failed: {exc}")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8765"))
    host = os.environ.get("DASHBOARD_HOST", "127.0.0.1")
    with HTTPServer((host, port), Dashboard) as server:
        print(f"MLLab dashboard at http://{host}:{port}", flush=True)
        server.serve_forever()
