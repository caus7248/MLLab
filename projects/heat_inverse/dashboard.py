"""Run locally with python -m projects.heat_inverse.dashboard."""
import base64
import io
import json
import math
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from .experiment import plt, run


class Dashboard(BaseHTTPRequestHandler):
    def reply(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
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
            config = json.loads(self.rfile.read(size))
            limits = {"sensors": (1, 128), "train_size": (20, 10000),
                      "test_size": (1, 2000), "seed": (0, 2**32 - 1)}
            for key, (low, high) in limits.items():
                value = config[key]
                if type(value) is not int or not low <= value <= high:
                    raise ValueError(f"{key} must be an integer from {low} to {high}.")
            noise = config["noise"]
            if type(noise) not in (int, float) or not math.isfinite(noise) or not 0 <= noise <= 1:
                raise ValueError("Noise must be between 0 and 1.")
            if config["optimizer"] not in ("lbfgs", "adam", "sgd"):
                raise ValueError("Unknown optimizer.")
            if set(config) != set(limits) | {"noise", "optimizer"}:
                raise ValueError("Unexpected parameter.")
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            return self.reply(400, "text/plain", str(exc).encode())
        try:
            metrics, figure = run(**config)
            try:
                plot = io.BytesIO()
                figure.savefig(plot, format="png", dpi=115)
            finally:
                plt.close(figure)
            payload = {"metrics": metrics, "plot": base64.b64encode(plot.getvalue()).decode()}
            self.reply(200, "application/json", json.dumps(payload, allow_nan=False).encode())
        except Exception as exc:
            self.reply(500, "text/plain", f"Experiment failed: {exc}".encode())


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8765"))
    host = os.environ.get("DASHBOARD_HOST", "127.0.0.1")
    with HTTPServer((host, port), Dashboard) as server:
        print(f"Heat diffusivity dashboard at http://{host}:{port}", flush=True)
        server.serve_forever()
