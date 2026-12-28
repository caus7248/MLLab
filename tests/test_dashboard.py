import base64
import json
import threading
import unittest
from unittest.mock import patch
from http.client import HTTPConnection
from http.server import HTTPServer

from projects.dashboard_registry import PROJECTS
from projects.heat_inverse.dashboard import Dashboard


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), Dashboard)
        thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        thread.start()
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(cls.server.shutdown)

    def test_recurrent_fd(self):
        fields = self.request("/projects")["recurrent_fd"]["fields"]
        payload = {key: field["default"] for key, field in fields.items()}
        payload["project"] = "recurrent_fd"
        result = self.request("/run", payload)
        self.assertEqual(result["metrics"]["fixed"]["radius"], 1)
        self.assertTrue(base64.b64decode(result["plot"]).startswith(b"\x89PNG"))
        self.request("/run", dict(payload, steps=201), expected=400)

    def request(self, path, payload=None, expected=200, mime="application/json", accept="application/json"):
        client = HTTPConnection(*self.server.server_address, timeout=30)
        try:
            body = None if payload is None else json.dumps(payload)
            client.request("GET" if body is None else "POST", path, body, {"Content-Type": mime, "Accept": accept})
            response = client.getresponse()
            data = response.read()
            self.assertEqual(response.status, expected, data[:100])
            if response.getheader("Content-Type") == "application/json":
                return json.loads(data)
            return data
        finally:
            client.close()

    def test_catalog_and_heat_compatibility(self):
        self.assertIn(b'id="project"', self.request("/"))
        catalog = self.request("/projects")
        self.assertEqual(set(catalog), {"heat", "mnist", "iris", "diabetes", "blobs", "recurrent_fd"})
        fields = catalog["heat"]["fields"]
        config = {key: field["default"] for key, field in fields.items()}
        config.update(train_size=60, test_size=5)
        for options in ({}, {"project": "heat"}):
            result = self.request("/run", config | options)
            self.assertEqual(len(result["table"]["rows"]), 3)
            self.assertIn("validation_rmse", result["metrics"])
            self.assertTrue(base64.b64decode(result["plot"]).startswith(b"\x89PNG"))

    def test_scalar_results(self):
        for project, metric in [("iris", "accuracy"), ("diabetes", "r2"), ("blobs", "silhouette")]:
            with self.subTest(project=project):
                result = self.request("/run", {"project": project})
                self.assertEqual(set(result["metrics"]), {metric})
                self.assertTrue(result["summary"])
                self.assertNotIn("plot", result)
                self.assertNotIn("table", result)

    def test_mnist_stream(self):
        fields = self.request("/projects")["mnist"]["fields"]
        config = {key: field["default"] for key, field in fields.items()}
        config["project"] = "mnist"

        def fake(progress, **params):
            progress({"epoch": 1})
            return {"summary": "done"}

        with patch.dict(PROJECTS["mnist"], run=fake):
            response = self.request("/run", config, accept="application/x-ndjson")
            self.assertEqual([json.loads(line) for line in response.splitlines()],
                             [{"progress": {"epoch": 1}}, {"result": {"summary": "done"}}])
        for change in (dict(epochs=True), dict(learning_rate=0), dict(optimizer="lbfgs"),
                       dict(model="other"), dict(batch_size=1), dict(train_size=10001)):
            self.request("/run", config | change, 400)

    def test_invalid_requests(self):
        fields = self.request("/projects")["heat"]["fields"]
        config = {key: field["default"] for key, field in fields.items()}
        for bad in [[], {}, {"project": "unknown"}, {"project": "iris", "seed": 42},
                    config | {"optimizer": "bad"}, config | {"sensors": True},
                    config | {"noise": 2}, config | {"train_size": 0}]:
            self.request("/run", bad, 400)
        self.request("/run", {}, 415, "text/plain")
        self.request("/run", {"project": "x" * 2048}, 413)
