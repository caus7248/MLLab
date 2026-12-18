"""Optional browser regression test. No MNIST download required."""
import json
import os
import threading
import unittest
from http.server import HTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright

from projects.heat_inverse.dashboard import Dashboard


class HistoryTests(unittest.TestCase):
    def test_compare_and_export(self):
        with HTTPServer(("127.0.0.1", 0), Dashboard) as server, sync_playwright() as pw:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                browser = pw.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH"))
                page = browser.new_page(viewport={"width": 375, "height": 812})
                page.goto(f"http://127.0.0.1:{server.server_port}/")
                page.fill('[name="train_size"]', '100')
                page.fill('[name="test_size"]', '10')

                def run():
                    page.click("#go")
                    page.get_by_text("Run complete", exact=True).wait_for()

                run()
                self.assertTrue(page.is_disabled("#runB"))
                page.select_option('[name="optimizer"]', "adam")
                run()
                self.assertTrue(page.is_enabled("#runB"))
                self.assertIn("optimizer", page.inner_text("#comparison tr.changed").lower())
                page.fill('[name="seed"]', "43")
                run()
                self.assertTrue(page.is_disabled("#runB"))
                page.reload()
                page.wait_for_selector("#runs")
                page.select_option("#runA", "2")
                page.click("#restore")
                self.assertEqual(page.input_value('[name="seed"]'), "42")
                self.assertFalse(page.is_visible("#result"))
                with page.expect_download() as download:
                    page.click("#export")
                records = json.loads(Path(download.value.path()).read_text())
                self.assertEqual(len(records), 3)
                self.assertNotIn("plot", records[0])
                self.assertEqual(records[1]["split"], records[2]["split"])
                self.assertNotEqual(records[0]["split"], records[1]["split"])
                page.once("dialog", lambda dialog: dialog.accept())
                page.click("#clear")
                page.reload()
                page.wait_for_selector("#go:enabled")
                self.assertFalse(page.is_visible("#runs"))
                browser.close()
            finally:
                server.shutdown()
