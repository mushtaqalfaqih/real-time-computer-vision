import json
import unittest

from app.api.routes import handle_api_request
from app.core.detector import StaticDetectionsDetector
from app.core.pipeline import VisionPipeline

LINE = json.dumps({"line": "0,240,640,240"}).encode("utf-8")


def make():
    return VisionPipeline(detector=StaticDetectionsDetector([]))


def frame(cy):
    d = {"class_name": "person", "bbox": [90, cy - 30, 130, cy + 30]}
    return json.dumps({"detections": [d]}).encode("utf-8")


class DemoAndConfigTestCase(unittest.TestCase):
    def test_demo_page_served(self):
        status, ctype, html = handle_api_request("GET", "/demo", pipeline=make())
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn("<canvas", html)

    def test_config_sets_line_then_resets(self):
        p = make()
        self.assertEqual(handle_api_request("POST", "/config", LINE, pipeline=p)[0], 200)
        handle_api_request("POST", "/process-frame", frame(228), pipeline=p)
        _, _, out = handle_api_request("POST", "/process-frame", frame(252), pipeline=p)
        self.assertEqual(json.loads(out)["line_in"], 1)
        handle_api_request("POST", "/config", LINE, pipeline=p)
        _, _, metrics = handle_api_request("GET", "/metrics", pipeline=p)
        data = json.loads(metrics)
        self.assertEqual((data["line_in"], data["total_counted"]), (0, 0))

    def test_config_rejects_bad_line(self):
        status, _, _ = handle_api_request("POST", "/config", b'{"line": "1,2,3"}', pipeline=make())
        self.assertEqual(status, 400)


if __name__ == "__main__":
    unittest.main()
