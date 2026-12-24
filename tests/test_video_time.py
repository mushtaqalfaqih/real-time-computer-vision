import json
import unittest

from app.api.routes import handle_api_request
from app.core.detector import StaticDetectionsDetector
from app.core.pipeline import VisionPipeline


def frame(cy, vt):
    d = {"class_name": "person", "bbox": [270, cy - 30, 330, cy + 30]}
    return json.dumps({"detections": [d], "video_time": vt}).encode("utf-8")


class VideoTimeTestCase(unittest.TestCase):
    def test_video_time_is_logged_in_csv(self):
        p = VisionPipeline(detector=StaticDetectionsDetector([]))
        cfg = json.dumps({"lines": "g:0,240,640,240"}).encode("utf-8")
        handle_api_request("POST", "/config", cfg, pipeline=p)
        handle_api_request("POST", "/process-frame", frame(228, 1.25), pipeline=p)
        handle_api_request("POST", "/process-frame", frame(252, 1.5), pipeline=p)
        _, _, text = handle_api_request("GET", "/events.csv", pipeline=p)
        header, row = text.strip().splitlines()
        self.assertEqual(header.split(",")[2], "video_time")
        self.assertEqual(row.split(",")[2], "1.5")


if __name__ == "__main__":
    unittest.main()
