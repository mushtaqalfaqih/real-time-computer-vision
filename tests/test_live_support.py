import json
import unittest

from app.api.routes import handle_api_request
from app.core.detector import Detection, StaticDetectionsDetector
from app.core.pipeline import VisionPipeline
from app.core.roi import RegionOfInterest
from app.core.tracker_counter import ObjectTrackerCounter

BOX = (100, 100, 160, 160)


class LiveSupportTestCase(unittest.TestCase):
    def test_stale_track_expires_and_gets_new_id(self):
        t = ObjectTrackerCounter(max_age=2)
        a = t.update([Detection("person", 0.9, BOX)])
        for _ in range(3):
            t.update([])
        b = t.update([Detection("person", 0.9, BOX)])
        self.assertNotEqual(a[0].track_id, b[0].track_id)

    def test_short_gap_keeps_id(self):
        t = ObjectTrackerCounter(max_age=2)
        a = t.update([Detection("person", 0.9, BOX)])
        t.update([])
        b = t.update([Detection("person", 0.9, BOX)])
        self.assertEqual(a[0].track_id, b[0].track_id)

    def test_overlapping_detections_get_distinct_ids(self):
        t = ObjectTrackerCounter()
        out = t.update([Detection("person", 0.9, BOX), Detection("person", 0.9, (102, 102, 162, 162))])
        self.assertNotEqual(out[0].track_id, out[1].track_id)

    def test_live_page_served(self):
        p = VisionPipeline(detector=StaticDetectionsDetector([]))
        status, _, html = handle_api_request("GET", "/live", pipeline=p)
        self.assertEqual(status, 200)
        self.assertIn("coco-ssd", html)

    def test_config_size_sets_full_frame_roi(self):
        small = RegionOfInterest(name="small", polygon=[(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)])
        p = VisionPipeline(detector=StaticDetectionsDetector([]), roi=small)
        handle_api_request("POST", "/config", json.dumps({"size": [1280, 720]}).encode("utf-8"), pipeline=p)
        d = {"class_name": "person", "bbox": [870, 470, 930, 530]}
        body = json.dumps({"detections": [d]}).encode("utf-8")
        _, _, out = handle_api_request("POST", "/process-frame", body, pipeline=p)
        self.assertEqual(json.loads(out)["total_counted"], 1)
        status, _, _ = handle_api_request("POST", "/config", b'{"size": [0, 720]}', pipeline=p)
        self.assertEqual(status, 400)


if __name__ == "__main__":
    unittest.main()
