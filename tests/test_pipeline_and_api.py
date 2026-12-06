import json
import unittest

from app.api.routes import handle_api_request
from app.core.detector import Detection, StaticDetectionsDetector
from app.core.pipeline import VisionPipeline
from app.core.roi import RegionOfInterest


class PipelineAndApiTestCase(unittest.TestCase):
    def test_pipeline_processes_frames_with_roi_counting_and_telemetry(self):
        roi = RegionOfInterest(
            name="gate_zone",
            polygon=[(0.0, 0.0), (200.0, 0.0), (200.0, 200.0), (0.0, 200.0)],
        )
        detector = StaticDetectionsDetector(
            scripted_frames=[
                [Detection("vehicle", 0.95, (40.0, 40.0, 120.0, 120.0))],
                [Detection("vehicle", 0.96, (45.0, 45.0, 125.0, 125.0))],
            ]
        )
        pipeline = VisionPipeline(detector=detector, roi=roi, iou_threshold=0.3)

        results = pipeline.process_stream(["frame_1", "frame_2"])
        self.assertEqual(len(results), 2)
        self.assertEqual(results[1].total_counted, 1)
        self.assertEqual(results[1].counts_by_class, {"vehicle": 1})
        self.assertGreater(results[1].fps, 0.0)
        self.assertGreater(results[1].latency_ms, 0.0)

    def test_api_routes_health_dashboard_and_process_frame(self):
        status_h, _, body_h = handle_api_request("GET", "/health")
        self.assertEqual(status_h, 200)
        self.assertEqual(json.loads(body_h)["status"], "ok")

        status_ui, ctype_ui, _ = handle_api_request("GET", "/")
        self.assertEqual(status_ui, 200)
        self.assertIn("text/html", ctype_ui)

        payload = json.dumps(
            {
                "detections": [
                    {"class_name": "car", "confidence": 0.9, "bbox": [10.0, 10.0, 80.0, 80.0]}
                ]
            }
        ).encode("utf-8")
        status_p, _, body_p = handle_api_request("POST", "/process-frame", body=payload)
        self.assertEqual(status_p, 200)
        self.assertEqual(json.loads(body_p)["total_counted"], 1)


if __name__ == "__main__":
    unittest.main()
