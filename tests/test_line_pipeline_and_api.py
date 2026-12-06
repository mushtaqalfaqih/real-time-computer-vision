import json
import unittest

from app.api.routes import handle_api_request
from app.core.detector import Detection, StaticDetectionsDetector
from app.core.line_counter import CountingLine, parse_counting_line
from app.core.pipeline import VisionPipeline


def box(cx, cy, size=60.0):
    h = size / 2
    return (cx - h, cy - h, cx + h, cy + h)


def frame_body(*items):
    dets = [{"class_name": "person", "confidence": 0.9, "bbox": list(box(*c))} for c in items]
    return json.dumps({"detections": dets}).encode("utf-8")


class LinePipelineTestCase(unittest.TestCase):
    def make_pipeline(self, with_line=True):
        frames = [
            [Detection("person", 0.9, box(100, 40)), Detection("person", 0.9, box(300, 60))],
            [Detection("person", 0.9, box(100, 60)), Detection("person", 0.9, box(300, 40))],
        ]
        line = CountingLine((0, 50), (400, 50)) if with_line else None
        return VisionPipeline(detector=StaticDetectionsDetector(frames), counting_line=line)

    def test_pipeline_counts_in_and_out(self):
        pipeline = self.make_pipeline()
        first, second = pipeline.process_stream([None, None])
        self.assertEqual((first.line_in, first.line_out), (0, 0))
        self.assertEqual((second.line_in, second.line_out), (1, 1))
        self.assertEqual(pipeline.last_result["line_in"], 1)

    def test_pipeline_without_line_keeps_zero(self):
        pipeline = self.make_pipeline(with_line=False)
        results = pipeline.process_stream([None, None])
        self.assertEqual((results[-1].line_in, results[-1].line_out), (0, 0))

    def test_api_exposes_line_counts(self):
        pipeline = VisionPipeline(
            detector=StaticDetectionsDetector([]),
            counting_line=CountingLine((0, 50), (400, 50)),
        )
        handle_api_request("POST", "/process-frame", frame_body((100, 40)), pipeline=pipeline)
        status, _, payload = handle_api_request(
            "POST", "/process-frame", frame_body((100, 60)), pipeline=pipeline
        )
        data = json.loads(payload)
        self.assertEqual(status, 200)
        self.assertEqual((data["line_in"], data["line_out"]), (1, 0))
        _, _, metrics = handle_api_request("GET", "/metrics", pipeline=pipeline)
        self.assertEqual(json.loads(metrics)["line_in"], 1)

    def test_parse_counting_line(self):
        self.assertIsNone(parse_counting_line(None))
        self.assertIsNone(parse_counting_line("  "))
        line = parse_counting_line("0, 240, 640, 240")
        self.assertEqual((line.start, line.end), ((0.0, 240.0), (640.0, 240.0)))
        with self.assertRaises(ValueError):
            parse_counting_line("1,2,3")
        with self.assertRaises(ValueError):
            parse_counting_line("5,5,5,5")


if __name__ == "__main__":
    unittest.main()
