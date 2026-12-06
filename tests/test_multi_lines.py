import json
import unittest

from app.api.routes import handle_api_request
from app.core.detector import Detection, StaticDetectionsDetector
from app.core.line_counter import parse_counting_lines
from app.core.pipeline import VisionPipeline


def box(cy, cx=300):
    return (cx - 30, cy - 30, cx + 30, cy + 30)


class MultiLineTestCase(unittest.TestCase):
    def test_parse_named_and_unnamed(self):
        named = parse_counting_lines("entrance:0,160,640,160; exit:0,320,640,320")
        self.assertEqual(list(named), ["entrance", "exit"])
        self.assertEqual(list(parse_counting_lines("0,240,640,240")), ["line1"])
        self.assertEqual(parse_counting_lines(None), {})
        with self.assertRaises(ValueError):
            parse_counting_lines("a:0,0,1,1;a:0,5,1,5")
        with self.assertRaises(ValueError):
            parse_counting_lines("a:1,2,3")

    def test_independent_counters(self):
        lines = parse_counting_lines("entrance:0,160,640,160;exit:0,320,640,320")
        frames = [[Detection("person", 0.9, box(y))] for y in (150, 168, 240, 312, 330)]
        p = VisionPipeline(detector=StaticDetectionsDetector(frames), counting_lines=lines)
        last = p.process_stream([None] * 5)[-1]
        self.assertEqual(last.lines["entrance"], {"in": 1, "out": 0})
        self.assertEqual(last.lines["exit"], {"in": 1, "out": 0})
        self.assertEqual((last.line_in, last.line_out), (2, 0))

    def test_config_accepts_lines(self):
        p = VisionPipeline(detector=StaticDetectionsDetector([]))
        body = json.dumps({"lines": "a:0,160,640,160;b:0,320,640,320"}).encode("utf-8")
        self.assertEqual(handle_api_request("POST", "/config", body, pipeline=p)[0], 200)
        for y in (150, 170):
            d = {"class_name": "person", "bbox": list(box(y))}
            payload = json.dumps({"detections": [d]}).encode("utf-8")
            _, _, out = handle_api_request("POST", "/process-frame", payload, pipeline=p)
        data = json.loads(out)
        self.assertEqual(data["lines"]["a"], {"in": 1, "out": 0})
        self.assertEqual(data["lines"]["b"], {"in": 0, "out": 0})


if __name__ == "__main__":
    unittest.main()
