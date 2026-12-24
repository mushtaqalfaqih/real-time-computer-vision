import json
import unittest

from app.api.routes import handle_api_request
from app.core.detector import Detection, StaticDetectionsDetector
from app.core.line_counter import parse_counting_lines
from app.core.pipeline import VisionPipeline


def box(cy):
    return (270, cy - 30, 330, cy + 30)


class EventsTestCase(unittest.TestCase):
    def make(self):
        frames = [[Detection("person", 0.9, box(y))] for y in (228, 252, 228)]
        lines = parse_counting_lines("gate:0,240,640,240")
        return VisionPipeline(detector=StaticDetectionsDetector(frames), counting_lines=lines)

    def test_events_logged_once_per_crossing(self):
        p = self.make()
        p.process_stream([None, None, None])
        self.assertEqual(len(p.events), 1)
        ev = p.events[0]
        self.assertEqual((ev["line"], ev["direction"], ev["class_name"]), ("gate", "in", "person"))
        self.assertEqual(ev["frame_index"], 2)

    def test_csv_and_json_routes(self):
        p = self.make()
        p.process_stream([None, None, None])
        status, ctype, csv_text = handle_api_request("GET", "/events.csv", pipeline=p)
        lines = csv_text.strip().splitlines()
        self.assertEqual((status, ctype.startswith("text/csv")), (200, True))
        self.assertEqual(lines[0], "time,frame_index,video_time,line,direction,track_id,class_name")
        self.assertEqual(len(lines), 2)
        self.assertIn(",gate,in,", lines[1])
        _, _, js = handle_api_request("GET", "/events", pipeline=p)
        self.assertEqual(len(json.loads(js)), 1)

    def test_reset_clears_events(self):
        p = self.make()
        p.process_stream([None, None])
        p.reset()
        self.assertEqual(p.events, [])


if __name__ == "__main__":
    unittest.main()
