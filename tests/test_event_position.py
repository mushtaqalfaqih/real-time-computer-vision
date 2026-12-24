import unittest

from app.core.detector import Detection, StaticDetectionsDetector
from app.core.line_counter import parse_counting_lines
from app.core.pipeline import VisionPipeline


class EventPositionTestCase(unittest.TestCase):
    def test_event_has_crossing_position(self):
        frames = [[Detection("person", 0.9, (270, y - 30, 330, y + 30))] for y in (228, 252)]
        p = VisionPipeline(
            detector=StaticDetectionsDetector(frames),
            counting_lines=parse_counting_lines("g:0,240,640,240"),
        )
        p.process_stream([None, None])
        ev = p.events[0]
        self.assertEqual((ev["x"], ev["y"]), (300.0, 252.0))


if __name__ == "__main__":
    unittest.main()
