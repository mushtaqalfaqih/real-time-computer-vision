import unittest

from app.core.detector import Detection
from app.core.line_counter import CountingLine
from app.core.detector import StaticDetectionsDetector
from app.core.pipeline import VisionPipeline
from app.core.tracker_counter import ObjectTrackerCounter


class FastMotionTestCase(unittest.TestCase):
    def test_keeps_id_on_fast_jump(self):
        tracker = ObjectTrackerCounter()
        a = tracker.update([Detection("person", 0.9, (100, 200, 160, 260))])
        b = tracker.update([Detection("person", 0.9, (100, 250, 160, 310))])
        self.assertEqual(a[0].track_id, b[0].track_id)
        self.assertEqual(tracker.total_counted, 1)

    def test_far_object_gets_new_id(self):
        tracker = ObjectTrackerCounter()
        a = tracker.update([Detection("person", 0.9, (100, 200, 160, 260))])
        b = tracker.update([Detection("person", 0.9, (500, 400, 560, 460))])
        self.assertNotEqual(a[0].track_id, b[0].track_id)

    def test_line_counts_on_fast_jump(self):
        frames = [
            [Detection("person", 0.9, (100, 200, 160, 260))],
            [Detection("person", 0.9, (100, 250, 160, 310))],
        ]
        pipeline = VisionPipeline(
            detector=StaticDetectionsDetector(frames),
            counting_line=CountingLine((0, 240), (640, 240)),
        )
        results = pipeline.process_stream([None, None])
        self.assertEqual(results[-1].line_in, 1)


if __name__ == "__main__":
    unittest.main()
