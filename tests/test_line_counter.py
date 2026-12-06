import unittest

from app.core.line_counter import CountingLine, LineCounter
from app.core.tracker_counter import TrackedObject


def track(tid, cx, cy):
    return TrackedObject(tid, "person", 0.9, (cx - 10, cy - 10, cx + 10, cy + 10), True, False)


class LineCounterTestCase(unittest.TestCase):
    def setUp(self):
        self.counter = LineCounter(CountingLine((0, 50), (100, 50)))

    def test_counts_in_and_out(self):
        self.counter.update([track(1, 50, 40), track(2, 30, 60)])
        self.counter.update([track(1, 50, 60), track(2, 30, 40)])
        self.assertEqual(self.counter.in_count, 1)
        self.assertEqual(self.counter.out_count, 1)

    def test_counts_each_id_once(self):
        for y in (40, 60, 40, 60):
            self.counter.update([track(1, 50, y)])
        self.assertEqual(self.counter.in_count + self.counter.out_count, 1)

    def test_no_crossing_and_outside_segment(self):
        self.counter.update([track(1, 50, 20), track(2, 200, 40)])
        self.counter.update([track(1, 50, 30), track(2, 200, 60)])
        self.assertEqual(self.counter.in_count, 0)
        self.assertEqual(self.counter.out_count, 0)


if __name__ == "__main__":
    unittest.main()
