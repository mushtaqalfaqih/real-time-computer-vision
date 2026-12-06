import unittest

from app.core.line_counter import CountingLine, LineCounter
from app.core.tracker_counter import TrackedObject


def track(cy):
    return TrackedObject(1, "person", 0.9, (90, cy - 30, 130, cy + 30), True, False)


class BoundaryTestCase(unittest.TestCase):
    def test_center_landing_exactly_on_line(self):
        counter = LineCounter(CountingLine((0, 240), (640, 240)))
        for cy in (228, 240, 252):
            counter.update([track(cy)])
        self.assertEqual((counter.in_count, counter.out_count), (1, 0))


if __name__ == "__main__":
    unittest.main()
