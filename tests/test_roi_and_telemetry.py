import time
import unittest

from app.core.roi import RegionOfInterest
from app.core.telemetry import PerformanceMonitor


class RoiAndTelemetryTestCase(unittest.TestCase):
    def test_roi_contains_point_and_filters_bboxes(self):
        roi = RegionOfInterest(
            name="lane_1",
            polygon=[(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)],
        )
        self.assertTrue(roi.contains_point(50.0, 50.0))
        self.assertFalse(roi.contains_point(150.0, 50.0))

        inside_box = (20.0, 20.0, 60.0, 60.0)   # center (40, 40)
        outside_box = (120.0, 20.0, 160.0, 60.0)  # center (140, 40)
        filtered = roi.filter_bboxes([inside_box, outside_box])
        self.assertEqual(filtered, [inside_box])

    def test_performance_monitor_measures_latency_and_fps(self):
        monitor = PerformanceMonitor(window_size=10)
        t0 = monitor.start_frame()
        time.sleep(0.01)
        metrics = monitor.end_frame(t0)

        self.assertGreaterEqual(metrics.latency_ms, 8.0)
        self.assertGreater(metrics.fps, 0.0)
        self.assertGreater(metrics.rolling_fps, 0.0)
        self.assertGreater(monitor.average_latency_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
