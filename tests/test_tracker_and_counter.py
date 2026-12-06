import unittest

from app.core.detector import Detection, StaticDetectionsDetector
from app.core.roi import RegionOfInterest
from app.core.tracker_counter import ObjectTrackerCounter


class TrackerAndCounterTestCase(unittest.TestCase):
    def test_tracks_objects_and_counts_unique_ids_inside_roi(self):
        roi = RegionOfInterest(
            name="counting_zone",
            polygon=[(0.0, 0.0), (200.0, 0.0), (200.0, 200.0), (0.0, 200.0)],
        )
        detector = StaticDetectionsDetector(
            scripted_frames=[
                [
                    Detection("car", 0.92, (20.0, 20.0, 80.0, 80.0)),           # inside ROI -> id 1
                    Detection("person", 0.88, (185.0, 50.0, 235.0, 100.0)),    # center (210, 75) outside ROI -> id 2
                ],
                [
                    Detection("car", 0.94, (25.0, 25.0, 85.0, 85.0)),           # same car -> still id 1
                    Detection("person", 0.90, (165.0, 50.0, 215.0, 100.0)),    # overlapping + center (190, 75) inside ROI -> id 2 counted once
                ],
            ]
        )
        tracker = ObjectTrackerCounter(iou_threshold=0.2, roi=roi)

        frame1_tracks = tracker.update(detector.detect("f1"))
        self.assertEqual(len(frame1_tracks), 2)
        self.assertEqual(tracker.total_counted, 1)
        self.assertEqual(tracker.counts_by_class, {"car": 1})

        frame2_tracks = tracker.update(detector.detect("f2"))
        self.assertEqual(len(frame2_tracks), 2)
        self.assertEqual(frame2_tracks[0].track_id, 1)
        self.assertEqual(frame2_tracks[1].track_id, 2)
        self.assertEqual(tracker.total_counted, 2)
        self.assertEqual(tracker.counts_by_class, {"car": 1, "person": 1})


if __name__ == "__main__":
    unittest.main()
