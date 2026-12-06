from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

from app.core.detector import BoundingBox, Detection
from app.core.roi import RegionOfInterest


@dataclass
class TrackedObject:
    track_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox
    in_roi: bool
    counted: bool


def _center(bbox: BoundingBox) -> Tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def compute_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


class ObjectTrackerCounter:
    """Associates detections across frames via IoU and counts unique tracks inside an optional ROI."""

    def __init__(
        self,
        iou_threshold: float = 0.3,
        roi: RegionOfInterest | None = None,
        max_center_distance: float = 1.0,
        max_age: int = 15,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_center_distance = max_center_distance
        self.max_age = max_age
        self._missed: Dict[int, int] = {}
        self.roi = roi
        self._next_track_id = 1
        self._active_tracks: Dict[int, TrackedObject] = {}
        self._counted_ids: Set[int] = set()
        self._counts_by_class: Dict[str, int] = {}

    def update(self, detections: List[Detection]) -> List[TrackedObject]:
        used_track_ids: Set[int] = set()
        updated_tracks: List[TrackedObject] = []

        for det in detections:
            best_id: int | None = None
            best_iou = self.iou_threshold

            for tid, track in self._active_tracks.items():
                if tid in used_track_ids or track.class_name != det.class_name:
                    continue
                score = compute_iou(track.bbox, det.bbox)
                if score >= best_iou:
                    best_iou = score
                    best_id = tid

            if best_id is None and self.max_center_distance > 0:
                best_id = self._nearest_by_center(det, used_track_ids)
                if best_id is not None:
                    used_track_ids.add(best_id)

            if best_id is None:
                track_id = self._next_track_id
                self._next_track_id += 1
            else:
                track_id = best_id
                used_track_ids.add(track_id)

            used_track_ids.add(track_id)
            in_roi = self.roi.contains_bbox(det.bbox) if self.roi is not None else True
            if in_roi and track_id not in self._counted_ids:
                self._counted_ids.add(track_id)
                self._counts_by_class[det.class_name] = self._counts_by_class.get(det.class_name, 0) + 1

            tracked = TrackedObject(
                track_id=track_id,
                class_name=det.class_name,
                confidence=det.confidence,
                bbox=det.bbox,
                in_roi=in_roi,
                counted=track_id in self._counted_ids,
            )
            self._active_tracks[track_id] = tracked
            updated_tracks.append(tracked)

        for tid in list(self._active_tracks):
            if tid in used_track_ids:
                self._missed[tid] = 0
            else:
                self._missed[tid] = self._missed.get(tid, 0) + 1
                if self.max_age >= 0 and self._missed[tid] > self.max_age:
                    del self._active_tracks[tid]
                    del self._missed[tid]

        return updated_tracks

    def _nearest_by_center(self, det: Detection, used: Set[int]) -> int | None:
        cx, cy = _center(det.bbox)
        diag = ((det.bbox[2] - det.bbox[0]) ** 2 + (det.bbox[3] - det.bbox[1]) ** 2) ** 0.5
        limit = self.max_center_distance * diag
        best_id: int | None = None
        best_dist = limit
        for tid, track in self._active_tracks.items():
            if tid in used or track.class_name != det.class_name:
                continue
            tx, ty = _center(track.bbox)
            dist = ((cx - tx) ** 2 + (cy - ty) ** 2) ** 0.5
            if dist <= best_dist:
                best_dist = dist
                best_id = tid
        return best_id

    @property
    def total_counted(self) -> int:
        return len(self._counted_ids)

    @property
    def counts_by_class(self) -> Dict[str, int]:
        return dict(self._counts_by_class)
