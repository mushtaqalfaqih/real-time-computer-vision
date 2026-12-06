from dataclasses import dataclass
from typing import Iterable, List, Tuple

Point = Tuple[float, float]
BoundingBox = Tuple[float, float, float, float]  # (x1, y1, x2, y2)


@dataclass(frozen=True)
class RegionOfInterest:
    name: str
    polygon: List[Point]

    def contains_point(self, x: float, y: float) -> bool:
        """Ray-casting algorithm to test whether a 2D point lies inside the ROI polygon."""
        if len(self.polygon) < 3:
            return False

        inside = False
        n = len(self.polygon)
        j = n - 1
        for i in range(n):
            xi, yi = self.polygon[i]
            xj, yj = self.polygon[j]
            intersects = ((yi > y) != (yj > y)) and (
                x < (xj - xi) * (y - yi) / ((yj - yi) if (yj - yi) != 0 else 1e-9) + xi
            )
            if intersects:
                inside = not inside
            j = i
        return inside

    def contains_bbox(self, bbox: BoundingBox) -> bool:
        """Checks whether the center of a bounding box (x1, y1, x2, y2) falls inside the ROI."""
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        return self.contains_point(cx, cy)

    def filter_bboxes(self, bboxes: Iterable[BoundingBox]) -> List[BoundingBox]:
        return [b for b in bboxes if self.contains_bbox(b)]
