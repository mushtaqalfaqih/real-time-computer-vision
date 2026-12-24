from typing import Dict, List, Optional, Set, Tuple

from app.core.tracker_counter import TrackedObject

Point = Tuple[float, float]


class CountingLine:
    """Directed line segment. Moving from its negative side to its positive side is 'in'."""

    def __init__(self, start: Point, end: Point) -> None:
        self.start = start
        self.end = end

    def side(self, p: Point) -> float:
        (ax, ay), (bx, by) = self.start, self.end
        return (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)

    def crossing(self, prev: Point, curr: Point) -> Optional[str]:
        s_prev, s_curr = self.side(prev), self.side(curr)
        if s_prev * s_curr >= 0:
            return None
        # the movement segment must also straddle the line segment, not just its infinite extension
        move = CountingLine(prev, curr)
        if move.side(self.start) * move.side(self.end) >= 0:
            return None
        return "in" if s_prev < 0 else "out"


def bbox_center(bbox) -> Point:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


class LineCounter:
    """Counts each track ID once, on its first crossing, as 'in' or 'out'."""

    def __init__(self, line: CountingLine, name: str = "line") -> None:
        self.line = line
        self.name = name
        self.events: List[Dict] = []
        self._last_centers: Dict[int, Point] = {}
        self._crossed_ids: Set[int] = set()
        self.in_count = 0
        self.out_count = 0

    def update(self, tracks: List[TrackedObject]) -> None:
        for track in tracks:
            center = bbox_center(track.bbox)
            if self.line.side(center) == 0:
                continue  # exactly on the line: keep the last off-line position as reference
            prev = self._last_centers.get(track.track_id)
            self._last_centers[track.track_id] = center
            if prev is None or track.track_id in self._crossed_ids:
                continue
            direction = self.line.crossing(prev, center)
            if direction is None:
                continue
            self._crossed_ids.add(track.track_id)
            self.events.append({"line": self.name, "direction": direction, "track_id": track.track_id, "class_name": track.class_name, "x": round(center[0], 1), "y": round(center[1], 1)})
            if direction == "in":
                self.in_count += 1
            else:
                self.out_count += 1


def parse_counting_line(value: Optional[str]) -> Optional[CountingLine]:
    """Parse 'x1,y1,x2,y2'. Returns None when empty; raises ValueError when malformed."""
    if not value or not value.strip():
        return None
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 4:
        raise ValueError("COUNTING_LINE must be 'x1,y1,x2,y2'")
    x1, y1, x2, y2 = (float(p) for p in parts)
    if (x1, y1) == (x2, y2):
        raise ValueError("COUNTING_LINE start and end must differ")
    return CountingLine((x1, y1), (x2, y2))


def parse_counting_lines(value: Optional[str]) -> Dict[str, CountingLine]:
    """Parse 'name:x1,y1,x2,y2;name2:...'. Unnamed entries are called line1, line2, ..."""
    lines: Dict[str, CountingLine] = {}
    if not value or not value.strip():
        return lines
    for i, part in enumerate(value.split(";")):
        part = part.strip()
        if not part:
            continue
        name = f"line{i + 1}"
        if ":" in part:
            name, part = (x.strip() for x in part.split(":", 1))
            if not name:
                raise ValueError("line name must not be empty")
        if name in lines:
            raise ValueError(f"duplicate line name: {name}")
        line = parse_counting_line(part)
        if line is None:
            raise ValueError(f"line {name} has no coordinates")
        lines[name] = line
    return lines
