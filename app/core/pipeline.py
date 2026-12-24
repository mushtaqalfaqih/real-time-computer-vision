import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List

from app.core.detector import BaseDetector, Detection
from app.core.line_counter import CountingLine, LineCounter
from app.core.roi import RegionOfInterest
from app.core.telemetry import PerformanceMonitor
from app.core.tracker_counter import ObjectTrackerCounter, TrackedObject


@dataclass
class FrameAnalysisResult:
    frame_index: int
    detections_count: int
    tracks: List[Dict[str, Any]]
    total_counted: int
    counts_by_class: Dict[str, int]
    latency_ms: float
    fps: float
    rolling_fps: float
    line_in: int = 0
    line_out: int = 0
    lines: Dict[str, Dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VisionPipeline:
    def __init__(
        self,
        detector: BaseDetector,
        roi: RegionOfInterest | None = None,
        iou_threshold: float = 0.3,
        window_size: int = 30,
        counting_line: CountingLine | None = None,
        counting_lines: Dict[str, CountingLine] | None = None,
    ) -> None:
        self.detector = detector
        self.roi = roi
        self._iou_threshold = iou_threshold
        self._window_size = window_size
        self.tracker_counter = ObjectTrackerCounter(iou_threshold=iou_threshold, roi=roi)
        self.monitor = PerformanceMonitor(window_size=window_size)
        self.line_counters = self._make_counters(counting_line, counting_lines)
        self._frame_index = 0
        self._last_result: FrameAnalysisResult | None = None
        self.events: List[Dict[str, Any]] = []

    @staticmethod
    def _make_counters(counting_line, counting_lines) -> Dict[str, LineCounter]:
        lines: Dict[str, CountingLine] = dict(counting_lines or {})
        if counting_line is not None:
            lines.setdefault("default", counting_line)
        return {name: LineCounter(line, name) for name, line in lines.items()}

    def reset(
        self,
        counting_line: CountingLine | None = None,
        counting_lines: Dict[str, CountingLine] | None = None,
        roi: RegionOfInterest | None = None,
    ) -> None:
        if roi is not None:
            self.roi = roi
        self.tracker_counter = ObjectTrackerCounter(iou_threshold=self._iou_threshold, roi=self.roi)
        self.monitor = PerformanceMonitor(window_size=self._window_size)
        self.events = []
        self.line_counters = self._make_counters(counting_line, counting_lines)
        self._frame_index = 0
        self._last_result = None

    def process_frame(
        self,
        frame: Any = None,
        detections: List[Detection] | None = None,
        video_time: float | None = None,
    ) -> FrameAnalysisResult:
        t0 = self.monitor.start_frame()
        raw_detections = detections if detections is not None else self.detector.detect(frame)
        tracked: List[TrackedObject] = self.tracker_counter.update(raw_detections)
        for counter in self.line_counters.values():
            before = len(counter.events)
            counter.update(tracked)
            for ev in counter.events[before:]:
                if len(self.events) < 10000:
                    self.events.append(dict(ev, frame_index=self._frame_index + 1, time=round(time.time(), 3), video_time=video_time))
        metrics = self.monitor.end_frame(t0)

        self._frame_index += 1
        serialized_tracks = [
            {
                "track_id": item.track_id,
                "class_name": item.class_name,
                "confidence": item.confidence,
                "bbox": list(item.bbox),
                "in_roi": item.in_roi,
                "counted": item.counted,
            }
            for item in tracked
        ]
        result = FrameAnalysisResult(
            frame_index=self._frame_index,
            detections_count=len(raw_detections),
            tracks=serialized_tracks,
            total_counted=self.tracker_counter.total_counted,
            counts_by_class=self.tracker_counter.counts_by_class,
            latency_ms=metrics.latency_ms,
            fps=metrics.fps,
            rolling_fps=metrics.rolling_fps,
            line_in=sum(c.in_count for c in self.line_counters.values()),
            line_out=sum(c.out_count for c in self.line_counters.values()),
            lines={n: {"in": c.in_count, "out": c.out_count} for n, c in self.line_counters.items()},
        )
        self._last_result = result
        return result

    def process_stream(self, frames: Iterable[Any]) -> List[FrameAnalysisResult]:
        return [self.process_frame(frame) for frame in frames]

    @property
    def last_result(self) -> Dict[str, Any]:
        if self._last_result is None:
            return {
                "frame_index": 0,
                "detections_count": 0,
                "tracks": [],
                "total_counted": self.tracker_counter.total_counted,
                "counts_by_class": self.tracker_counter.counts_by_class,
                "latency_ms": 0.0,
                "fps": 0.0,
                "rolling_fps": 0.0,
                "line_in": 0,
                "line_out": 0,
                "lines": {},
                "average_latency_ms": self.monitor.average_latency_ms,
            }
        data = self._last_result.to_dict()
        data["average_latency_ms"] = self.monitor.average_latency_ms
        return data
