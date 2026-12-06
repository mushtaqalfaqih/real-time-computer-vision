from collections import deque
from dataclasses import dataclass
import time
from typing import Deque


@dataclass
class FrameMetrics:
    latency_ms: float
    fps: float
    rolling_fps: float


class PerformanceMonitor:
    """Tracks per-frame processing latency (ms) and instantaneous + rolling FPS."""

    def __init__(self, window_size: int = 30) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        self.window_size = window_size
        self._frame_times: Deque[float] = deque(maxlen=window_size)
        self._latencies_ms: Deque[float] = deque(maxlen=window_size)
        self._last_start: float | None = None

    def start_frame(self) -> float:
        now = time.perf_counter()
        self._last_start = now
        return now

    def end_frame(self, start_time: float | None = None) -> FrameMetrics:
        now = time.perf_counter()
        begin = start_time if start_time is not None else self._last_start
        if begin is None:
            begin = now

        elapsed_s = max(now - begin, 1e-6)
        latency_ms = elapsed_s * 1000.0
        instant_fps = 1.0 / elapsed_s

        self._latencies_ms.append(latency_ms)
        self._frame_times.append(now)

        if len(self._frame_times) >= 2:
            span_s = max(self._frame_times[-1] - self._frame_times[0], 1e-6)
            rolling_fps = (len(self._frame_times) - 1) / span_s
        else:
            rolling_fps = instant_fps

        return FrameMetrics(
            latency_ms=round(latency_ms, 2),
            fps=round(instant_fps, 2),
            rolling_fps=round(rolling_fps, 2),
        )

    @property
    def average_latency_ms(self) -> float:
        if not self._latencies_ms:
            return 0.0
        return round(sum(self._latencies_ms) / len(self._latencies_ms), 2)
