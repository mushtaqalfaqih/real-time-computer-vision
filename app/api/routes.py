import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

from app.core.detector import Detection, StaticDetectionsDetector
from app.core.line_counter import parse_counting_line, parse_counting_lines
from app.core.pipeline import VisionPipeline
from app.core.roi import RegionOfInterest

DEFAULT_ROI = RegionOfInterest(
    name="default_zone",
    polygon=[(0.0, 0.0), (640.0, 0.0), (640.0, 480.0), (0.0, 480.0)],
)

DEFAULT_PIPELINE = VisionPipeline(
    detector=StaticDetectionsDetector(
        scripted_frames=[
            [
                Detection("car", 0.91, (100.0, 120.0, 220.0, 220.0)),
                Detection("person", 0.87, (300.0, 150.0, 350.0, 260.0)),
            ],
            [
                Detection("car", 0.93, (110.0, 125.0, 230.0, 225.0)),
                Detection("person", 0.89, (305.0, 152.0, 355.0, 262.0)),
            ],
        ]
    ),
    roi=DEFAULT_ROI,
    counting_line=parse_counting_line(os.environ.get("COUNTING_LINE")),
    counting_lines=parse_counting_lines(os.environ.get("COUNTING_LINES")),
)


def handle_api_request(
    method: str,
    path: str,
    body: bytes = b"",
    pipeline: VisionPipeline = DEFAULT_PIPELINE,
) -> Tuple[int, str, str]:
    clean_path = path.split("?", 1)[0]
    upper_method = method.upper()

    if upper_method == "GET" and clean_path == "/health":
        payload = json.dumps({"status": "ok", "service": "real-time-computer-vision"})
        return 200, "application/json; charset=utf-8", payload

    if upper_method == "GET" and clean_path == "/":
        html = (
            "<!doctype html><html><head><meta charset='utf-8'><title>Real-Time CV Dashboard</title></head>"
            "<body><h1>Real-Time Computer Vision</h1>"
            "<p>Use /health, /metrics, or POST /process-frame to inspect detections, ROI counts, FPS, and latency.</p>"
            "</body></html>"
        )
        return 200, "text/html; charset=utf-8", html

    if upper_method == "GET" and clean_path in ("/demo", "/live"):
        page = Path(__file__).resolve().parent.parent / "web" / (clean_path[1:] + ".html")
        if not page.is_file():
            return 404, "application/json; charset=utf-8", json.dumps({"error": "demo page missing"})
        return 200, "text/html; charset=utf-8", page.read_text(encoding="utf-8")

    if upper_method == "POST" and clean_path == "/config":
        try:
            data = json.loads(body.decode("utf-8")) if body else {}
            line = parse_counting_line(data.get("line"))
            lines = parse_counting_lines(data.get("lines"))
            roi = None
            size = data.get("size")
            if size is not None:
                w, h = float(size[0]), float(size[1])
                if w <= 0 or h <= 0:
                    raise ValueError("size must be positive")
                roi = RegionOfInterest(name="frame", polygon=[(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])
        except (ValueError, TypeError, AttributeError, IndexError):
            return 400, "application/json; charset=utf-8", json.dumps({"error": "Invalid line(s), use name:x1,y1,x2,y2;..."})
        pipeline.reset(counting_line=line, counting_lines=lines, roi=roi)
        return 200, "application/json; charset=utf-8", json.dumps({"status": "reset"})

    if upper_method == "GET" and clean_path in ("/events", "/events.csv"):
        events = pipeline.events
        if clean_path == "/events":
            return 200, "application/json; charset=utf-8", json.dumps(events)
        cols = ["time", "frame_index", "video_time", "line", "direction", "track_id", "class_name"]
        rows = [",".join(cols)] + [",".join("" if e.get(c) is None else str(e.get(c)) for c in cols) for e in events]
        return 200, "text/csv; charset=utf-8", "\n".join(rows) + "\n"

    if upper_method == "GET" and clean_path == "/metrics":
        return 200, "application/json; charset=utf-8", json.dumps(pipeline.last_result)

    if upper_method == "POST" and clean_path == "/process-frame":
        parsed: Dict[str, Any] = {}
        if body:
            try:
                parsed = json.loads(body.decode("utf-8"))
            except Exception:
                return 400, "application/json; charset=utf-8", json.dumps({"error": "Invalid JSON body"})

        detections: List[Detection] | None = None
        if isinstance(parsed.get("detections"), list):
            detections = []
            for item in parsed["detections"]:
                if not isinstance(item, dict) or "bbox" not in item or len(item["bbox"]) != 4:
                    return 400, "application/json; charset=utf-8", json.dumps({"error": "Invalid detection item"})
                bbox = tuple(float(v) for v in item["bbox"])
                detections.append(
                    Detection(
                        class_name=str(item.get("class_name", "object")),
                        confidence=float(item.get("confidence", 0.8)),
                        bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
                    )
                )

        vt = parsed.get("video_time")
        video_time = round(float(vt), 2) if isinstance(vt, (int, float)) else None
        result = pipeline.process_frame(frame=parsed.get("frame"), detections=detections, video_time=video_time)
        return 200, "application/json; charset=utf-8", json.dumps(result.to_dict())

    return 404, "application/json; charset=utf-8", json.dumps({"error": "Not found"})
