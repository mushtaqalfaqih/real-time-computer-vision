import argparse
import sys

from app.core.detector import Detection, StaticDetectionsDetector, YoloDetectorAdapter
from app.core.line_counter import parse_counting_line
from app.core.pipeline import VisionPipeline


def simulated_frames(n: int):
    """A person walking down across y=240, plus a car walking up across it."""
    frames = []
    for i in range(n):
        py = 150 + i * 12
        cy = 330 - i * 12
        frames.append([
            Detection("person", 0.9, (100, py, 160, py + 60)),
            Detection("car", 0.9, (400, cy, 500, cy + 60)),
        ])
    return frames


def video_frames(source: str):
    try:
        import cv2
    except ImportError:
        sys.exit("OpenCV (cv2) is not installed. Use --simulate or install opencv-python.")
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        sys.exit(f"Cannot open video source: {source}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the vision pipeline on a video or a simulation.")
    ap.add_argument("--source", help="video path or camera index (needs OpenCV)")
    ap.add_argument("--simulate", type=int, metavar="N", help="run N scripted frames, no OpenCV needed")
    ap.add_argument("--detector", choices=["static", "yolo"], default="static")
    ap.add_argument("--line", default="0,240,640,240", help="counting line x1,y1,x2,y2")
    ap.add_argument("--model", default="yolov8n.pt")
    args = ap.parse_args()

    if args.simulate:
        detector = StaticDetectionsDetector(simulated_frames(args.simulate))
        source = [None] * args.simulate
    elif args.source:
        if args.detector != "yolo":
            sys.exit("--source needs --detector yolo (static detector only works with --simulate)")
        detector = YoloDetectorAdapter(model_path=args.model)
        source = video_frames(args.source)
    else:
        ap.error("give --simulate N or --source PATH")

    pipeline = VisionPipeline(detector=detector, counting_line=parse_counting_line(args.line))
    result = None
    for frame in source:
        result = pipeline.process_frame(frame)
        print(
            f"frame {result.frame_index:>4} | det {result.detections_count} | "
            f"counted {result.total_counted} | in {result.line_in} out {result.line_out} | "
            f"{result.rolling_fps:.1f} fps"
        )

    if result is None:
        print("No frames processed.")
        return
    print("--- summary ---")
    print(f"frames: {result.frame_index}")
    print(f"unique objects: {result.total_counted} {result.counts_by_class}")
    print(f"line in: {result.line_in}  out: {result.line_out}")
    print(f"avg latency: {pipeline.monitor.average_latency_ms:.2f} ms")


if __name__ == "__main__":
    main()
