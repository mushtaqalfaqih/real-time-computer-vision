# Real-Time Computer Vision (`real-time-computer-vision`)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![Status](https://img.shields.io/badge/Status-Active%20Development-2ea44f)
![License](https://img.shields.io/badge/License-MIT-blue)

Modular system for object detection, multi-object tracking, ROI-based counting, and real-time performance telemetry (`FPS` & `Latency`) with API exposure.

## Planned & Core Capabilities
- **Object Detection & Tracking:** Pluggable detector/tracker architecture designed for YOLO/PyTorch backends and lightweight/testable local pipelines.
- **ROI & Object Counting:** Polygon/bounding Region of Interest (`ROI`) filtering and unique track counting.
- **Performance Telemetry:** Per-frame and rolling `FPS` and `Latency` (ms) tracking.
- **API & Visualization:** Service endpoints and result inspection layer.
- **Containerization:** Ready for Docker deployment alongside local Termux/Python development.
