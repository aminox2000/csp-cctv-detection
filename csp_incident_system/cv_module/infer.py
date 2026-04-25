"""Inference script for video files or CCTV/RTSP streams."""

from __future__ import annotations

import argparse

from project.config.settings import get_settings
from project.pipeline import IncidentResponsePipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CSP incident detection on a video source.")
    parser.add_argument("--source", type=str, required=True, help="Path to the video file or stream URL.")
    parser.add_argument("--camera-id", type=str, default="", help="Camera identifier.")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional limit for quick tests.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    pipeline = IncidentResponsePipeline(settings)
    result = pipeline.run_full_workflow(
        video_path=args.source,
        camera_id=args.camera_id or settings.default_camera_id,
        max_frames=args.max_frames or None,
    )
    if result is None:
        print("No incident detected.")
        return
    print(result.to_dict())


if __name__ == "__main__":
    main()

