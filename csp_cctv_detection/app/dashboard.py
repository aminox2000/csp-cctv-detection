from __future__ import annotations

import argparse
import atexit
import json
from pathlib import Path
from threading import Lock
from time import sleep
from typing import Dict, List

import yaml
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

from core.pipeline import DetectionEngine, VideoStreamProcessor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "defaults.yaml"
CAMERAS_PATH = PROJECT_ROOT / "configs" / "cameras.json"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "best.pt"
ALERTS_DIR = PROJECT_ROOT / "alerts"


def load_defaults() -> Dict[str, object]:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_cameras(config_path: Path) -> List[Dict[str, str]]:
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    cameras = payload.get("cameras", [])
    if not cameras:
        raise ValueError("No cameras configured in configs/cameras.json")
    return cameras


class DashboardController:
    def __init__(
        self,
        model_path: Path,
        cameras_path: Path,
        inference_defaults: Dict[str, float],
    ) -> None:
        self.model_path = model_path
        self.inference_defaults = inference_defaults
        self.cameras = load_cameras(cameras_path)
        self.camera_lookup = {camera["id"]: camera for camera in self.cameras}
        self.processors: Dict[str, VideoStreamProcessor] = {}
        self._lock = Lock()

    @property
    def default_camera_id(self) -> str:
        return self.cameras[0]["id"]

    def add_simulation_source(self, file_path: str, filename: str) -> str:
        with self._lock:
            cam_id = f"SIM_{filename}"
            if cam_id not in self.camera_lookup:
                camera_def = {"id": cam_id, "name": f"Simulation: {filename}", "source": file_path}
                self.camera_lookup[cam_id] = camera_def
                self.cameras.append(camera_def)
            return cam_id

    def get_processor(self, camera_id: str) -> VideoStreamProcessor:
        # Graceful fallback: if the requested camera_id doesn't exist (e.g. stale
        # browser cache from a previous simulation), fall back to the default camera
        if camera_id not in self.camera_lookup:
            camera_id = self.default_camera_id

        with self._lock:
            processor = self.processors.get(camera_id)
            if processor is None:
                camera = self.camera_lookup[camera_id]
                import torch
                actual_device = "0" if torch.cuda.is_available() else "cpu"
                engine = DetectionEngine(
                    model_path=self.model_path,
                    camera_id=camera_id,
                    conf_threshold=self.inference_defaults["conf"],
                    iou_threshold=self.inference_defaults["iou"],
                    alert_confidence=self.inference_defaults["alert_conf"],
                    persistence_frames=self.inference_defaults["persistence_frames"],
                    track_iou_threshold=self.inference_defaults["track_iou"],
                    min_box_area_ratio=self.inference_defaults["min_box_area_ratio"],
                    imgsz=640,
                    device=actual_device,
                )
                processor = VideoStreamProcessor(engine=engine, source=camera["source"])
                processor.start_background()
                self.processors[camera_id] = processor
            return processor

    def status(self, camera_id: str) -> Dict[str, object]:
        processor = self.get_processor(camera_id)
        # Use the actual camera_id from the processor (in case of fallback)
        camera_id = processor.engine.camera_id
        camera = self.camera_lookup[camera_id]
        payload = processor.snapshot()
        payload["camera_name"] = camera["name"]
        payload["camera_source"] = camera["source"]
        payload["camera_id"] = camera_id

        recent_alerts = payload.get("recent_alerts", [])
        for alert in recent_alerts:
            if alert.get("image_path"):
                image_name = Path(alert["image_path"]).name
                alert["image_name"] = image_name
                alert["image_url"] = f"/alerts/{image_name}"
        return payload

    def stop_all(self) -> None:
        with self._lock:
            for processor in self.processors.values():
                processor.stop()
            self.processors.clear()


def create_app(args: argparse.Namespace) -> Flask:
    defaults = load_defaults()
    controller = DashboardController(
        model_path=Path(args.model),
        cameras_path=Path(args.cameras),
        inference_defaults=defaults["inference"],
    )

    app = Flask(
        __name__,
        template_folder=str(Path(__file__).parent / "templates"),
        static_folder=str(Path(__file__).parent / "static"),
    )
    app.config["controller"] = controller
    app.config["refresh_ms"] = args.refresh_ms

    @app.route("/")
    def index():
        camera_id = request.args.get("camera_id", controller.default_camera_id)
        controller.get_processor(camera_id)
        return render_template(
            "index.html",
            cameras=controller.cameras,
            default_camera_id=camera_id,
            refresh_ms=app.config["refresh_ms"],
        )

    @app.route("/video_feed")
    def video_feed():
        camera_id = request.args.get("camera_id", controller.default_camera_id)
        processor = controller.get_processor(camera_id)

        def generate():
            while True:
                frame = processor.latest_frame_bytes()
                if frame is None:
                    sleep(0.1)
                    continue
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                )

        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/api/status")
    def api_status():
        camera_id = request.args.get("camera_id", controller.default_camera_id)
        return jsonify(controller.status(camera_id))

    @app.route("/api/cameras")
    def api_cameras():
        return jsonify({"cameras": controller.cameras, "default_camera_id": controller.default_camera_id})

    @app.route("/api/upload", methods=["POST"])
    def api_upload():
        if "file" not in request.files:
            return jsonify({"error": "No file part"}), 400
        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "No selected file"}), 400
            
        uploads_dir = PROJECT_ROOT / "uploads"
        uploads_dir.mkdir(exist_ok=True)
        file_path = uploads_dir / file.filename
        file.save(str(file_path))
        
        cam_id = controller.add_simulation_source(str(file_path), file.filename)
        return jsonify({"camera_id": cam_id, "message": "Simulation ready"})

    @app.route("/api/history")
    def api_history():
        # Quick hack to get the database manager via the first processor's engine
        try:
            if not controller.cameras:
                return jsonify({"history": []})
            processor = controller.get_processor(controller.cameras[0]["id"])
            if processor and processor.engine.alert_manager.db:
                return jsonify({"history": processor.engine.alert_manager.db.get_recent_alarms(100)})
        except Exception:
            pass
        return jsonify({"history": []})

    @app.route("/alerts/<path:filename>")
    def serve_alert_image(filename: str):
        return send_from_directory(ALERTS_DIR, filename)

    atexit.register(controller.stop_all)
    return app


def parse_args() -> argparse.Namespace:
    defaults = load_defaults()
    dashboard_defaults = defaults["dashboard"]
    parser = argparse.ArgumentParser(description="Launch the CSP CCTV monitoring dashboard.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to a YOLOv8 checkpoint.")
    parser.add_argument("--cameras", default=str(CAMERAS_PATH), help="Camera configuration JSON.")
    parser.add_argument("--host", default=dashboard_defaults["host"])
    parser.add_argument("--port", type=int, default=dashboard_defaults["port"])
    parser.add_argument("--refresh-ms", type=int, default=dashboard_defaults["refresh_ms"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(args)
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()

