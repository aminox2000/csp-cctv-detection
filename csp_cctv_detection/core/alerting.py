from __future__ import annotations

import csv
from collections import Counter, deque
from pathlib import Path
from threading import Lock
from typing import Deque, Dict, List

import cv2

import yaml
from core.constants import DEFAULT_CSV_HEADERS, HAZARD_CLASSES
from core.schemas import AlertRecord
from core.database import DatabaseManager
from core.notifications import EmailNotifier


class AlertManager:
    """Persist screenshots and append structured alarm logs."""

    def __init__(self, alert_dir: Path, csv_path: Path) -> None:
        self.alert_dir = Path(alert_dir)
        self.csv_path = Path(csv_path)
        self.alert_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = Lock()
        self._recent_alerts: Deque[dict] = deque(maxlen=100)
        self._class_counts = Counter({class_name: 0 for class_name in HAZARD_CLASSES})
        self._sub_type_counts: Counter = Counter()
        self._severity_counts: Counter = Counter()
        self._ensure_csv()

        # Load configs for DB & SMTP
        config_path = Path("configs/defaults.yaml")
        db_config = {"enabled": False}
        smtp_config = {"enabled": False}
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}
                db_config = config.get("database", {})
                smtp_config = config.get("smtp", {})

        self.db = DatabaseManager(db_config.get("path", "outputs/alarms_history.sqlite")) if db_config.get("enabled") else None
        self.notifier = EmailNotifier(smtp_config)

    def _ensure_csv(self) -> None:
        if self.csv_path.exists():
            return
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(DEFAULT_CSV_HEADERS)

    def record_alert(self, frame, alert: AlertRecord) -> str:
        timestamp_slug = (
            alert.timestamp.replace(":", "-")
            .replace(" ", "_")
            .replace("/", "-")
        )
        sub_tag = f"_{alert.sub_type}" if alert.sub_type else ""
        filename = (
            f"{timestamp_slug}_{alert.camera_id}_{alert.class_name}"
            f"{sub_tag}_{alert.track_id or 0}.jpg"
        )
        image_path = self.alert_dir / filename

        with self._lock:
            cv2.imwrite(str(image_path), frame)
            alert.image_path = str(image_path)

            with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(alert.to_csv_row())

            self._class_counts[alert.class_name] += 1
            if alert.sub_type:
                self._sub_type_counts[alert.sub_type] += 1
            self._severity_counts[alert.severity] += 1
            
            alert_dict = alert.to_dict()
            self._recent_alerts.appendleft(alert_dict)

            # Insert into database
            if self.db:
                self.db.insert_alarm(alert_dict)
                
        # Send Email Notification for High/Critical out of lock to not block tracking
        if alert.severity in {"HIGH", "CRITICAL"}:
            self.notifier.send_alert(alert_dict, str(image_path))

        return str(image_path)

    def counts(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._class_counts)

    def sub_type_counts(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._sub_type_counts)

    def severity_counts(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._severity_counts)

    def recent_alerts(self, limit: int = 10) -> List[dict]:
        with self._lock:
            return list(self._recent_alerts)[:limit]
