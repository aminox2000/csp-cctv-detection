import sqlite3
import logging
from pathlib import Path
from typing import Dict, List, Any

class DatabaseManager:
    def __init__(self, db_path: str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        query = """
        CREATE TABLE IF NOT EXISTS alarms (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            camera_id TEXT NOT NULL,
            class_name TEXT NOT NULL,
            sub_type TEXT,
            severity TEXT NOT NULL,
            severity_score REAL,
            confidence REAL,
            track_id INTEGER,
            image_path TEXT
        )
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(query)
                conn.commit()
        except Exception as e:
            logging.error(f"Failed to initialize database at {self.db_path}: {e}")

    def insert_alarm(self, alarm_data: Dict[str, Any]) -> int:
        query = """
        INSERT INTO alarms (
            timestamp, camera_id, class_name, sub_type, severity, 
            severity_score, confidence, track_id, image_path
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        values = (
            alarm_data.get("timestamp"),
            alarm_data.get("camera_id"),
            alarm_data.get("class_name"),
            alarm_data.get("sub_type"),
            alarm_data.get("severity", "INFO"),
            alarm_data.get("severity_score", 0.0),
            alarm_data.get("confidence", 0.0),
            alarm_data.get("track_id"),
            alarm_data.get("image_path")
        )
        
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(query, values)
                conn.commit()
                return cursor.lastrowid
        except Exception as e:
            logging.error(f"Failed to insert alarm into database: {e}")
            return -1

    def get_recent_alarms(self, limit: int = 50) -> List[Dict[str, Any]]:
        query = """
        SELECT id, timestamp, camera_id, class_name, sub_type, severity, 
               severity_score, confidence, track_id, image_path 
        FROM alarms 
        ORDER BY timestamp DESC LIMIT ?
        """
        results = []
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(query, (limit,))
                for row in cursor.fetchall():
                    results.append(dict(row))
        except Exception as e:
            logging.error(f"Failed to fetch alarms from database: {e}")
        return results
