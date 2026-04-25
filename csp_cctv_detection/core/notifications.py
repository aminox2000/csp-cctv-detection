import smtplib
from email.message import EmailMessage
import logging
from pathlib import Path
from typing import Dict, Any


def _detect_image_type(data: bytes) -> str:
    """Detect image type from magic bytes (replaces deprecated imghdr)."""
    if data[:8] == b'\x89PNG\r\n\x1a\n':
        return 'png'
    if data[:2] == b'\xff\xd8':
        return 'jpeg'
    if data[:4] == b'RIFF' and data[8:12] == b'WEBP':
        return 'webp'
    return 'jpeg'

class EmailNotifier:
    def __init__(self, smtp_config: Dict[str, Any]):
        self.enabled = smtp_config.get("enabled", False)
        self.host = smtp_config.get("host", "")
        self.port = smtp_config.get("port", 587)
        self.user = smtp_config.get("user", "")
        self.password = smtp_config.get("password", "")
        self.recipient = smtp_config.get("recipient", "")

    def send_alert(self, alarm_data: Dict[str, Any], image_path: str = None) -> bool:
        if not self.enabled:
            return False

        try:
            msg = EmailMessage()
            msg['Subject'] = f"[NOOR CCTV] {alarm_data.get('severity', 'ALARM')} Alert - {alarm_data.get('class_name', 'Incident')}"
            msg['From'] = self.user
            msg['To'] = self.recipient

            content = f"""
            🚨 CSP Safety Analytics Alert 🚨
            
            An incident has been detected on the CCTV monitoring system.
            
            Camera ID: {alarm_data.get('camera_id')}
            Timestamp: {alarm_data.get('timestamp')}
            Class: {alarm_data.get('class_name')}
            Sub-type: {alarm_data.get('sub_type', 'N/A')}
            Severity: {alarm_data.get('severity')} (Score: {alarm_data.get('severity_score', 0):.2f})
            Confidence: {alarm_data.get('confidence', 0):.2f}
            Track ID: {alarm_data.get('track_id')}
            
            Please check the dashboard immediately for live feeds.
            """
            msg.set_content(content)

            if image_path and Path(image_path).exists():
                with open(image_path, 'rb') as f:
                    img_data = f.read()
                # Determine image type
                img_type = _detect_image_type(img_data)
                msg.add_attachment(img_data, maintype='image', subtype=img_type, filename=Path(image_path).name)

            with smtplib.SMTP(self.host, self.port) as server:
                server.starttls()
                server.login(self.user, self.password)
                server.send_message(msg)

            logging.info(f"Email alert sent successfully to {self.recipient}")
            return True

        except Exception as e:
            logging.error(f"Failed to send email alert: {e}")
            return False
