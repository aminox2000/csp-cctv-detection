"""Email preview and SMTP dispatch helpers."""

from __future__ import annotations

import smtplib
from email.message import EmailMessage
from pathlib import Path

from project.config.settings import Settings


def send_email(
    settings: Settings,
    subject: str,
    body: str,
    recipients: list[str],
    attachments: list[str] | None = None,
) -> dict:
    """Send an email if SMTP is configured; otherwise return a preview-only status."""
    if not settings.smtp_server or not settings.smtp_username or not settings.smtp_password:
        return {
            "sent": False,
            "message": "SMTP configuration missing. Email body generated but not sent.",
            "recipients": recipients,
        }

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = settings.smtp_sender
    message["To"] = ", ".join(recipients)
    message.set_content(body)

    for attachment_path in attachments or []:
        file_path = Path(attachment_path)
        if not file_path.exists():
            continue
        message.add_attachment(
            file_path.read_bytes(),
            maintype="application",
            subtype="octet-stream",
            filename=file_path.name,
        )

    with smtplib.SMTP(settings.smtp_server, settings.smtp_port, timeout=20) as smtp:
        smtp.starttls()
        smtp.login(settings.smtp_username, settings.smtp_password)
        smtp.send_message(message)

    return {"sent": True, "message": "Email sent successfully.", "recipients": recipients}

