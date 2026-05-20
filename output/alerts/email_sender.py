"""Email delivery for alerts and market briefs via SMTP.

Uses Python stdlib ``smtplib`` (no extra dependencies).  Supports TLS
(port 587 STARTTLS) and SSL (port 465) connections.

Required environment variables:
  EMAIL_SMTP_HOST    — SMTP server hostname
  EMAIL_SMTP_PORT    — Port (default 587)
  EMAIL_USERNAME     — SMTP login username
  EMAIL_PASSWORD     — SMTP login password
  EMAIL_FROM         — Sender address
  EMAIL_TO           — Recipient address (or comma-separated list)
"""

from __future__ import annotations

import asyncio
import smtplib
import ssl
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from core.exceptions import DeliveryError
from core.logger import get_logger
from core.types import Alert

logger = get_logger(__name__)


class EmailSender:
    """Sends HTML / plain-text emails via SMTP.

    Args:
        smtp_host: SMTP server hostname.  Defaults to ``EMAIL_SMTP_HOST`` env var.
        smtp_port: SMTP port.  Defaults to ``EMAIL_SMTP_PORT`` env var or 587.
        username: SMTP login.  Defaults to ``EMAIL_USERNAME`` env var.
        password: SMTP password.  Defaults to ``EMAIL_PASSWORD`` env var.
        from_addr: Sender address.  Defaults to ``EMAIL_FROM`` env var.
        to_addrs: Recipient(s).  Defaults to ``EMAIL_TO`` env var.
    """

    def __init__(
        self,
        smtp_host: str | None = None,
        smtp_port: int | None = None,
        username: str | None = None,
        password: str | None = None,
        from_addr: str | None = None,
        to_addrs: str | list[str] | None = None,
    ) -> None:
        import os

        self.smtp_host: str = smtp_host or os.getenv("EMAIL_SMTP_HOST") or ""
        self.smtp_port: int = smtp_port or int(os.getenv("EMAIL_SMTP_PORT") or "587")
        self.username: str = username or os.getenv("EMAIL_USERNAME") or ""
        self.password: str = password or os.getenv("EMAIL_PASSWORD") or ""
        self.from_addr: str = from_addr or os.getenv("EMAIL_FROM") or ""

        raw_to: str | list[str] = to_addrs if to_addrs is not None else (os.getenv("EMAIL_TO") or "")
        if isinstance(raw_to, list):
            self.to_addrs = raw_to
        else:
            self.to_addrs = [addr.strip() for addr in raw_to.split(",") if addr.strip()]

    @property
    def is_configured(self) -> bool:
        """True if all required SMTP settings are present."""
        return bool(
            self.smtp_host
            and self.username
            and self.password
            and self.from_addr
            and self.to_addrs
        )

    async def send_message(self, subject: str, body: str, html: bool = False) -> bool:
        """Send an email message asynchronously.

        Runs the synchronous ``smtplib`` call in a thread pool so the
        event loop remains unblocked.

        Args:
            subject: Email subject line.
            body: Email body (plain text or HTML).
            html: If True, send as ``text/html``; otherwise ``text/plain``.

        Returns:
            True if delivered successfully.

        Raises:
            DeliveryError: If SMTP settings are missing or the send fails.
        """
        if not self.is_configured:
            raise DeliveryError(
                "Email not configured — set EMAIL_SMTP_HOST, EMAIL_USERNAME, "
                "EMAIL_PASSWORD, EMAIL_FROM, EMAIL_TO in .env"
            )
        await asyncio.to_thread(self._send_sync, subject, body, html)
        logger.info("Email: delivered '%s' to %s", subject, self.to_addrs)
        return True

    async def send_alert(self, alert: Alert) -> bool:
        """Format and deliver an alert notification via email.

        Args:
            alert: :class:`~core.types.Alert` to deliver.

        Returns:
            True if delivered.
        """
        subject = f"[{alert.severity.upper()}] CryptoMind Alert — {alert.coin}: {alert.alert_type}"
        lines = [
            f"Alert Type: {alert.alert_type}",
            f"Coin: {alert.coin}",
            f"Severity: {alert.severity}",
            f"Message: {alert.message}",
            f"Trigger Value: {alert.trigger_value}",
            f"Threshold: {alert.threshold}",
        ]
        if alert.ai_context:
            lines.append(f"\nAI Context:\n{alert.ai_context}")

        return await self.send_message(subject, "\n".join(lines))

    def _send_sync(self, subject: str, body: str, html: bool) -> None:
        """Synchronous SMTP send (runs in thread pool).

        Args:
            subject: Email subject.
            body: Email body.
            html: Send as HTML if True.

        Raises:
            DeliveryError: On SMTP authentication or connection errors.
        """
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = self.from_addr
        msg["To"] = ", ".join(self.to_addrs)

        mime_type = "html" if html else "plain"
        msg.attach(MIMEText(body, mime_type, "utf-8"))

        try:
            context = ssl.create_default_context()
            if self.smtp_port == 465:
                # Direct SSL connection
                with smtplib.SMTP_SSL(self.smtp_host, self.smtp_port, context=context) as smtp:
                    smtp.login(self.username, self.password)
                    smtp.sendmail(self.from_addr, self.to_addrs, msg.as_string())
            else:
                # STARTTLS (port 587)
                with smtplib.SMTP(self.smtp_host, self.smtp_port) as smtp:
                    smtp.ehlo()
                    smtp.starttls(context=context)
                    smtp.ehlo()
                    smtp.login(self.username, self.password)
                    smtp.sendmail(self.from_addr, self.to_addrs, msg.as_string())
        except smtplib.SMTPAuthenticationError as exc:
            raise DeliveryError(f"SMTP authentication failed: {exc}") from exc
        except smtplib.SMTPException as exc:
            raise DeliveryError(f"SMTP error: {exc}") from exc
        except Exception as exc:
            raise DeliveryError(f"Email delivery failed: {exc}") from exc
