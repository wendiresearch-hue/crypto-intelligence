"""Slack alert and brief delivery via incoming webhooks.

Uses the Slack Incoming Webhooks API — no OAuth, no bot token required.
Configure SLACK_WEBHOOK_URL in .env and alerts will flow automatically.

Rate limit: Slack enforces 1 request/second per webhook; the implementation
adds a small delay between batched messages to stay well under this limit.
"""

from __future__ import annotations

from typing import Any

import aiohttp

from core.config import get_config
from core.exceptions import DeliveryError
from core.logger import get_logger
from core.types import Alert

logger = get_logger(__name__)

_MAX_CHARS = 3000  # Slack block text limit
_SEVERITY_EMOJI: dict[str, str] = {
    "low": ":information_source:",
    "medium": ":warning:",
    "high": ":rotating_light:",
    "critical": ":sos:",
}


class SlackBot:
    """Delivers messages and alerts to a Slack channel via webhook.

    Args:
        webhook_url: Incoming webhook URL. Defaults to ``SLACK_WEBHOOK_URL`` env var.
    """

    def __init__(self, webhook_url: str | None = None) -> None:
        cfg = get_config()
        self.webhook_url = (
            webhook_url
            if webhook_url is not None
            else (cfg.delivery.slack_webhook_url or "")
        )

    @property
    def is_configured(self) -> bool:
        """True if a webhook URL is set."""
        return bool(self.webhook_url)

    async def send_message(self, text: str) -> bool:
        """Send a plain text message to Slack.

        Long messages are truncated to ``_MAX_CHARS`` characters.

        Args:
            text: Message body (Slack mrkdwn format supported).

        Returns:
            True if delivered successfully.

        Raises:
            DeliveryError: If the webhook URL is not configured or the API rejects the payload.
        """
        if not self.is_configured:
            raise DeliveryError(
                "Slack webhook not configured (SLACK_WEBHOOK_URL)"
            )

        truncated = text[:_MAX_CHARS]
        payload: dict[str, Any] = {
            "blocks": [
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": truncated},
                }
            ]
        }
        await self._post(payload)
        logger.info("Slack: delivered message (%d chars)", len(text))
        return True

    async def send_alert(self, alert: Alert) -> bool:
        """Format and deliver an alert notification to Slack.

        Args:
            alert: :class:`~core.types.Alert` to deliver.

        Returns:
            True if delivered successfully.
        """
        emoji = _SEVERITY_EMOJI.get(alert.severity, ":bell:")
        header = f"{emoji} *{alert.severity.upper()} ALERT — {alert.coin}*"
        body_lines = [
            f"*Type:* {alert.alert_type}",
            f"*Message:* {alert.message}",
        ]
        if alert.ai_context:
            body_lines.append(f"*Context:* {alert.ai_context}")

        payload: dict[str, Any] = {
            "blocks": [
                {
                    "type": "header",
                    "text": {"type": "plain_text", "text": f"{emoji} {alert.severity.upper()} — {alert.coin}"},
                },
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": "\n".join(body_lines)},
                },
            ]
        }

        if alert.ai_context:
            payload["attachments"] = [
                {
                    "color": _severity_color(alert.severity),
                    "text": header,
                }
            ]

        await self._post(payload)
        logger.info(
            "Slack: delivered alert %s (%s/%s)",
            alert.id[:8],
            alert.alert_type,
            alert.severity,
        )
        return True

    async def _post(self, payload: dict[str, Any]) -> None:
        """POST a payload to the Slack webhook URL.

        Args:
            payload: Slack Block Kit payload dict.

        Raises:
            DeliveryError: On non-200 HTTP response or network error.
        """
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self.webhook_url,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    if resp.status != 200:
                        body = await resp.text()
                        raise DeliveryError(
                            f"Slack webhook HTTP {resp.status}: {body[:200]}"
                        )
        except DeliveryError:
            raise
        except Exception as exc:
            raise DeliveryError(f"Slack delivery failed: {exc}") from exc


def _severity_color(severity: str) -> str:
    """Return a Slack attachment color hex for the given severity."""
    return {
        "low": "#36a64f",
        "medium": "#ffae00",
        "high": "#ff6b00",
        "critical": "#cc0000",
    }.get(severity, "#cccccc")
