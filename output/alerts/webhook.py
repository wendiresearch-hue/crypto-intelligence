"""Generic webhook and Slack delivery."""

from __future__ import annotations

import aiohttp

from core.config import get_config
from core.exceptions import DeliveryError
from core.logger import get_logger
from core.types import Alert

logger = get_logger(__name__)


class WebhookDelivery:
    """Sends payloads to a generic webhook URL or Slack incoming webhook."""

    def __init__(self, webhook_url: str | None = None) -> None:
        cfg = get_config()
        self.webhook_url = webhook_url or cfg.delivery.slack_webhook_url

    async def send(self, payload: dict) -> bool:
        """POST a JSON payload to the webhook URL.

        Args:
            payload: Dict to send as JSON body.

        Returns:
            True if the webhook returned HTTP 200.
        """
        if not self.webhook_url:
            raise DeliveryError("No webhook URL configured (SLACK_WEBHOOK_URL)")

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(self.webhook_url, json=payload) as resp:
                    if resp.status not in (200, 204):
                        body = await resp.text()
                        raise DeliveryError(f"Webhook error {resp.status}: {body}")
            logger.info("Webhook payload delivered to %s", self.webhook_url[:40])
            return True
        except DeliveryError:
            raise
        except Exception as exc:
            raise DeliveryError(f"Webhook send failed: {exc}") from exc

    async def send_slack_alert(self, alert: Alert) -> bool:
        """Format and deliver an alert as a Slack block message.

        Args:
            alert: :class:`~core.types.Alert` to deliver.

        Returns:
            True if delivered.
        """
        color = {
            "low": "#36a64f",
            "medium": "#ffcc00",
            "high": "#ff9900",
            "critical": "#ff0000",
        }.get(alert.severity, "#cccccc")
        payload = {
            "attachments": [
                {
                    "color": color,
                    "title": f"{alert.severity.upper()} ALERT — {alert.coin}",
                    "text": alert.message,
                    "fields": [
                        {"title": "Type", "value": alert.alert_type, "short": True},
                        {
                            "title": "Trigger",
                            "value": str(alert.trigger_value),
                            "short": True,
                        },
                    ],
                    "footer": "CryptoMind Intelligence System",
                    "ts": int(alert.timestamp.timestamp()),
                }
            ]
        }
        if alert.ai_context:
            attachment = payload["attachments"][0]
            attachment["footer_icon"] = ""
            attachment["text"] = (
                str(attachment["text"]) + f"\n\n_Context: {alert.ai_context}_"
            )

        return await self.send(payload)
