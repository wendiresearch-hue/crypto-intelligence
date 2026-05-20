"""Alert-triggered mini-reports — brief AI context for each alert."""

from __future__ import annotations

from anthropic.types import TextBlock

from core.config import get_config
from core.logger import get_logger
from core.types import Alert
from intelligence.prompts.analysis_templates import alert_context_prompt

logger = get_logger(__name__)


class AlertReporter:
    """Generates concise AI-context paragraphs for triggered alerts."""

    async def generate_context(self, alert: Alert) -> str:
        """Generate an AI context paragraph for an alert.

        Args:
            alert: The :class:`~core.types.Alert` that triggered.

        Returns:
            Brief (3-5 sentence) context string.
        """
        cfg = get_config()

        try:
            import anthropic

            client = anthropic.Anthropic(api_key=cfg.llm.anthropic_api_key)
            prompt = alert_context_prompt(
                alert.coin, alert.alert_type, alert.trigger_value
            )
            response = client.messages.create(
                model=cfg.llm.model_summarization,
                max_tokens=512,
                messages=[{"role": "user", "content": prompt}],
            )
            context = next(
                (b.text for b in response.content if isinstance(b, TextBlock)), ""
            )
            logger.info(
                "Alert context generated for %s/%s", alert.coin, alert.alert_type
            )
            return context
        except Exception as exc:
            logger.error("AlertReporter.generate_context failed: %s", exc)
            return f"Alert triggered: {alert.message}"
