"""BaseAgent — abstract base for all intelligence agents.

Design constraints:
- _call_llm() is synchronous (kept for tests and non-async contexts).
- _acall_llm() wraps _call_llm in asyncio.to_thread() so async agent.run()
  methods do not block the event loop — this is what makes asyncio.gather()
  in the Coordinator achieve real concurrency.
- _error_output() gives every subclass a consistent, clean error path.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

import anthropic

from core.config import get_config
from core.logger import get_logger
from core.types import AgentOutput


class BaseAgent(ABC):
    """All intelligence agents inherit from this class."""

    def __init__(self, model: str | None = None) -> None:
        cfg = get_config()
        self.client = anthropic.Anthropic(api_key=cfg.llm.anthropic_api_key)
        self.model = model or cfg.llm.model_reasoning
        self.logger = get_logger(self.__class__.__name__)

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def system_prompt(self) -> str:
        """Return the system prompt for this agent."""

    @abstractmethod
    async def run(self, **kwargs: Any) -> AgentOutput:
        """Execute the agent's primary task.

        Returns:
            Structured :class:`~core.types.AgentOutput`.
        """

    # ------------------------------------------------------------------
    # LLM call helpers
    # ------------------------------------------------------------------

    def _call_llm(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int = 4096,
    ) -> anthropic.types.Message:
        """Synchronous Anthropic API call.

        Kept for testing and non-async use cases.  In production async code
        always prefer :meth:`_acall_llm` to avoid blocking the event loop.

        Args:
            messages: Conversation history in Anthropic format.
            tools: Optional tool definitions.
            max_tokens: Maximum response tokens.

        Returns:
            Anthropic ``Message`` response object.
        """
        call_kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": self.system_prompt,
            "messages": messages,
        }
        if tools:
            call_kwargs["tools"] = tools
        return self.client.messages.create(**call_kwargs)

    async def _acall_llm(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int = 4096,
    ) -> anthropic.types.Message:
        """Async wrapper around the blocking Anthropic API call.

        Runs :meth:`_call_llm` inside ``asyncio.to_thread()`` so the event
        loop remains unblocked.  This is the call that agents should use
        inside their ``async def run()`` methods so that
        ``asyncio.gather()`` in the Coordinator achieves true concurrency.

        asyncio.to_thread requires Python >= 3.9.

        Args:
            messages: Conversation history in Anthropic format.
            tools: Optional tool definitions.
            max_tokens: Maximum response tokens.

        Returns:
            Anthropic ``Message`` response object.
        """
        return await asyncio.to_thread(self._call_llm, messages, tools, max_tokens)

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    def _build_output(
        self,
        content: dict,
        confidence: float = 0.0,
        sources: list[str] | None = None,
    ) -> AgentOutput:
        """Wrap content in a standardised AgentOutput envelope.

        Args:
            content: Agent-specific result payload.
            confidence: Confidence score in [0, 1].
            sources: List of data source identifiers.

        Returns:
            Populated :class:`~core.types.AgentOutput`.
        """
        return AgentOutput(
            agent_name=self.__class__.__name__,
            timestamp=datetime.now(timezone.utc),
            content=content,
            confidence=float(max(0.0, min(1.0, confidence))),
            sources=sources or [],
        )

    def _error_output(self, exc: Exception) -> AgentOutput:
        """Return a standardised error AgentOutput.

        All subclasses should call this in their except blocks rather than
        constructing AgentOutput directly — avoids the ``__import__`` antipattern
        and ensures consistent error envelopes across the intelligence layer.

        Args:
            exc: The exception that caused the failure.

        Returns:
            AgentOutput with no content, confidence=0.0, and the error in
            ``errors``.
        """
        self.logger.error("%s failed: %s", self.__class__.__name__, exc)
        return AgentOutput(
            agent_name=self.__class__.__name__,
            timestamp=datetime.now(timezone.utc),
            errors=[str(exc)],
        )
