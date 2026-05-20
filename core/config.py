"""Centralized configuration and environment variable management."""

import os
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


def _mask(value: str) -> str:
    """Return a masked version of a secret string for safe logging/repr."""
    if not value:
        return "<not set>"
    if len(value) <= 8:
        return "***"
    return value[:4] + "***" + value[-2:]


@dataclass
class LLMConfig:
    anthropic_api_key: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", "")
    )
    model_reasoning: str = "claude-sonnet-4-6"
    model_summarization: str = "claude-haiku-4-5-20251001"

    def __repr__(self) -> str:
        return (
            f"LLMConfig(anthropic_api_key={_mask(self.anthropic_api_key)!r}, "
            f"model_reasoning={self.model_reasoning!r}, "
            f"model_summarization={self.model_summarization!r})"
        )


@dataclass
class MarketConfig:
    binance_api_key: str = field(
        default_factory=lambda: os.getenv("BINANCE_API_KEY", "")
    )
    binance_secret: str = field(default_factory=lambda: os.getenv("BINANCE_SECRET", ""))
    coingecko_api_key: str = field(
        default_factory=lambda: os.getenv("COINGECKO_API_KEY", "")
    )
    cmc_api_key: str = field(default_factory=lambda: os.getenv("CMC_API_KEY", ""))

    def __repr__(self) -> str:
        return (
            f"MarketConfig(binance_api_key={_mask(self.binance_api_key)!r}, "
            f"binance_secret={_mask(self.binance_secret)!r}, "
            f"coingecko_api_key={_mask(self.coingecko_api_key)!r}, "
            f"cmc_api_key={_mask(self.cmc_api_key)!r})"
        )


@dataclass
class OnChainConfig:
    etherscan_api_key: str = field(
        default_factory=lambda: os.getenv("ETHERSCAN_API_KEY", "")
    )
    dune_api_key: str = field(default_factory=lambda: os.getenv("DUNE_API_KEY", ""))
    alchemy_api_key: str = field(
        default_factory=lambda: os.getenv("ALCHEMY_API_KEY", "")
    )

    def __repr__(self) -> str:
        return (
            f"OnChainConfig(etherscan_api_key={_mask(self.etherscan_api_key)!r}, "
            f"dune_api_key={_mask(self.dune_api_key)!r}, "
            f"alchemy_api_key={_mask(self.alchemy_api_key)!r})"
        )


@dataclass
class SocialConfig:
    twitter_bearer_token: str = field(
        default_factory=lambda: os.getenv("TWITTER_BEARER_TOKEN", "")
    )
    reddit_client_id: str = field(
        default_factory=lambda: os.getenv("REDDIT_CLIENT_ID", "")
    )
    reddit_client_secret: str = field(
        default_factory=lambda: os.getenv("REDDIT_CLIENT_SECRET", "")
    )
    newsapi_key: str = field(default_factory=lambda: os.getenv("NEWSAPI_KEY", ""))

    def __repr__(self) -> str:
        return (
            f"SocialConfig(twitter_bearer_token={_mask(self.twitter_bearer_token)!r}, "
            f"reddit_client_id={_mask(self.reddit_client_id)!r}, "
            f"reddit_client_secret={_mask(self.reddit_client_secret)!r}, "
            f"newsapi_key={_mask(self.newsapi_key)!r})"
        )


@dataclass
class StorageConfig:
    redis_url: str = field(
        default_factory=lambda: os.getenv("REDIS_URL", "redis://localhost:6379")
    )
    database_url: str = field(
        default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///./crypto_intel.db")
    )
    duckdb_path: str = field(
        default_factory=lambda: os.getenv("DUCKDB_PATH", "./data/timeseries.duckdb")
    )
    chromadb_path: str = field(
        default_factory=lambda: os.getenv("CHROMADB_PATH", "./data/chromadb")
    )


@dataclass
class DeliveryConfig:
    telegram_bot_token: str = field(
        default_factory=lambda: os.getenv("TELEGRAM_BOT_TOKEN", "")
    )
    telegram_chat_id: str = field(
        default_factory=lambda: os.getenv("TELEGRAM_CHAT_ID", "")
    )
    slack_webhook_url: str = field(
        default_factory=lambda: os.getenv("SLACK_WEBHOOK_URL", "")
    )

    def __repr__(self) -> str:
        return (
            f"DeliveryConfig(telegram_bot_token={_mask(self.telegram_bot_token)!r}, "
            f"telegram_chat_id={self.telegram_chat_id!r}, "
            f"slack_webhook_url={_mask(self.slack_webhook_url)!r})"
        )


@dataclass
class SearchConfig:
    tavily_api_key: str = field(default_factory=lambda: os.getenv("TAVILY_API_KEY", ""))

    def __repr__(self) -> str:
        return f"SearchConfig(tavily_api_key={_mask(self.tavily_api_key)!r})"


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    market: MarketConfig = field(default_factory=MarketConfig)
    onchain: OnChainConfig = field(default_factory=OnChainConfig)
    social: SocialConfig = field(default_factory=SocialConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    delivery: DeliveryConfig = field(default_factory=DeliveryConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    debug: bool = field(
        default_factory=lambda: os.getenv("DEBUG", "false").lower() == "true"
    )
    environment: str = field(
        default_factory=lambda: os.getenv("ENVIRONMENT", "development")
    )


# Global singleton
_config: Optional[Config] = None


def get_config() -> Config:
    """Return the global Config singleton, initializing it on first call."""
    global _config
    if _config is None:
        _config = Config()
    return _config
