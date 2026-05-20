"""Custom exception hierarchy for the crypto-intel system."""


class CryptoIntelError(Exception):
    """Base exception for all crypto-intel errors."""


# --- Ingestion layer ---


class IngestionError(CryptoIntelError):
    """Raised when a data collector fails to retrieve data."""


class RateLimitError(IngestionError):
    """Raised when an external API returns a rate-limit response (429)."""


class APIAuthError(IngestionError):
    """Raised when API credentials are missing or invalid."""


class DataNotFoundError(IngestionError):
    """Raised when the requested resource does not exist on the remote."""


# --- Processing layer ---


class ProcessingError(CryptoIntelError):
    """Raised when data normalization or signal computation fails."""


class SchemaValidationError(ProcessingError):
    """Raised when incoming data does not conform to the expected schema."""


# --- Intelligence layer ---


class IntelligenceError(CryptoIntelError):
    """Raised when an AI agent fails to produce a valid response."""


class InsufficientDataError(IntelligenceError):
    """Raised when there is not enough data to produce a meaningful analysis."""


# --- Storage layer ---


class StorageError(CryptoIntelError):
    """Raised when a read/write operation against any storage backend fails."""


class CacheError(StorageError):
    """Raised when the Redis cache is unavailable or returns an unexpected value."""


# --- Output / delivery layer ---


class DeliveryError(CryptoIntelError):
    """Raised when a report or alert cannot be delivered to the target channel."""


class ConfigurationError(CryptoIntelError):
    """Raised when required configuration values are missing or invalid."""
