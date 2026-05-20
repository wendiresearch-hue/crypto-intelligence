"""Service registry — lightweight dependency injection container."""

from typing import Any, Callable, TypeVar

T = TypeVar("T")

_registry: dict[str, Any] = {}


def register(name: str, instance: Any) -> None:
    """Register a service instance under a given name.

    Args:
        name: Unique key used to retrieve the service later.
        instance: The service object to register.
    """
    _registry[name] = instance


def resolve(name: str) -> Any:
    """Retrieve a registered service by name.

    Args:
        name: The key used when the service was registered.

    Returns:
        The registered service instance.

    Raises:
        KeyError: If no service is registered under ``name``.
    """
    if name not in _registry:
        raise KeyError(f"Service '{name}' is not registered.")
    return _registry[name]


def register_factory(name: str, factory: Callable[[], T]) -> None:
    """Register a factory function that creates the service on first resolve.

    Args:
        name: Unique key for the service.
        factory: Zero-argument callable that returns the service instance.
    """
    _lazy: dict[str, Any] = {"instance": None}

    def lazy_resolve() -> T:
        if _lazy["instance"] is None:
            _lazy["instance"] = factory()
        return _lazy["instance"]

    _registry[name] = lazy_resolve


def clear() -> None:
    """Remove all registered services (useful in tests)."""
    _registry.clear()
