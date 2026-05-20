"""Optional Celery task queue definitions."""

from __future__ import annotations

from core.logger import get_logger

logger = get_logger(__name__)


def get_celery_app():
    """Create and return a Celery application instance.

    Returns:
        Configured Celery app, or raises ImportError if Celery is not installed.
    """
    try:
        from celery import Celery  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "celery not installed — run: pip install celery[redis]"
        ) from exc

    from core.config import get_config

    cfg = get_config()

    app = Celery(
        "crypto_intel",
        broker=cfg.storage.redis_url,
        backend=cfg.storage.redis_url,
    )
    app.conf.update(
        task_serializer="json",
        accept_content=["json"],
        result_serializer="json",
        timezone="UTC",
        enable_utc=True,
        task_track_started=True,
        worker_prefetch_multiplier=1,
    )
    return app


# Only define tasks if Celery is available
try:
    celery_app = get_celery_app()

    @celery_app.task(name="tasks.run_pipeline")
    def run_pipeline_task(symbols: list[str]) -> dict:
        """Celery task: run the ETL pipeline for given symbols."""
        import asyncio

        from processing.pipeline import Pipeline

        pipeline = Pipeline()
        results = asyncio.run(pipeline.run(symbols))
        return {"symbols": symbols, "count": len(results)}

    @celery_app.task(name="tasks.run_deep_dive")
    def run_deep_dive_task(coin: str) -> dict:
        """Celery task: generate a deep-dive report for a coin."""
        import asyncio

        from output.reporters.deep_dive import DeepDiveReporter

        reporter = DeepDiveReporter()
        report = asyncio.run(reporter.analyze(coin))
        return {"coin": coin, "report": report}

except ImportError:
    logger.info("Celery not installed — task queue disabled")
