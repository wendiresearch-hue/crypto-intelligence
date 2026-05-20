"""Text → vector embeddings using sentence-transformers."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from core.logger import get_logger

logger = get_logger(__name__)

_DEFAULT_MODEL = "all-MiniLM-L6-v2"
_model_cache: dict[str, object] = {}


def get_model(model_name: str = _DEFAULT_MODEL):
    """Load (and cache) a sentence-transformers model.

    Args:
        model_name: HuggingFace model name.

    Returns:
        Loaded ``SentenceTransformer`` instance.
    """
    if model_name not in _model_cache:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers not installed — run: pip install sentence-transformers"
            ) from exc
        logger.info("Loading embedding model: %s", model_name)
        _model_cache[model_name] = SentenceTransformer(model_name)
    return _model_cache[model_name]


def embed(texts: Sequence[str], model_name: str = _DEFAULT_MODEL) -> np.ndarray:
    """Embed a list of texts into dense vectors.

    Args:
        texts: List of strings to embed.
        model_name: sentence-transformers model to use.

    Returns:
        2-D numpy array of shape ``(len(texts), embedding_dim)``.
    """
    model = get_model(model_name)
    embeddings = model.encode(
        list(texts), show_progress_bar=False, convert_to_numpy=True
    )
    return np.array(embeddings)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two embedding vectors.

    Args:
        a: First embedding vector.
        b: Second embedding vector.

    Returns:
        Cosine similarity score in [-1, +1].
    """
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))
