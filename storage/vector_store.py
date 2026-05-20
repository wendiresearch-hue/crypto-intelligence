"""ChromaDB vector store for semantic search over historical setups."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core.config import get_config
from core.exceptions import StorageError
from core.logger import get_logger

logger = get_logger(__name__)


class VectorStore:
    """ChromaDB-backed semantic search store."""

    COLLECTION_NAME = "market_setups"

    def __init__(self, persist_dir: str | None = None) -> None:
        cfg = get_config()
        self.persist_dir = persist_dir or cfg.storage.chromadb_path
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = None
        self._collection = None

    def _get_collection(self):
        if self._collection is None:
            try:
                import chromadb  # type: ignore[import-untyped]
            except ImportError as exc:
                raise StorageError(
                    "chromadb not installed — run: pip install chromadb"
                ) from exc

            self._client = chromadb.PersistentClient(path=self.persist_dir)
            self._collection = self._client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info("ChromaDB collection '%s' ready", self.COLLECTION_NAME)
        return self._collection

    async def add(self, text: str, metadata: dict[str, Any]) -> None:
        """Add a document to the vector store.

        Args:
            text: The text to embed and store.
            metadata: Structured metadata stored alongside the embedding.
        """
        import uuid

        try:
            col = self._get_collection()
            doc_id = str(uuid.uuid4())
            col.add(documents=[text], metadatas=[metadata], ids=[doc_id])
            logger.debug("VectorStore: added doc %s", doc_id)
        except Exception as exc:
            raise StorageError(f"VectorStore.add failed: {exc}") from exc

    async def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Search for semantically similar documents.

        Args:
            query: Natural language search query.
            top_k: Number of results to return.

        Returns:
            List of dicts with ``text``, ``metadata``, ``distance`` keys.
        """
        try:
            col = self._get_collection()
            results = col.query(query_texts=[query], n_results=top_k)
            docs = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]
            return [
                {"text": d, "metadata": m, "distance": dist}
                for d, m, dist in zip(docs, metas, distances)
            ]
        except Exception as exc:
            logger.error("VectorStore.search failed: %s", exc)
            return []

    def delete_collection(self) -> None:
        """Drop and recreate the collection (useful in tests)."""
        if self._client:
            self._client.delete_collection(self.COLLECTION_NAME)
            self._collection = None
