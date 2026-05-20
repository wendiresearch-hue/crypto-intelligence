"""Whitepaper parser — download PDFs and extract summarizable text."""

import io
from typing import Any

import aiohttp

from core.exceptions import IngestionError
from core.types import CollectionResult
from ingestion.base import BaseCollector


class WhitepaperCollector(BaseCollector):
    """Downloads and parses PDF whitepapers from URLs."""

    async def fetch(self, url: str = "", **kwargs: Any) -> CollectionResult:
        """Download and extract text from a whitepaper PDF.

        Args:
            url: Direct URL to a PDF file.

        Returns:
            CollectionResult with extracted text and metadata.
        """
        if not url:
            return CollectionResult(errors=["No URL provided for whitepaper"])

        try:
            pdf_bytes = await self._download_pdf(url)
            text = self._extract_text(pdf_bytes)
            self.logger.info("Whitepaper extracted: %d chars from %s", len(text), url)
            return CollectionResult(
                data=[{"url": url, "text": text, "char_count": len(text)}],
                metadata={"source": url},
            )
        except Exception as exc:
            self.logger.error("WhitepaperCollector.fetch failed: %s", exc)
            return CollectionResult(errors=[str(exc)])

    async def _download_pdf(self, url: str) -> bytes:
        """Download a PDF from a URL.

        Args:
            url: Direct URL to PDF.

        Returns:
            Raw PDF bytes.
        """

        async def _get() -> bytes:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, allow_redirects=True) as resp:
                    if resp.status != 200:
                        raise IngestionError(f"PDF download HTTP {resp.status}")
                    content_type = resp.headers.get("Content-Type", "")
                    if "pdf" not in content_type and not url.lower().endswith(".pdf"):
                        raise IngestionError("URL does not appear to be a PDF")
                    return await resp.read()

        return await self._retry(lambda: _get())

    def _extract_text(self, pdf_bytes: bytes) -> str:
        """Extract text from PDF bytes using PyMuPDF (fitz).

        Args:
            pdf_bytes: Raw PDF bytes.

        Returns:
            Extracted plain text.
        """
        try:
            import fitz  # type: ignore[import-untyped]  # PyMuPDF
        except ImportError as exc:
            raise IngestionError(
                "PyMuPDF not installed — run: pip install pymupdf"
            ) from exc

        doc = fitz.open(stream=io.BytesIO(pdf_bytes), filetype="pdf")
        pages = [page.get_text() for page in doc]
        doc.close()
        return "\n".join(pages)
