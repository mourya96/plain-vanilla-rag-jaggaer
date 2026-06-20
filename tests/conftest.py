"""Shared pytest fixtures and helpers."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.config import GOOGLE_API_KEY, CHROMA_DIR, COLLECTION_NAME


def _collection_ready() -> bool:
    """True if the vector store has been populated (ingestion has run)."""
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        col = client.get_collection(COLLECTION_NAME)
        return col.count() > 0
    except Exception:
        return False


HAS_API_KEY = bool(GOOGLE_API_KEY) and "your_" not in GOOGLE_API_KEY
HAS_INDEX = _collection_ready()

# Markers used to skip integration tests when prerequisites are missing.
requires_api = pytest.mark.skipif(not HAS_API_KEY, reason="GOOGLE_API_KEY not set")
requires_index = pytest.mark.skipif(
    not (HAS_API_KEY and HAS_INDEX),
    reason="Vector index not built (run: python main.py ingest)",
)


@pytest.fixture
def sample_chunks():
    """A small set of RetrievedChunk objects for unit tests (no API needed)."""
    from src.retriever import RetrievedChunk
    return [
        RetrievedChunk(
            text="The Commanding Officer is responsible for the ship.",
            source="RegsNavyIV.pdf, Page 5",
            page=5, chunk_index=0, score=0.30,
        ),
        RetrievedChunk(
            text="Stores must be accounted for in inventories.",
            source="RegsNavyIV.pdf, Page 12",
            page=12, chunk_index=1, score=0.45,
        ),
    ]
