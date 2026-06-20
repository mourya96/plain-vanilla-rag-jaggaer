"""
Vector retriever: embed a query with Google text-embedding-004 and
return the top-k most similar chunks from the ChromaDB collection.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import chromadb
from langchain_google_genai import GoogleGenerativeAIEmbeddings

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import (
    CHROMA_DIR, COLLECTION_NAME, TOP_K,
    EMBEDDING_MODEL, GOOGLE_API_KEY,
)


@dataclass
class RetrievedChunk:
    text: str
    source: str
    page: int
    chunk_index: int
    score: float  # cosine distance (lower = more similar)


def get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection(COLLECTION_NAME)


def retrieve(query: str, top_k: int = TOP_K) -> list[RetrievedChunk]:
    """Embed the query and return the top-k most relevant chunks."""
    if not GOOGLE_API_KEY:
        raise EnvironmentError("Set GOOGLE_API_KEY in your environment.")

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY,
    )
    query_vector = embeddings.embed_query(query)

    collection = get_collection()
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    for doc, meta, dist in zip(docs, metas, dists):
        chunks.append(RetrievedChunk(
            text=doc,
            source=meta.get("source", "RegsNavyIV.pdf, Page unknown"),
            page=meta.get("page", 0),
            chunk_index=meta.get("chunk_index", 0),
            score=round(dist, 4),
        ))
    return chunks


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into a numbered context block for the LLM prompt."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(
            f"[Source {i}: {chunk.source}]\n{chunk.text}"
        )
    return "\n\n---\n\n".join(parts)
