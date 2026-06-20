"""
Ingest RegsNavyIV.pdf: load → chunk → embed → store in ChromaDB.
Run this once before querying. Only RegsNavyIV.pdf is processed.
"""
import re
import sys
import time
from pathlib import Path

import chromadb
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import (
    TARGET_PDF, CHROMA_DIR, COLLECTION_NAME,
    CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL, GOOGLE_API_KEY,
    EMBED_BATCH_SIZE, EMBED_BATCH_PAUSE,
)


def load_pdf(pdf_path: Path) -> list[dict]:
    """Extract text page-by-page from the PDF."""
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": i + 1, "text": text})
    print(f"Loaded {len(pages)} non-empty pages from {pdf_path.name}")
    return pages


def chunk_pages(pages: list[dict]) -> list[dict]:
    """Split each page into overlapping chunks, preserving page metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for page in pages:
        splits = splitter.split_text(page["text"])
        for j, split in enumerate(splits):
            chunks.append({
                "text": split,
                "page": page["page"],
                "chunk_index": j,
                "source": f"RegsNavyIV.pdf, Page {page['page']}",
            })
    print(f"Created {len(chunks)} chunks from {len(pages)} pages")
    return chunks


def _embed_batch_with_retry(embeddings, batch: list[str], max_retries: int = 6) -> list:
    """
    Embed a batch, retrying on transient quota (429) errors.
    The free tier returns a suggested retry delay; we honour it with a small
    safety margin and back off exponentially as a fallback.
    """
    delay = 30.0
    for attempt in range(1, max_retries + 1):
        try:
            return embeddings.embed_documents(batch)
        except Exception as e:
            msg = str(e)
            is_quota = "429" in msg or "RESOURCE_EXHAUSTED" in msg
            if not is_quota or attempt == max_retries:
                raise
            # Try to honour the server-suggested retry delay
            wait = delay
            match = re.search(r"retry in ([\d.]+)s", msg) or re.search(r"'retryDelay': '(\d+)s'", msg)
            if match:
                wait = float(match.group(1)) + 2.0
            print(f"    [quota hit] retrying in {wait:.0f}s (attempt {attempt}/{max_retries})")
            time.sleep(wait)
            delay = min(delay * 2, 120)
    raise RuntimeError("unreachable")


def embed_and_store(chunks: list[dict]) -> chromadb.Collection:
    """Embed chunks with the configured Gemini embedding model and persist to ChromaDB."""
    if not GOOGLE_API_KEY:
        raise EnvironmentError("Set GOOGLE_API_KEY in your environment before ingesting.")

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY,
    )

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"Deleted existing collection '{COLLECTION_NAME}' for fresh ingest")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    texts = [c["text"] for c in chunks]
    # Free-tier embedding quota is ~100 requests/min; keep batches small and
    # pause between them so a full ingest stays under the limit.
    batch_size = EMBED_BATCH_SIZE
    all_vectors: list = []
    n_batches = (len(texts) + batch_size - 1) // batch_size
    for b, i in enumerate(range(0, len(texts), batch_size), 1):
        batch = texts[i : i + batch_size]
        vectors = _embed_batch_with_retry(embeddings, batch)
        all_vectors.extend(vectors)
        print(f"  Embedded {min(i + batch_size, len(texts))}/{len(texts)} chunks")
        if b < n_batches and EMBED_BATCH_PAUSE > 0:
            time.sleep(EMBED_BATCH_PAUSE)

    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        embeddings=all_vectors,
        documents=texts,
        metadatas=[
            {"page": c["page"], "chunk_index": c["chunk_index"], "source": c["source"]}
            for c in chunks
        ],
    )
    print(f"Stored {len(chunks)} chunks in collection '{COLLECTION_NAME}'")
    return collection


def ingest() -> None:
    print("=== Ingestion Pipeline: RegsNavyIV.pdf only ===")
    if not TARGET_PDF.exists():
        raise FileNotFoundError(f"PDF not found: {TARGET_PDF}")
    pages = load_pdf(TARGET_PDF)
    chunks = chunk_pages(pages)
    embed_and_store(chunks)
    print("Ingestion complete.")


if __name__ == "__main__":
    ingest()
