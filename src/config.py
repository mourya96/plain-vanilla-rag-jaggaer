import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

# Paths
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "defence-rag-procurement-policy-reasoning-challenge" / "GenAI_Track3_Dataset" / "Dataset"
CHROMA_DIR = ROOT_DIR / "chroma_db"

# Target document
TARGET_PDF = DATA_DIR / "RegsNavyIV.pdf"
COLLECTION_NAME = "regs_navy_iv"

# Chunking
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Embedding throttling — the free-tier embedding quota is ~100 requests/min and
# each text counts as one request, so we embed in small batches with a pause
# between them to stay under the limit during ingestion.
EMBED_BATCH_SIZE = 80
EMBED_BATCH_PAUSE = 62  # seconds between batches

# Retrieval
TOP_K = 5
# Max cosine distance (0=identical, 2=opposite) for a chunk to count as
# "relevant". If the best retrieved chunk exceeds this, the graph short-circuits
# to an unanswerable response without spending an LLM call.
RELEVANCE_THRESHOLD = 0.75

# Gemini config — set GOOGLE_API_KEY in environment
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")
EMBEDDING_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "gemini-2.5-flash-lite"
