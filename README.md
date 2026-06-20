# Plain-Vanilla RAG System — RegsNavyIV.pdf

A retrieval-augmented generation pipeline that answers questions about the Indian Naval Auxiliary Service Regulations (Part IV) using Google Gemini and ChromaDB.

---

## Setup

### Prerequisites

- **Python 3.11+** (developed and tested on Python 3.14, Windows 11)
- A **Google AI Studio API key** — free at <https://aistudio.google.com/app/apikey>
- The dataset PDF at
  `defence-rag-procurement-policy-reasoning-challenge/GenAI_Track3_Dataset/Dataset/RegsNavyIV.pdf`
  (only this file is ingested; the other documents are ignored).

### Option A — one-shot script (recommended, Windows PowerShell)

From the project root:

```powershell
.\setup.ps1
```

This creates the virtual environment, installs everything in
[requirements.txt](requirements.txt), and applies the RAGAS compatibility shim
(see notes below). Then add your API key and run the pipeline (steps 4–7 below).

### Option B — manual steps

```powershell
# 1. Create and verify the virtual environment
python -m venv venv

# 2. Upgrade pip
.\venv\Scripts\python.exe -m pip install --upgrade pip

# 3. Install dependencies
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# 4. Apply the RAGAS / langchain-community compatibility shim (one-time, see below)
.\venv\Scripts\python.exe scripts\fix_ragas_compat.py
```

### Configure your API key

Create a file named `.env` in the project root containing:

```
GOOGLE_API_KEY=your_key_here
```

It is loaded automatically by [src/config.py](src/config.py) via `python-dotenv`,
and is git-ignored so the key is never committed.

### Run it

```powershell
# 5. Build the vector index (run once; ~3-4 min on free tier due to embed throttling)
.\venv\Scripts\python.exe main.py ingest

# 6. Ask a question (answer streams token-by-token to the terminal)
.\venv\Scripts\python.exe main.py query "What are the powers of a Commanding Officer?"
.\venv\Scripts\python.exe main.py query "..." --no-stream         # print all at once

# 7. Run the tests
.\venv\Scripts\python.exe -m pytest                               # all 25 tests
.\venv\Scripts\python.exe -m pytest tests/test_unit.py            # unit only (offline)

# 8. Evaluate
.\venv\Scripts\python.exe main.py evaluate --output evaluation_report.json   # full (RAGAS, slow on free tier)
.\venv\Scripts\python.exe main.py evaluate --no-ragas                        # fast custom metrics only
.\venv\Scripts\python.exe main.py evaluate --max-samples 3                   # limit sample count
```

### Compatibility notes (why the shim exists)

The pinned `ragas==0.2.10` imports `ChatVertexAI` from
`langchain_community.chat_models.vertexai`, a module removed in
langchain-community 0.4.x, so importing RAGAS fails out of the box.
[scripts/fix_ragas_compat.py](scripts/fix_ragas_compat.py) writes a small stub
module to satisfy that import. It is idempotent and **must be re-run if you
reinstall langchain-community**. RAGAS also pulls in `nest_asyncio`, which is
incompatible with Python 3.14's asyncio — [src/evaluate.py](src/evaluate.py)
neutralises it before importing RAGAS (safe because we call RAGAS from a plain
script, not a notebook).

---

### Models & rate limits

| Role | Model |
|---|---|
| Embeddings | `gemini-embedding-001` |
| Generation | `gemini-2.5-flash-lite` |

Both are set in [src/config.py](src/config.py). On the free tier the embedding
endpoint allows ~100 requests/min, so ingestion embeds in throttled batches
(`EMBED_BATCH_SIZE` / `EMBED_BATCH_PAUSE`). Generation and evaluation calls
retry automatically on quota (429) errors with exponential backoff, and RAGAS
runs single-threaded to stay within limits.

---

## How the pipeline works

### Ingestion (offline, run once)

```
RegsNavyIV.pdf
     │
     ▼ pypdf (page-by-page text extraction)
 99 pages
     │
     ▼ RecursiveCharacterTextSplitter
 262 chunks  (1 000 chars, 200-char overlap)
     │
     ▼ Google text-embedding-004
 262 vectors (768-dim)
     │
     ▼ ChromaDB (cosine similarity, persistent on disk)
```

### Query (online, LangGraph state graph)

Query-time orchestration is a compiled **LangGraph** state graph
(`src/graph.py`) rather than a linear function. State flows between nodes and
a conditional edge controls the path:

```
          START
            │
            ▼
      ┌───────────┐   embed question → top-k chunks from ChromaDB
      │ retrieve  │
      └───────────┘
            │
            ▼
     «relevance gate»   best cosine distance ≤ RELEVANCE_THRESHOLD ?
       ┌────┴─────┐
   yes │          │ no  (nothing relevant found)
       ▼          ▼
 ┌──────────┐  ┌────────────┐
 │ generate │  │ no_context │  short-circuit → unanswerable reply,
 └──────────┘  └────────────┘  no LLM call spent
       │          │
       └────┬─────┘
            ▼
           END  →  answer with inline [Source N] citations
```

**Why LangGraph.** It makes the control flow explicit and inspectable: the
relevance gate short-circuits to an "unanswerable" response when retrieval
finds nothing relevant — saving an LLM call and giving a more reliable
abstention path than relying on the prompt alone. New stages (re-ranking,
query rewriting, retries) can be added as nodes/edges without touching the
`query()` call sites.

### Ingestion (`src/ingest.py`)

The PDF is read page-by-page with **pypdf**. Each page's text is split with LangChain's `RecursiveCharacterTextSplitter`, which tries paragraph breaks first, then line breaks, then sentences, falling back to word boundaries. Every chunk stores its page number and a human-readable source label (`RegsNavyIV.pdf, Page N`) as ChromaDB metadata.

### Retrieval (`src/retriever.py`)

At query time the question is embedded with the same model used during ingestion. ChromaDB performs an exact nearest-neighbour search using **cosine distance** and returns the top-k chunks together with their metadata and distance scores.

### Generation (`src/generator.py`)

The retrieved chunks are formatted into a numbered context block and sent to Gemini inside a strict system prompt. The model is instructed to cite sources inline as `[Source N]`. After the response arrives, the code scans the answer text to extract which `[Source N]` markers appear, then maps them back to the chunk metadata to produce a deduplicated list of cited page references.

---

## Key design choices

### Chunking — 1 000 chars / 200 overlap

Regulatory text is dense and self-contained: a single regulation can span two or three paragraphs. A 1 000-character window keeps most individual regulations whole. The 200-character overlap (20%) prevents a regulation that straddles a chunk boundary from being split in a way that loses its context. Smaller chunks (e.g. 300 chars) would fragment individual articles; larger chunks (e.g. 2 000 chars) would dilute relevance scores by mixing unrelated regulations.

### Embedding model — `text-embedding-004`

Google's `text-embedding-004` produces 768-dimensional vectors and is specifically trained for semantic retrieval tasks. It handles regulatory language — formal, abbreviation-heavy, domain-specific — better than general-purpose sentence encoders because it was trained on a much larger and more varied corpus. It also avoids a dependency on a locally-running model, which simplifies deployment.

### Vector store — ChromaDB

ChromaDB was chosen because it runs in-process with no server to manage, persists to disk, and has a small footprint. For this document size (262 chunks) the exact cosine search is fast enough that approximate-nearest-neighbour indexes (like FAISS HNSW) offer no practical benefit. If the corpus grew to hundreds of documents ChromaDB would still scale well, or could be replaced by a managed service like Vertex AI Matching Engine.

### k = 5

Five chunks gives the LLM roughly 5 000 characters of context — enough to cover the answer for most multi-part questions without exceeding the prompt budget or diluting relevance. k=3 misses edge cases where the answer spans non-adjacent sections; k=10 introduces noisy low-relevance chunks that increase hallucination risk. Five is a reasonable default for a single-document corpus of this density.

### Prompt design

The system prompt uses explicit numbered rules rather than natural-language instructions. This reduces the chance of the model hedging or adding unsolicited disclaimers. Temperature is set to 0 to maximise consistency — regulatory Q&A has one right answer, not a range of creative ones.

---

## Handling unanswerable questions

The system prompt contains one hard rule:

> "If the answer is not found in the sources, respond with exactly: *The provided documents do not contain sufficient information to answer this question.*"

This works at three levels:

1. **Retrieval gate (LangGraph)** — before any LLM call, the `relevance_gate` edge checks the best chunk's cosine distance against `RELEVANCE_THRESHOLD` (default 0.75). If retrieval surfaced nothing relevant, the graph routes to the `no_context` node and returns the refusal directly — no LLM call spent, no chance of hallucination.
2. **Prompt-level constraint** — when chunks *are* relevant, Gemini is explicitly told it must not fill gaps with outside knowledge and must use the exact refusal string if the excerpts still don't answer the question.
3. **Code-level detection** — `generator.py` checks whether the refusal phrase appears in the response and sets `is_answerable = False` on the returned object. Downstream (the evaluator, the CLI) branches on this flag without parsing free text.

The evaluation suite includes deliberately out-of-scope questions (e.g. GDP rates, Finance Ministry salaries) to measure how reliably the system abstains. The `unanswerable_accuracy` metric captures the fraction of such questions that received a correct refusal.

---

## Evaluation (`src/evaluate.py`)

Four categories of metrics are computed:

| Category | Metric | How it works |
|---|---|---|
| Retrieval quality | `context_precision` | LLM judge: what fraction of retrieved chunks were actually useful to answer the question? |
| Retrieval quality | `context_recall` | LLM judge: what fraction of the reference answer is supported by the retrieved chunks? |
| Answer quality | `faithfulness` | LLM judge: are all claims in the answer traceable to the retrieved context? (hallucination detection) |
| Answer quality | `answer_relevancy` | Embedding similarity between the question and the generated answer |
| Citation correctness | `citation_precision/recall/F1` | Set overlap between sources the model cited and sources that were retrieved |
| Unanswerable handling | `unanswerable_accuracy` | Fraction of out-of-scope questions where the system correctly abstained |

RAGAS metrics run only over answerable questions (those with a reference answer). Citation and unanswerable metrics run over the full sample set. Results are printed to stdout and optionally saved to a JSON file. RAGAS is LLM-judged and slow on the free tier — use `--no-ragas` to get the fast custom metrics instantly, or `--max-samples N` to limit the run.

---

## Project structure

```
C:\RAG\
├── .env                  ← GOOGLE_API_KEY (not committed)
├── setup.ps1             ← One-shot environment setup
├── main.py               ← CLI entry point (ingest / query / evaluate)
├── requirements.txt
├── pytest.ini
├── chroma_db/            ← Persistent vector index (created on first ingest)
├── scripts/
│   └── fix_ragas_compat.py  ← RAGAS/langchain-community compatibility shim
└── src/
    ├── config.py         ← All tuneable settings
    ├── ingest.py         ← Load → chunk → embed → store
    ├── retriever.py      ← Embed query → cosine search → RetrievedChunk list
    ├── generator.py      ← Hardened Gemini prompt → cited GeneratedAnswer
    ├── graph.py          ← LangGraph state graph: retrieve → gate → generate
    ├── pipeline.py       ← Thin query() wrapper over the graph
    └── evaluate.py       ← RAGAS + custom citation/unanswerable metrics
tests/
    ├── conftest.py          ← fixtures + auto-skip markers for API/index
    ├── test_unit.py         ← 19 unit tests (no API key needed)
    └── test_integration.py  ← 6 end-to-end tests (need API key + built index)
```

---

## Tests

```powershell
.\venv\Scripts\python.exe -m pytest                      # everything (25 tests)
.\venv\Scripts\python.exe -m pytest tests/test_unit.py   # unit only, offline
```

- **Unit tests** (`test_unit.py`) — chunking metadata, prompt-injection
  sanitisation, XML source tagging, citation extraction/dedup, answerable vs.
  unanswerable classification, the relevance gate, graph assembly, and the
  citation/unanswerable evaluation metrics. No network calls.
- **Integration tests** (`test_integration.py`) — real retrieval, an answerable
  query, an unanswerable query (must abstain), a prompt-injection attempt (must
  be blocked), and token streaming. Automatically **skipped** if `GOOGLE_API_KEY`
  is unset or the vector index hasn't been built.

---

## What I would improve with more time

### 1. Smarter chunking
The current splitter treats all text equally. Regulatory documents have a rigid hierarchy — Parts, Chapters, Articles, Sub-clauses. A structure-aware splitter would keep each article as its own chunk and embed the article number and heading into the chunk metadata. This would dramatically improve retrieval precision for questions like "What does Article 12(b) say?".

### 2. Hybrid retrieval (BM25 + dense)
Dense embeddings excel at semantic similarity but struggle with exact keyword matches (regulation numbers, defined terms, abbreviations). Adding a BM25 sparse retriever in parallel and fusing the results with Reciprocal Rank Fusion (RRF) would improve recall for terminology-heavy queries that the embedding model might paraphrase differently.

### 3. Re-ranking
After retrieving k=10 candidates, a cross-encoder re-ranker (e.g. a small fine-tuned BERT model) could re-score each chunk against the question at higher accuracy than cosine similarity and select the best 5 to pass to the LLM. This separates the cheap coarse-retrieval stage from the expensive fine-scoring stage.

### 4. Query expansion / HyDE
For short or ambiguous questions, the embedding of the raw question may not align well with the regulatory language in the document. Hypothetical Document Embeddings (HyDE) — where the LLM first generates a hypothetical answer which is then embedded for retrieval — often improves recall significantly for formal document corpora.

### 5. Ground-truth evaluation set
The built-in evaluation questions are hand-crafted approximations. A proper evaluation would require human-annotated question-answer pairs with exact document spans marked as evidence. This would enable exact-match retrieval recall and precision rather than the LLM-as-judge approach RAGAS uses, which can be unreliable for low-resource domains.

### 6. Citation verification
Currently citation correctness is measured as set overlap between cited and retrieved sources. A stronger check would verify that the cited sentence actually appears in — or is semantically entailed by — the cited chunk, using an NLI model or a targeted LLM call. This catches cases where the model cites a source that was retrieved but does not actually support the specific claim made.

### 7. Streaming and async
The current pipeline is synchronous. For a production API, making retrieval and generation async would allow parallel requests and reduce p99 latency. The ChromaDB client and the Gemini SDK both support async interfaces.
