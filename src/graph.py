"""
LangGraph orchestration of the RAG flow.

Why a graph instead of a linear function:
  • Explicit state passed between nodes (inspectable / debuggable).
  • A conditional relevance gate after retrieval that short-circuits the
    LLM call when no sufficiently-relevant chunk is found — cheaper and a
    more reliable "unanswerable" path than relying on the LLM alone.
  • Easy to extend later (re-ranking, query rewriting, retries) by adding
    nodes and edges without touching the call sites.

Flow:
    START → retrieve → [relevance gate]
                          ├─ relevant  → generate → END
                          └─ irrelevant → no_context → END
"""
import sys
from pathlib import Path
from typing import TypedDict, Literal

from langgraph.graph import StateGraph, START, END

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import TOP_K, RELEVANCE_THRESHOLD
from src.retriever import retrieve, RetrievedChunk
from src.generator import generate_answer, stream_answer, GeneratedAnswer

UNANSWERABLE_RESPONSE = (
    "The provided documents do not contain sufficient information to answer this question."
)


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

class RAGState(TypedDict, total=False):
    # inputs
    question: str
    top_k: int
    # populated by nodes
    chunks: list[RetrievedChunk]
    best_distance: float
    answer: str
    sources: list[str]
    is_answerable: bool
    injection_detected: bool
    route: str  # which branch was taken: "generate" | "no_context"


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def retrieve_node(state: RAGState) -> RAGState:
    """Embed the question and fetch top-k chunks from ChromaDB."""
    top_k = state.get("top_k", TOP_K)
    chunks = retrieve(state["question"], top_k=top_k)
    best_distance = min((c.score for c in chunks), default=float("inf"))
    return {"chunks": chunks, "best_distance": best_distance}


def generate_node(state: RAGState) -> RAGState:
    """Call the hardened Gemini generator with the retrieved context."""
    result = generate_answer(state["question"], state["chunks"])
    return {
        "answer": result.answer,
        "sources": result.sources,
        "is_answerable": result.is_answerable,
        "injection_detected": result.injection_detected,
        "route": "generate",
    }


def no_context_node(state: RAGState) -> RAGState:
    """Short-circuit: retrieval found nothing relevant, so abstain directly."""
    return {
        "answer": UNANSWERABLE_RESPONSE,
        "sources": [],
        "is_answerable": False,
        "injection_detected": False,
        "route": "no_context",
    }


# ---------------------------------------------------------------------------
# Conditional edge
# ---------------------------------------------------------------------------

def relevance_gate(state: RAGState) -> Literal["generate", "no_context"]:
    """
    Decide whether retrieval surfaced anything worth sending to the LLM.
    Lower cosine distance = more similar; reject if the best chunk is too far.
    """
    if not state.get("chunks"):
        return "no_context"
    if state["best_distance"] > RELEVANCE_THRESHOLD:
        return "no_context"
    return "generate"


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def build_graph():
    """Compile and return the RAG state graph."""
    builder = StateGraph(RAGState)

    builder.add_node("retrieve", retrieve_node)
    builder.add_node("generate", generate_node)
    builder.add_node("no_context", no_context_node)

    builder.add_edge(START, "retrieve")
    builder.add_conditional_edges(
        "retrieve",
        relevance_gate,
        {"generate": "generate", "no_context": "no_context"},
    )
    builder.add_edge("generate", END)
    builder.add_edge("no_context", END)

    return builder.compile()


# Compile once at import time — the graph is stateless and reusable.
rag_graph = build_graph()


def run_graph(question: str, top_k: int = TOP_K) -> GeneratedAnswer:
    """Invoke the compiled graph and adapt the final state to GeneratedAnswer."""
    final_state = rag_graph.invoke({"question": question, "top_k": top_k})
    return GeneratedAnswer(
        question=question,
        answer=final_state["answer"],
        sources=final_state.get("sources", []),
        is_answerable=final_state.get("is_answerable", False),
        injection_detected=final_state.get("injection_detected", False),
    )


def run_graph_streaming(question: str, top_k: int = TOP_K):
    """
    Streaming variant of the graph for terminal use.

    Runs the same control flow (retrieve → relevance gate), but when the route
    is "generate" it streams answer tokens from Gemini instead of waiting for
    the whole response. Yields text fragments; returns the final
    GeneratedAnswer via the generator's StopIteration value.

    The retrieve node and relevance gate are reused directly from the graph so
    the streaming path stays consistent with the compiled graph's logic.
    """
    state: RAGState = {"question": question, "top_k": top_k}
    state.update(retrieve_node(state))

    if relevance_gate(state) == "no_context":
        out = no_context_node(state)
        yield out["answer"]
        return GeneratedAnswer(
            question=question,
            answer=out["answer"],
            sources=[],
            is_answerable=False,
            injection_detected=False,
        )

    result = yield from stream_answer(question, state["chunks"])
    return result
