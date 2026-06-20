"""
Main RAG pipeline entry point.

The orchestration lives in src/graph.py as a compiled LangGraph state graph
(retrieve → relevance gate → generate | no_context). This module is a thin
wrapper that keeps a stable query() API for the CLI and evaluator.
Requires the vector store to be populated first (run src/ingest.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import TOP_K
from src.generator import GeneratedAnswer
from src.graph import run_graph, run_graph_streaming


def query(question: str, top_k: int = TOP_K) -> GeneratedAnswer:
    """
    Full RAG query, executed through the LangGraph pipeline:
    1. retrieve  — embed question, fetch top-k chunks from ChromaDB.
    2. gate      — short-circuit to an unanswerable reply if nothing is
                   relevant enough (saves an LLM call).
    3. generate  — Gemini produces a grounded, cited answer.
    Returns a GeneratedAnswer dataclass.
    """
    return run_graph(question, top_k=top_k)


def query_and_print(question: str, top_k: int = TOP_K, stream: bool = True) -> GeneratedAnswer:
    """
    Query and print to stdout. By default the answer is streamed
    token-by-token as it is generated; pass stream=False for a single
    blocking print.
    """
    print(f"\nQuestion: {question}\n")
    print("Answer:")

    if not stream:
        result = query(question, top_k=top_k)
        print(result.answer)
    else:
        gen = run_graph_streaming(question, top_k=top_k)
        result: GeneratedAnswer | None = None
        try:
            while True:
                token = next(gen)
                print(token, end="", flush=True)
        except StopIteration as stop:
            result = stop.value
        print()  # final newline after the streamed text

    print()
    if result.injection_detected:
        print("[WARNING: possible prompt injection detected in this request]")
    elif result.sources:
        print("Cited sources:")
        for src in result.sources:
            print(f"  - {src}")
    print("\n" + "=" * 60 + "\n")
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Query the RegsNavyIV RAG pipeline")
    parser.add_argument("question", help="Question to ask")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="Number of chunks to retrieve")
    args = parser.parse_args()

    query_and_print(args.question, top_k=args.top_k)
