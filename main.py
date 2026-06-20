"""
Entry point for the RegsNavyIV RAG system.

Usage:
    python main.py ingest                          # Build the vector index
    python main.py query "Your question here"      # Ask a question
    python main.py evaluate                        # Run full evaluation suite
    python main.py evaluate --output report.json   # Save evaluation report
"""
import sys
import argparse
from pathlib import Path

# Force UTF-8 console output so non-ASCII characters render on Windows
# terminals (default cp1252) and when stdout is redirected to a file.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass


def cmd_ingest(_args) -> None:
    from src.ingest import ingest
    ingest()


def cmd_query(args) -> None:
    from src.pipeline import query_and_print
    query_and_print(args.question, top_k=args.top_k, stream=not args.no_stream)


def cmd_evaluate(args) -> None:
    from src.evaluate import run_evaluation
    output = Path(args.output) if args.output else None
    run_evaluation(
        top_k=args.top_k,
        output_path=output,
        use_ragas=not args.no_ragas,
        max_samples=args.max_samples,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plain-Vanilla RAG system for RegsNavyIV.pdf"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ingest
    sub.add_parser("ingest", help="Load, chunk, embed and store RegsNavyIV.pdf")

    # query
    q_parser = sub.add_parser("query", help="Ask a question against the indexed document")
    q_parser.add_argument("question", help="Question to ask")
    q_parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    q_parser.add_argument("--no-stream", action="store_true",
                          help="Print the full answer at once instead of streaming")

    # evaluate
    e_parser = sub.add_parser("evaluate", help="Run RAGAS + custom evaluation suite")
    e_parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    e_parser.add_argument("--output", type=str, default=None,
                          help="Path to save JSON evaluation report")
    e_parser.add_argument("--no-ragas", action="store_true",
                          help="Skip slow LLM-judge RAGAS metrics; run only fast custom metrics")
    e_parser.add_argument("--max-samples", type=int, default=None,
                          help="Evaluate only the first N samples")

    args = parser.parse_args()

    dispatch = {"ingest": cmd_ingest, "query": cmd_query, "evaluate": cmd_evaluate}
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
