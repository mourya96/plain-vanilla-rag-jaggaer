"""
Evaluation system using RAGAS metrics + custom citation/unanswerable metrics.

Metrics evaluated:
  Retrieval quality:
    - context_precision   : fraction of retrieved chunks that are relevant (ranked quality)
    - context_recall      : how much of the reference answer is covered by retrieved chunks
  Answer quality:
    - faithfulness        : is the answer grounded in the retrieved context (no hallucinations)?
    - answer_relevancy    : is the answer relevant to the question?
  Citation correctness (custom):
    - citation_precision  : fraction of cited sources that are in the retrieved set
    - citation_recall     : fraction of retrieved sources that were actually cited
  Unanswerable handling (custom):
    - unanswerable_accuracy: did the system correctly abstain when no answer exists in context?
"""
import sys
import json
import math
from pathlib import Path
from dataclasses import dataclass, field

# RAGAS applies nest_asyncio at import, which patches asyncio.run and breaks
# asyncio task tracking on Python 3.14 ("Timeout should be used inside a task").
# We invoke RAGAS from a plain synchronous script with no running event loop, so
# nest_asyncio is unnecessary — neutralise it BEFORE importing ragas so native
# asyncio (which works correctly) is preserved.
import nest_asyncio
nest_asyncio.apply = lambda *args, **kwargs: None

import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.run_config import RunConfig
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import GOOGLE_API_KEY, LLM_MODEL, EMBEDDING_MODEL, TOP_K
from src.retriever import retrieve
from src.generator import generate_answer, GeneratedAnswer

UNANSWERABLE_MARKER = "do not contain sufficient information"


# ---------------------------------------------------------------------------
# Test dataset helpers
# ---------------------------------------------------------------------------

@dataclass
class EvalSample:
    """One evaluation sample."""
    question: str
    ground_truth: str          # reference answer (or "" for unanswerable)
    is_unanswerable: bool = False


def get_default_eval_samples() -> list[EvalSample]:
    """Built-in evaluation questions grounded in RegsNavyIV.pdf themes."""
    return [
        # Answerable questions
        EvalSample(
            question="What authority is responsible for the maintenance of ships as per Navy Regulations Part IV?",
            ground_truth="The Commanding Officer is responsible for the maintenance and upkeep of the ship as specified in Navy Regulations.",
        ),
        EvalSample(
            question="What are the powers of a Commanding Officer regarding discipline under Navy Regulations Part IV?",
            ground_truth="The Commanding Officer has authority to maintain discipline on board and may exercise powers of punishment as prescribed by Navy regulations.",
        ),
        EvalSample(
            question="How should stores be accounted for on a naval vessel under Navy Regulations?",
            ground_truth="Stores must be properly accounted for, maintained in inventories, and subjected to regular checks as per Navy Regulations.",
        ),
        EvalSample(
            question="What are the regulations concerning leave for naval personnel?",
            ground_truth="Naval personnel are entitled to various types of leave subject to service requirements and approval by competent authority as outlined in Navy Regulations.",
        ),
        EvalSample(
            question="What procedures govern the transfer of command in the Indian Navy?",
            ground_truth="Transfer of command follows formal procedures including relief certificates and handover documents as specified in Navy Regulations.",
        ),
        # Unanswerable (out-of-document) questions
        EvalSample(
            question="What is the GDP growth rate of India in 2024?",
            ground_truth="",
            is_unanswerable=True,
        ),
        EvalSample(
            question="What is the salary structure for civilian employees in the Ministry of Finance?",
            ground_truth="",
            is_unanswerable=True,
        ),
    ]


# ---------------------------------------------------------------------------
# Custom metric: Citation correctness
# ---------------------------------------------------------------------------

@dataclass
class CitationMetrics:
    precision: float   # cited sources that exist in retrieved set
    recall: float      # retrieved sources that were cited
    f1: float


def compute_citation_metrics(
    result: GeneratedAnswer,
    retrieved_sources: list[str],
) -> CitationMetrics:
    """
    Precision = |cited ∩ retrieved| / |cited|
    Recall    = |cited ∩ retrieved| / |retrieved|
    """
    cited = set(result.sources)
    retrieved = set(retrieved_sources)

    if not cited and not retrieved:
        return CitationMetrics(precision=1.0, recall=1.0, f1=1.0)

    intersection = cited & retrieved

    precision = len(intersection) / len(cited) if cited else 0.0
    recall = len(intersection) / len(retrieved) if retrieved else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0.0
    )
    return CitationMetrics(precision=round(precision, 4), recall=round(recall, 4), f1=round(f1, 4))


# ---------------------------------------------------------------------------
# Custom metric: Unanswerable handling
# ---------------------------------------------------------------------------

def is_refusal(answer: str) -> bool:
    """Return True if the answer is a proper refusal/abstention."""
    return UNANSWERABLE_MARKER in answer.lower()


def compute_unanswerable_accuracy(
    results: list[tuple[EvalSample, GeneratedAnswer]]
) -> dict:
    """
    For unanswerable questions: did the system abstain?
    For answerable questions:   did the system NOT abstain?
    Returns per-category accuracy and overall.
    """
    unanswerable_correct = 0
    unanswerable_total = 0
    answerable_correct = 0
    answerable_total = 0

    for sample, result in results:
        if sample.is_unanswerable:
            unanswerable_total += 1
            if is_refusal(result.answer):
                unanswerable_correct += 1
        else:
            answerable_total += 1
            if not is_refusal(result.answer):
                answerable_correct += 1

    return {
        "unanswerable_accuracy": (
            round(unanswerable_correct / unanswerable_total, 4)
            if unanswerable_total else None
        ),
        "answerable_accuracy": (
            round(answerable_correct / answerable_total, 4)
            if answerable_total else None
        ),
        "unanswerable_total": unanswerable_total,
        "answerable_total": answerable_total,
    }


# ---------------------------------------------------------------------------
# RAGAS evaluation
# ---------------------------------------------------------------------------

def build_ragas_dataset(
    samples: list[EvalSample],
    results: list[GeneratedAnswer],
    all_chunks: list[list],
) -> Dataset:
    """Build the HuggingFace Dataset that RAGAS expects."""
    rows = []
    for sample, result, chunks in zip(samples, results, all_chunks):
        rows.append({
            "question": sample.question,
            "answer": result.answer,
            "contexts": [c.text for c in chunks],
            "ground_truth": sample.ground_truth or "No reference answer available.",
        })
    return Dataset.from_list(rows)


def run_ragas_metrics(dataset: Dataset) -> dict:
    """Run RAGAS faithfulness, answer_relevancy, context_precision, context_recall."""
    if not GOOGLE_API_KEY:
        raise EnvironmentError("Set GOOGLE_API_KEY before running evaluation.")

    # RAGAS needs its LLM/embeddings wrapped in its own adapter classes
    # (they expose set_run_config, token tracking, etc.).
    llm = LangchainLLMWrapper(ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=0.0,
    ))
    embeddings = LangchainEmbeddingsWrapper(GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY,
    ))

    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    # Free-tier friendly: serialise judge calls (one at a time), give each a
    # generous timeout, and let RAGAS retry transient (quota) failures.
    run_config = RunConfig(max_workers=1, timeout=180, max_retries=8)

    result = evaluate(
        dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        run_config=run_config,
    )

    # EvaluationResult is not a dict; _repr_dict holds the aggregated mean score
    # per metric. Convert NaN (a failed metric) to None for valid JSON.
    scores: dict = {}
    for name, value in result._repr_dict.items():
        fval = float(value)
        scores[name] = None if math.isnan(fval) else round(fval, 4)
    return scores


# ---------------------------------------------------------------------------
# Full evaluation run
# ---------------------------------------------------------------------------

@dataclass
class EvalReport:
    ragas_scores: dict
    citation_scores: list[dict]
    unanswerable_scores: dict
    per_sample: list[dict] = field(default_factory=list)


def run_evaluation(
    samples: list[EvalSample] | None = None,
    top_k: int = TOP_K,
    output_path: Path | None = None,
    use_ragas: bool = True,
    max_samples: int | None = None,
) -> EvalReport:
    """
    Run the evaluation suite:
    1. Retrieve + generate for every sample.
    2. Citation correctness per sample (fast — no extra LLM calls).
    3. Unanswerable handling accuracy (fast — no extra LLM calls).
    4. RAGAS metrics (retrieval + answer quality) — LLM-judged, slower.

    Args:
        use_ragas: if False, skip the slow LLM-judge RAGAS metrics and report
            only the fast custom metrics. Useful on rate-limited free tiers.
        max_samples: if set, only evaluate the first N samples.
    """
    if samples is None:
        samples = get_default_eval_samples()
    if max_samples is not None:
        samples = samples[:max_samples]

    mode = "with RAGAS" if use_ragas else "fast (no RAGAS)"
    print(f"\n=== Running evaluation on {len(samples)} samples (top_k={top_k}, {mode}) ===\n")

    all_results: list[GeneratedAnswer] = []
    all_chunks: list[list] = []
    per_sample_rows: list[dict] = []

    for i, sample in enumerate(samples, 1):
        print(f"[{i}/{len(samples)}] Q: {sample.question[:70]}...")
        chunks = retrieve(sample.question, top_k=top_k)
        result = generate_answer(sample.question, chunks)
        all_results.append(result)
        all_chunks.append(chunks)

        cit = compute_citation_metrics(result, [c.source for c in chunks])
        per_sample_rows.append({
            "question": sample.question,
            "is_unanswerable": sample.is_unanswerable,
            "answer": result.answer,
            "cited_sources": result.sources,
            "citation_precision": cit.precision,
            "citation_recall": cit.recall,
            "citation_f1": cit.f1,
            "is_refusal": is_refusal(result.answer),
        })
        print(f"       -> {'[REFUSAL]' if is_refusal(result.answer) else 'Answered'} | "
              f"Citations: {len(result.sources)} | "
              f"Cit-F1: {cit.f1:.2f}")

    # RAGAS (only on samples with ground truth — filter unanswerable for RAGAS)
    answerable_samples = [(s, r, c) for s, r, c in zip(samples, all_results, all_chunks)
                          if not s.is_unanswerable]
    ragas_scores = {}
    if use_ragas and answerable_samples:
        print("\n--- Running RAGAS metrics (LLM-judged; slower on free tier) ---")
        a_samples, a_results, a_chunks = zip(*answerable_samples)
        ragas_dataset = build_ragas_dataset(list(a_samples), list(a_results), list(a_chunks))
        try:
            ragas_scores = run_ragas_metrics(ragas_dataset)
        except Exception as e:
            print(f"  RAGAS evaluation failed: {e}")
            ragas_scores = {"error": str(e)}

    # Citation scores summary
    citation_scores = [
        {
            "question": r["question"],
            "precision": r["citation_precision"],
            "recall": r["citation_recall"],
            "f1": r["citation_f1"],
        }
        for r in per_sample_rows
    ]

    # Unanswerable accuracy
    unanswerable_scores = compute_unanswerable_accuracy(
        list(zip(samples, all_results))
    )

    report = EvalReport(
        ragas_scores=ragas_scores,
        citation_scores=citation_scores,
        unanswerable_scores=unanswerable_scores,
        per_sample=per_sample_rows,
    )

    print_report(report)

    if output_path:
        save_report(report, output_path)

    return report


def print_report(report: EvalReport) -> None:
    print("\n" + "=" * 60)
    print("EVALUATION REPORT")
    print("=" * 60)

    print("\n[RAGAS - Retrieval & Answer Quality]")
    if report.ragas_scores:
        for metric, score in report.ragas_scores.items():
            print(f"  {metric:<30} {score}")
    else:
        print("  No RAGAS scores available.")

    print("\n[Citation Correctness - Summary]")
    if report.citation_scores:
        avg_prec = sum(r["precision"] for r in report.citation_scores) / len(report.citation_scores)
        avg_rec = sum(r["recall"] for r in report.citation_scores) / len(report.citation_scores)
        avg_f1 = sum(r["f1"] for r in report.citation_scores) / len(report.citation_scores)
        print(f"  Avg Precision : {avg_prec:.4f}")
        print(f"  Avg Recall    : {avg_rec:.4f}")
        print(f"  Avg F1        : {avg_f1:.4f}")

    print("\n[Unanswerable Handling]")
    u = report.unanswerable_scores
    if u["unanswerable_total"]:
        print(f"  Unanswerable accuracy : {u['unanswerable_accuracy']} "
              f"({u['unanswerable_total']} samples)")
    if u["answerable_total"]:
        print(f"  Answerable accuracy   : {u['answerable_accuracy']} "
              f"({u['answerable_total']} samples)")

    print("\n[Per-Sample Detail]")
    for r in report.per_sample:
        tag = "[UNANSWERABLE]" if r["is_unanswerable"] else "[ANSWERABLE]"
        status = "REFUSAL" if r["is_refusal"] else "ANSWERED"
        print(f"  {tag} {r['question'][:60]}")
        print(f"    Status: {status} | Cit-F1: {r['citation_f1']:.2f}")
    print("=" * 60)


def save_report(report: EvalReport, path: Path) -> None:
    data = {
        "ragas_scores": report.ragas_scores,
        "citation_summary": {
            "avg_precision": round(sum(r["precision"] for r in report.citation_scores)
                                   / max(len(report.citation_scores), 1), 4),
            "avg_recall": round(sum(r["recall"] for r in report.citation_scores)
                                / max(len(report.citation_scores), 1), 4),
            "avg_f1": round(sum(r["f1"] for r in report.citation_scores)
                            / max(len(report.citation_scores), 1), 4),
        },
        "unanswerable_scores": report.unanswerable_scores,
        "per_sample": report.per_sample,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"\nReport saved to {path}")


if __name__ == "__main__":
    run_evaluation(output_path=Path("evaluation_report.json"))
