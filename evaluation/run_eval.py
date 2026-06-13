import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import aggregate_metrics, compute_metrics


def load_dataset(path: Path) -> list:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Evaluation dataset must be a JSON list of question objects.")

    for i, item in enumerate(data):
        if "question" not in item:
            raise ValueError(f"Item {i} is missing 'question'.")
        if "relevant_chunk_ids" not in item:
            raise ValueError(f"Item {i} is missing 'relevant_chunk_ids'.")

    return data


def evaluate_dataset(
    dataset: list,
    hybrid_k: int = 10,
    rerank_k: int = 3,
    stages=None,
    document_id=None,
) -> dict:
    from rag_pipeline import bm25_search, faiss_search, hybrid_search, rerank

    selected_stages = stages or ["faiss", "bm25", "hybrid", "hybrid_rerank"]
    stage_results = {stage: [] for stage in selected_stages}

    for item in dataset:
        question = item["question"]
        relevant_chunk_ids = item["relevant_chunk_ids"]
        relevance_grades = item.get("relevance_grades")

        for stage in selected_stages:
            if stage == "faiss":
                retrieved = faiss_search(question, k=hybrid_k, document_id=document_id)
                k_values = [3, hybrid_k]
            elif stage == "bm25":
                retrieved = bm25_search(question, k=hybrid_k, document_id=document_id)
                k_values = [3, hybrid_k]
            elif stage == "hybrid":
                retrieved = hybrid_search(question, k=hybrid_k, document_id=document_id)
                k_values = [3, hybrid_k]
            elif stage == "hybrid_rerank":
                docs, _ = rerank(
                    question,
                    hybrid_search(question, k=hybrid_k, document_id=document_id),
                    top_k=rerank_k,
                )
                retrieved = docs
                k_values = [rerank_k]
            else:
                raise ValueError(f"Unknown stage: {stage}")

            stage_results[stage].append(
                compute_metrics(
                    retrieved,
                    relevant_chunk_ids,
                    k_values=k_values,
                    relevance_grades=relevance_grades,
                )
            )

    return {
        stage: aggregate_metrics(metrics)
        for stage, metrics in stage_results.items()
    }


def print_report(report: dict) -> None:
    print("\nRetrieval Evaluation Report")
    print("=" * 60)

    for stage, metrics in report.items():
        print(f"\n[{stage}]")
        for name, value in sorted(metrics.items()):
            print(f"  {name:18s}: {value:.4f}")


def print_chunks(chunks: list[dict]) -> None:
    print("\nIndexed chunks (use chunk_id in eval_dataset.json)")
    print("=" * 60)
    for chunk in chunks:
        print(
            f"{chunk['chunk_id']:10s} | page {chunk['page']} | "
            f"{chunk['preview']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval quality for the RAG pipeline."
    )
    parser.add_argument(
        "--pdf",
        required=True,
        help="Path to the PDF used for indexing (same file used to label chunks).",
    )
    parser.add_argument(
        "--dataset",
        default="eval_dataset.json",
        help="Path to evaluation dataset JSON (default: eval_dataset.json).",
    )
    parser.add_argument(
        "--hybrid-k",
        type=int,
        default=10,
        help="Top-k for FAISS/BM25/hybrid before reranking (default: 10).",
    )
    parser.add_argument(
        "--rerank-k",
        type=int,
        default=3,
        help="Top-k after reranking (default: 3).",
    )
    parser.add_argument(
        "--list-chunks",
        action="store_true",
        help="Print chunk IDs after indexing, then exit.",
    )
    parser.add_argument(
        "--chunk-limit",
        type=int,
        default=30,
        help="Number of chunks to print with --list-chunks (default: 30).",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    dataset_path = Path(args.dataset)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    from rag_pipeline import initialize_vector_store, list_chunks

    print(f"Indexing PDF: {pdf_path}")
    document_id = initialize_vector_store([str(pdf_path)])
    print(f"Document ID: {document_id}")

    if args.list_chunks:
        print_chunks(list_chunks(limit=args.chunk_limit, document_id=document_id))
        return

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}. "
            "Copy eval_dataset.example.json to eval_dataset.json and label chunk IDs."
        )

    dataset = load_dataset(dataset_path)
    print(f"Loaded {len(dataset)} evaluation questions from {dataset_path}")

    report = evaluate_dataset(
        dataset,
        hybrid_k=args.hybrid_k,
        rerank_k=args.rerank_k,
        document_id=document_id,
    )
    print_report(report)


if __name__ == "__main__":
    main()
