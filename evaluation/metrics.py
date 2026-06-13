import math
from typing import Dict, Iterable, List, Optional, Set


def is_relevant(doc, relevant_chunk_ids: Set[str]) -> bool:
    chunk_id = doc.metadata.get("chunk_id")
    return chunk_id in relevant_chunk_ids


def hit_rate_at_k(retrieved, relevant_chunk_ids: Set[str], k: int) -> float:
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    return float(any(is_relevant(doc, relevant_chunk_ids) for doc in top_k))


def precision_at_k(retrieved, relevant_chunk_ids: Set[str], k: int) -> float:
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    hits = sum(is_relevant(doc, relevant_chunk_ids) for doc in top_k)
    return hits / len(top_k)


def recall_at_k(retrieved, relevant_chunk_ids: Set[str], k: int) -> float:
    if not relevant_chunk_ids:
        return 0.0

    top_k = retrieved[:k]
    found = {
        doc.metadata.get("chunk_id")
        for doc in top_k
        if is_relevant(doc, relevant_chunk_ids)
    }
    return len(found) / len(relevant_chunk_ids)


def reciprocal_rank(retrieved, relevant_chunk_ids: Set[str]) -> float:
    for rank, doc in enumerate(retrieved, start=1):
        if is_relevant(doc, relevant_chunk_ids):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved,
    relevant_chunk_ids: Set[str],
    k: int,
    relevance_grades: Optional[Dict[str, float]] = None,
) -> float:
    top_k = retrieved[:k]
    if not top_k:
        return 0.0

    def grade(doc) -> float:
        chunk_id = doc.metadata.get("chunk_id")
        if chunk_id not in relevant_chunk_ids:
            return 0.0
        if relevance_grades and chunk_id in relevance_grades:
            return relevance_grades[chunk_id]
        return 1.0

    dcg = sum(
        (2 ** grade(doc) - 1) / math.log2(rank + 1)
        for rank, doc in enumerate(top_k, start=1)
    )

    ideal_grades = sorted(
        [
            (relevance_grades or {}).get(chunk_id, 1.0)
            for chunk_id in relevant_chunk_ids
        ],
        reverse=True,
    )[:k]
    idcg = sum(
        (2 ** grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(ideal_grades, start=1)
    )

    if idcg == 0:
        return 0.0
    return dcg / idcg


def compute_metrics(
    retrieved,
    relevant_chunk_ids: Iterable[str],
    k_values: List[int],
    relevance_grades: Optional[Dict[str, float]] = None,
) -> dict:
    relevant_set = set(relevant_chunk_ids)
    metrics = {}

    for k in k_values:
        metrics[f"hit_rate@{k}"] = hit_rate_at_k(retrieved, relevant_set, k)
        metrics[f"precision@{k}"] = precision_at_k(retrieved, relevant_set, k)
        metrics[f"recall@{k}"] = recall_at_k(retrieved, relevant_set, k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(
            retrieved, relevant_set, k, relevance_grades
        )

    metrics["mrr"] = reciprocal_rank(retrieved, relevant_set)
    return metrics


def aggregate_metrics(all_metrics: List[dict]) -> dict:
    if not all_metrics:
        return {}

    keys = all_metrics[0].keys()
    return {
        key: sum(item[key] for item in all_metrics) / len(all_metrics)
        for key in keys
    }
