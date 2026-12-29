import math
from typing import Any, Dict, List

from rag_benchmark.evaluation.domain.base import EvaluationBase
from rag_benchmark.evaluation.domain.schemas import (
    EvaluationSample,
    RetrievalPrediction,
    RetrievalScorecard,
)


class RetrievalEvaluator(EvaluationBase):
    """
    Evaluates Information Retrieval and Re-Ranking quality.
    Computes deterministic ranking metrics (Hit Rate @ K, MRR, nDCG)
    comparing retrieved candidates against expected ground-truth document IDs.
    """

    def __init__(self, k_values: List[int] = None) -> None:
        self.k_values = k_values or [1, 3, 5, 10, 50]

    def evaluate(
        self,
        predictions: List[RetrievalPrediction],
        ground_truth: List[EvaluationSample],
    ) -> RetrievalScorecard:
        """
        Executes IR metrics over all query predictions against ground-truth samples.
        Returns an aggregated RetrievalScorecard.
        """
        if not predictions or not ground_truth:
            return RetrievalScorecard()

        # Map ground-truth samples by question_id for fast O(1) alignment
        truth_map: Dict[str, EvaluationSample] = {
            sample.question_id: sample for sample in ground_truth
        }

        total_queries = 0
        hits_at_k: Dict[int, float] = {k: 0.0 for k in self.k_values}
        recalls_at_k: Dict[int, float] = {k: 0.0 for k in self.k_values}
        precisions_at_k: Dict[int, float] = {k: 0.0 for k in [1, 3, 5, 10]}
        mrr_sum = 0.0
        ndcg_sum = 0.0
        map_sum = 0.0
        ctx_recall_sum = 0.0
        ctx_precision_sum = 0.0
        total_latency = 0.0

        for pred in predictions:
            sample = truth_map.get(pred.question_id)
            if not sample:
                continue

            total_queries += 1
            retrieved_ids = pred.retrieved_doc_ids
            expected_ids = sample.expected_doc_ids

            # Compute Hit Rate & Recall @ K
            for k in self.k_values:
                hits_at_k[k] += self.compute_hit_at_k(retrieved_ids, expected_ids, k=k)
                recalls_at_k[k] += self.compute_recall_at_k(retrieved_ids, expected_ids, k=k)

            # Compute Precision @ K
            for k in [1, 3, 5, 10]:
                precisions_at_k[k] += self.compute_precision_at_k(retrieved_ids, expected_ids, k=k)

            # Compute MRR
            mrr_sum += self.compute_reciprocal_rank(retrieved_ids, expected_ids)

            # Compute nDCG @ 10
            ndcg_sum += self.compute_ndcg_at_k(retrieved_ids, expected_ids, k=10)

            # Compute MAP @ 10
            map_sum += self.compute_map_at_k(retrieved_ids, expected_ids, k=10)

            # Compute Context Recall & Precision
            ctx_recall_sum += self.compute_context_recall(retrieved_ids, expected_ids)
            ctx_precision_sum += self.compute_context_precision(retrieved_ids, expected_ids)

            # Track retrieval latency
            total_latency += getattr(pred, "latency_ms", 0.0)

        if total_queries == 0:
            return RetrievalScorecard()

        return RetrievalScorecard(
            hit_rate_at_1=round(hits_at_k.get(1, 0.0) / total_queries, 4),
            hit_rate_at_3=round(hits_at_k.get(3, 0.0) / total_queries, 4),
            hit_rate_at_5=round(hits_at_k.get(5, 0.0) / total_queries, 4),
            hit_rate_at_10=round(hits_at_k.get(10, 0.0) / total_queries, 4),
            hit_rate_at_50=round(hits_at_k.get(50, 0.0) / total_queries, 4),
            recall_at_1=round(recalls_at_k.get(1, 0.0) / total_queries, 4),
            recall_at_3=round(recalls_at_k.get(3, 0.0) / total_queries, 4),
            recall_at_5=round(recalls_at_k.get(5, 0.0) / total_queries, 4),
            recall_at_10=round(recalls_at_k.get(10, 0.0) / total_queries, 4),
            recall_at_50=round(recalls_at_k.get(50, 0.0) / total_queries, 4),
            precision_at_1=round(precisions_at_k.get(1, 0.0) / total_queries, 4),
            precision_at_3=round(precisions_at_k.get(3, 0.0) / total_queries, 4),
            precision_at_5=round(precisions_at_k.get(5, 0.0) / total_queries, 4),
            precision_at_10=round(precisions_at_k.get(10, 0.0) / total_queries, 4),
            mrr=round(mrr_sum / total_queries, 4),
            ndcg_at_10=round(ndcg_sum / total_queries, 4),
            map_at_10=round(map_sum / total_queries, 4),
            context_recall=round(ctx_recall_sum / total_queries, 4),
            context_precision=round(ctx_precision_sum / total_queries, 4),
            avg_retrieval_latency_ms=round(total_latency / total_queries, 2),
            total_queries=total_queries,
        )

    def get_metric_names(self) -> List[str]:
        """Returns the list of metric names computed by this evaluator."""
        return [
            "hit_rate_at_1",
            "hit_rate_at_3",
            "hit_rate_at_5",
            "hit_rate_at_10",
            "hit_rate_at_50",
            "recall_at_1",
            "recall_at_3",
            "recall_at_5",
            "recall_at_10",
            "recall_at_50",
            "precision_at_1",
            "precision_at_3",
            "precision_at_5",
            "precision_at_10",
            "mrr",
            "ndcg_at_10",
            "map_at_10",
            "context_recall",
            "context_precision",
            "avg_retrieval_latency_ms",
        ]

    @staticmethod
    def compute_hit_at_k(
        retrieved_ids: List[str],
        expected_ids: List[str],
        k: int,
    ) -> float:
        """Checks if at least one expected document appears in the top K."""
        if not retrieved_ids or not expected_ids:
            return 0.0
        top_k = set(retrieved_ids[:k])
        return 1.0 if any(doc in top_k for doc in expected_ids) else 0.0

    @staticmethod
    def compute_reciprocal_rank(
        retrieved_ids: List[str],
        expected_ids: List[str],
    ) -> float:
        """Computes 1 / rank of the first relevant document."""
        if not retrieved_ids or not expected_ids:
            return 0.0
        expected_set = set(expected_ids)
        for rank, doc_id in enumerate(retrieved_ids, start=1):
            if doc_id in expected_set:
                return 1.0 / rank
        return 0.0

    @staticmethod
    def compute_ndcg_at_k(
        retrieved_ids: List[str],
        expected_ids: List[str],
        k: int = 10,
    ) -> float:
        """Computes Normalized Discounted Cumulative Gain at K."""
        if not retrieved_ids or not expected_ids:
            return 0.0

        expected_set = set(expected_ids)
        dcg = 0.0
        for i, doc_id in enumerate(retrieved_ids[:k], start=1):
            if doc_id in expected_set:
                dcg += 1.0 / math.log2(i + 1)

        idcg = sum(
            1.0 / math.log2(i + 1)
            for i in range(1, min(len(expected_ids), k) + 1)
        )
        return (dcg / idcg) if idcg > 0.0 else 0.0

    @staticmethod
    def compute_recall_at_k(
        retrieved_ids: List[str],
        expected_ids: List[str],
        k: int,
    ) -> float:
        """Computes fraction of expected documents found in the top K."""
        if not retrieved_ids or not expected_ids:
            return 0.0
        hits = len(set(retrieved_ids[:k]) & set(expected_ids))
        return hits / len(expected_ids)

    @staticmethod
    def compute_precision_at_k(
        retrieved_ids: List[str],
        expected_ids: List[str],
        k: int,
    ) -> float:
        """Computes fraction of top K retrieved documents that are relevant."""
        if not retrieved_ids or not expected_ids or k <= 0:
            return 0.0
        hits = len(set(retrieved_ids[:k]) & set(expected_ids))
        return hits / k

    @staticmethod
    def compute_map_at_k(
        retrieved_ids: List[str],
        expected_ids: List[str],
        k: int = 10,
    ) -> float:
        """Computes Mean Average Precision at cutoff K."""
        if not retrieved_ids or not expected_ids:
            return 0.0
        expected_set = set(expected_ids)
        score = 0.0
        hits = 0
        for i, doc_id in enumerate(retrieved_ids[:k], start=1):
            if doc_id in expected_set:
                hits += 1
                score += hits / i
        denom = min(len(expected_ids), k)
        return (score / denom) if denom > 0 else 0.0

    @staticmethod
    def compute_context_recall(
        retrieved_ids: List[str],
        expected_ids: List[str],
    ) -> float:
        """Computes total recall across all retrieved candidates."""
        if not retrieved_ids or not expected_ids:
            return 0.0
        hits = len(set(retrieved_ids) & set(expected_ids))
        return hits / len(expected_ids)

    @staticmethod
    def compute_context_precision(
        retrieved_ids: List[str],
        expected_ids: List[str],
    ) -> float:
        """Computes Context Precision / Signal-to-Noise Ratio (weighted ranking precision)."""
        if not retrieved_ids or not expected_ids:
            return 0.0
        expected_set = set(expected_ids)
        score = 0.0
        hits = 0
        for i, doc_id in enumerate(retrieved_ids, start=1):
            if doc_id in expected_set:
                hits += 1
                score += hits / i
        return (score / hits) if hits > 0 else 0.0


# Backward-compatible alias
Retrieval = RetrievalEvaluator



