import math

from customer_support_eval.metrics import (
    retrieval_metrics,
    binary_metrics,
    classification_report,
    latency_summary,
)


def test_multi_evidence_retrieval_metrics():
    gold = [{"chunk_id": "A1", "relevance_grade": 2}, {"chunk_id": "A2", "relevance_grade": 2}]
    result = retrieval_metrics(["A1", "A7", "A2"], gold, k=3)
    assert result["precision_at_k"] == 2 / 3
    assert result["recall_at_k"] == 1.0
    assert result["hit_at_k"] == 1.0
    assert result["mrr_at_k"] == 1.0
    assert 0 < result["ndcg_at_k"] < 1


def test_missing_retrieval_is_penalized():
    gold = [{"chunk_id": "A1", "relevance_grade": 2}, {"chunk_id": "A2", "relevance_grade": 2}]
    result = retrieval_metrics(["A1"], gold, k=3)
    assert result["precision_at_k"] == 1 / 3
    assert result["recall_at_k"] == 0.5


def test_zero_gold_is_not_scored():
    result = retrieval_metrics(["A1", "A2"], [], k=3)
    assert math.isnan(result["recall_at_k"])


def test_classification_missing_prediction_is_incorrect():
    report = classification_report(["delivery", "payment"], ["delivery", None])
    assert report["count"] == 2
    assert report["accuracy"] == 0.5


def test_binary_metrics():
    result = binary_metrics([True, True, False], [True, False, True])
    assert result["tp"] == 1 and result["fp"] == 1 and result["fn"] == 1
    assert result["precision"] == 0.5 and result["recall"] == 0.5


def test_latency_percentiles():
    result = latency_summary([1, 2, 3, 4, 5])
    assert result["p50_seconds"] == 3
    assert result["max_seconds"] == 5
